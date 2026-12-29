#include "llama-continuum.h"

#include <nlohmann/json.hpp>

#include <algorithm>
#include <atomic>
#include <cerrno>
#include <chrono>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <mutex>
#include <set>
#include <sstream>
#include <unordered_map>

#ifdef _WIN32
#define NOMINMAX
#include <windows.h>
#include <psapi.h>
#else
#include <fcntl.h>
#ifdef __linux__
#include <linux/fs.h>
#include <sys/ioctl.h>
#endif
#include <sys/file.h>
#include <sys/resource.h>
#include <sys/stat.h>
#include <unistd.h>
#endif

namespace fs = std::filesystem;
using json = nlohmann::json;

namespace {

static const uint32_t SHA256_K[64] = {
    0x428a2f98u, 0x71374491u, 0xb5c0fbcfu, 0xe9b5dba5u, 0x3956c25bu, 0x59f111f1u, 0x923f82a4u, 0xab1c5ed5u,
    0xd807aa98u, 0x12835b01u, 0x243185beu, 0x550c7dc3u, 0x72be5d74u, 0x80deb1feu, 0x9bdc06a7u, 0xc19bf174u,
    0xe49b69c1u, 0xefbe4786u, 0x0fc19dc6u, 0x240ca1ccu, 0x2de92c6fu, 0x4a7484aau, 0x5cb0a9dcu, 0x76f988dau,
    0x983e5152u, 0xa831c66du, 0xb00327c8u, 0xbf597fc7u, 0xc6e00bf3u, 0xd5a79147u, 0x06ca6351u, 0x14292967u,
    0x27b70a85u, 0x2e1b2138u, 0x4d2c6dfcu, 0x53380d13u, 0x650a7354u, 0x766a0abbu, 0x81c2c92eu, 0x92722c85u,
    0xa2bfe8a1u, 0xa81a664bu, 0xc24b8b70u, 0xc76c51a3u, 0xd192e819u, 0xd6990624u, 0xf40e3585u, 0x106aa070u,
    0x19a4c116u, 0x1e376c08u, 0x2748774cu, 0x34b0bcb5u, 0x391c0cb3u, 0x4ed8aa4au, 0x5b9cca4fu, 0x682e6ff3u,
    0x748f82eeu, 0x78a5636fu, 0x84c87814u, 0x8cc70208u, 0x90befffau, 0xa4506cebu, 0xbef9a3f7u, 0xc67178f2u,
};

static inline uint32_t rotr32(uint32_t x, uint32_t n) {
    return (x >> n) | (x << (32u - n));
}

static void sha256_compress(uint32_t state[8], const uint8_t block[64]) {
    uint32_t w[64];
    for (int i = 0; i < 16; ++i) {
        w[i] = (uint32_t(block[i * 4 + 0]) << 24) |
               (uint32_t(block[i * 4 + 1]) << 16) |
               (uint32_t(block[i * 4 + 2]) << 8)  |
               (uint32_t(block[i * 4 + 3]));
    }
    for (int i = 16; i < 64; ++i) {
        const uint32_t s0 = rotr32(w[i - 15], 7) ^ rotr32(w[i - 15], 18) ^ (w[i - 15] >> 3);
        const uint32_t s1 = rotr32(w[i - 2], 17) ^ rotr32(w[i - 2], 19) ^ (w[i - 2] >> 10);
        w[i] = w[i - 16] + s0 + w[i - 7] + s1;
    }
    uint32_t a = state[0], b = state[1], c = state[2], d = state[3];
    uint32_t e = state[4], f = state[5], g = state[6], h = state[7];
    for (int i = 0; i < 64; ++i) {
        const uint32_t S1 = rotr32(e, 6) ^ rotr32(e, 11) ^ rotr32(e, 25);
        const uint32_t ch = (e & f) ^ ((~e) & g);
        const uint32_t t1 = h + S1 + ch + SHA256_K[i] + w[i];
        const uint32_t S0 = rotr32(a, 2) ^ rotr32(a, 13) ^ rotr32(a, 22);
        const uint32_t maj = (a & b) ^ (a & c) ^ (b & c);
        const uint32_t t2 = S0 + maj;
        h = g; g = f; f = e; e = d + t1;
        d = c; c = b; b = a; a = t1 + t2;
    }
    state[0] += a; state[1] += b; state[2] += c; state[3] += d;
    state[4] += e; state[5] += f; state[6] += g; state[7] += h;
}

static std::string to_hex_lower(const uint8_t * data, size_t len) {
    static const char hex[] = "0123456789abcdef";
    std::string out;
    out.resize(len * 2);
    for (size_t i = 0; i < len; ++i) {
        out[i * 2 + 0] = hex[data[i] >> 4];
        out[i * 2 + 1] = hex[data[i] & 0x0fu];
    }
    return out;
}

static int64_t now_unix_sec() {
    using namespace std::chrono;
    return duration_cast<seconds>(system_clock::now().time_since_epoch()).count();
}

static std::atomic<uint64_t> g_tmp_seq{1};
static std::mutex g_active_mu;
static std::unordered_map<std::string, uint64_t> g_active_refs;

static std::string make_tmp_name(const char * tag) {
    const uint64_t seq = g_tmp_seq.fetch_add(1, std::memory_order_relaxed);
#ifdef _WIN32
    const unsigned long pid = GetCurrentProcessId();
#else
    const unsigned long pid = (unsigned long) getpid();
#endif
    char buf[128];
    std::snprintf(buf, sizeof(buf), "%s-%lu-%llu-%lld.tmp", tag, pid, (unsigned long long) seq, (long long) now_unix_sec());
    return std::string(buf);
}

static uint64_t physical_file_bytes(const fs::path & p) {
#ifdef _WIN32
    std::error_code ec;
    const auto sz = fs::file_size(p, ec);
    return ec ? 0 : uint64_t(sz);
#else
    struct stat st{};
    if (lstat(p.c_str(), &st) != 0) return 0;
    if (!S_ISREG(st.st_mode)) return 0;
    const uint64_t alloc = uint64_t(st.st_blocks) * 512ULL;
    return alloc > 0 ? alloc : uint64_t(st.st_size);
#endif
}

static bool fsync_file_fd(FILE * fp) {
    if (!fp) return false;
    if (std::fflush(fp) != 0) return false;
#ifdef _WIN32
    return true;
#else
    return ::fsync(fileno(fp)) == 0;
#endif
}

static void fsync_dir_path(const fs::path & dir) {
#ifndef _WIN32
    int dfd = ::open(dir.c_str(), O_RDONLY | O_DIRECTORY);
    if (dfd >= 0) {
        (void) ::fsync(dfd);
        ::close(dfd);
    }
#else
    (void) dir;
#endif
}

static json identity_to_json(const continuum_identity & id) {
    return json{
        {"arch", id.arch},
        {"model_name", id.model_name},
        {"model_fingerprint", id.model_fingerprint},
        {"state_format_version", id.state_format_version},
        {"n_layer", id.n_layer},
        {"n_vocab", id.n_vocab},
        {"n_embd", id.n_embd},
        {"n_ctx_train", id.n_ctx_train},
        {"n_ctx_seq", id.n_ctx_seq},
        {"rope_type", id.rope_type},
        {"rope_freq_base", id.rope_freq_base},
        {"rope_freq_scale", id.rope_freq_scale},
        {"type_k", id.type_k},
        {"type_v", id.type_v},
        {"type_idx", id.type_idx},
        {"v_trans", id.v_trans},
        {"flash_attn", id.flash_attn},
        {"basinkv_enabled", id.basinkv_enabled},
        {"basinkv_page_tokens", id.basinkv_page_tokens},
        {"basinkv_head_dim", id.basinkv_head_dim},
        {"indexer_top_k", id.indexer_top_k},
        {"indexer_head_size", id.indexer_head_size},
        {"is_recurrent", id.is_recurrent},
        {"n_tokens", id.n_tokens},
        {"tokens_sha256", id.tokens_sha256},
        {"pos_min", id.pos_min},
        {"pos_max", id.pos_max},
        {"seq_id", id.seq_id},
        {"extra_config_hash", id.extra_config_hash},
    };
}

static bool identity_from_json(const json & j, continuum_identity & id, std::string & err_out) {
    try {
        id.arch                 = j.at("arch").get<std::string>();
        id.model_name           = j.value("model_name", "");
        id.model_fingerprint    = j.at("model_fingerprint").get<std::string>();
        id.state_format_version = j.at("state_format_version").get<uint32_t>();
        id.n_layer              = j.at("n_layer").get<uint32_t>();
        id.n_vocab              = j.at("n_vocab").get<uint32_t>();
        id.n_embd               = j.at("n_embd").get<uint32_t>();
        id.n_ctx_train          = j.value("n_ctx_train", 0u);
        id.n_ctx_seq            = j.value("n_ctx_seq", 0u);
        id.rope_type            = j.value("rope_type", 0);
        id.rope_freq_base       = j.value("rope_freq_base", 0.0f);
        id.rope_freq_scale      = j.value("rope_freq_scale", 0.0f);
        id.type_k               = j.value("type_k", "");
        id.type_v               = j.value("type_v", "");
        id.type_idx             = j.value("type_idx", "");
        id.v_trans              = j.value("v_trans", false);
        id.flash_attn           = j.value("flash_attn", false);
        id.basinkv_enabled      = j.value("basinkv_enabled", false);
        id.basinkv_page_tokens  = j.value("basinkv_page_tokens", 0);
        id.basinkv_head_dim     = j.value("basinkv_head_dim", 0);
        id.indexer_top_k        = j.value("indexer_top_k", 0u);
        id.indexer_head_size    = j.value("indexer_head_size", 0u);
        id.is_recurrent         = j.value("is_recurrent", false);
        id.n_tokens             = j.at("n_tokens").get<uint32_t>();
        id.tokens_sha256        = j.at("tokens_sha256").get<std::string>();
        id.pos_min              = j.value("pos_min", 0);
        id.pos_max              = j.value("pos_max", -1);
        id.seq_id               = j.value("seq_id", 0);
        id.extra_config_hash    = j.value("extra_config_hash", "");
        return true;
    } catch (const std::exception & e) {
        err_out = std::string("invalid manifest identity: ") + e.what();
        return false;
    }
}

static json manifest_to_json(const continuum_manifest & m) {
    json comps = json::array();
    for (const auto & c : m.components) {
        json jc = {
            {"name", c.name},
            {"kind", c.kind},
            {"version", c.version},
            {"blob", c.blob},
            {"bytes", c.bytes},
        };
        if (!c.meta_json.empty()) {
            jc["meta"] = json::parse(c.meta_json, nullptr, false);
            if (jc["meta"].is_discarded()) {
                jc["meta"] = c.meta_json;
            }
        }
        comps.push_back(std::move(jc));
    }
    return json{
        {"format", m.format},
        {"version", m.version},
        {"ckpt_id", m.ckpt_id},
        {"created_unix", m.created_unix},
        {"last_access_unix", m.last_access_unix},
        {"pinned", m.pinned},
        {"name", m.name},
        {"parent_ckpt_id", m.parent_ckpt_id},
        {"expert_manifest", m.expert_manifest},
        {"expert_manifest_sha256", m.expert_manifest_sha256},
        {"expert_manifest_bytes", m.expert_manifest_bytes},
        {"logical_bytes", m.logical_bytes},
        {"identity", identity_to_json(m.identity)},
        {"components", std::move(comps)},
    };
}

static bool manifest_from_json(const json & j, continuum_manifest & m, std::string & err_out) {
    try {
        m = continuum_manifest{};
        m.format  = j.at("format").get<std::string>();
        m.version = j.at("version").get<uint32_t>();
        if (m.format != CONTINUUM_FORMAT_NAME || m.version != CONTINUUM_FORMAT_VERSION) {
            err_out = "unsupported continuum manifest format or version";
            return false;
        }
        m.ckpt_id = j.at("ckpt_id").get<std::string>();
        if (!continuum_is_valid_hex64(m.ckpt_id)) {
            err_out = "invalid ckpt_id in manifest";
            return false;
        }
        m.created_unix           = j.value("created_unix", int64_t(0));
        m.last_access_unix       = j.value("last_access_unix", int64_t(0));
        m.pinned                 = j.value("pinned", false);
        m.name                   = j.value("name", "");
        m.parent_ckpt_id         = j.value("parent_ckpt_id", "");
        m.expert_manifest        = j.value("expert_manifest", "");
        m.expert_manifest_sha256 = j.value("expert_manifest_sha256", "");
        m.expert_manifest_bytes  = j.value("expert_manifest_bytes", uint64_t(0));
        m.logical_bytes          = j.value("logical_bytes", uint64_t(0));
        if (!identity_from_json(j.at("identity"), m.identity, err_out)) {
            return false;
        }
        if (!j.contains("components") || !j["components"].is_array()) {
            err_out = "manifest missing components array";
            return false;
        }
        for (const auto & jc : j["components"]) {
            continuum_component c;
            c.name    = jc.at("name").get<std::string>();
            c.kind    = jc.at("kind").get<std::string>();
            c.version = jc.value("version", 1u);
            c.blob    = jc.at("blob").get<std::string>();
            c.bytes   = jc.at("bytes").get<uint64_t>();
            if (!continuum_is_valid_hex64(c.blob)) {
                err_out = "invalid blob sha256 in component " + c.name;
                return false;
            }
            if (jc.contains("meta")) {
                c.meta_json = jc["meta"].is_string() ? jc["meta"].get<std::string>() : jc["meta"].dump();
            }
            m.components.push_back(std::move(c));
        }
        return true;
    } catch (const std::exception & e) {
        err_out = std::string("malformed manifest JSON: ") + e.what();
        return false;
    }
}

class file_sha_sink : public continuum_blob_sink {
public:
    explicit file_sha_sink(FILE * f) : fp(f) {}
    bool write(const void * data, size_t len) override {
        if (!fp) return false;
        if (len == 0) return true;
        if (std::fwrite(data, 1, len, fp) != len) return false;
        sha.update(data, len);
        total += len;
        return true;
    }
    uint64_t total = 0;
    continuum_sha256_ctx sha;
private:
    FILE * fp;
};

} // namespace

//
// SHA-256 helpers
//

continuum_sha256_ctx::continuum_sha256_ctx() : count(0) {
    state[0] = 0x6a09e667u;
    state[1] = 0xbb67ae85u;
    state[2] = 0x3c6ef372u;
    state[3] = 0xa54ff53au;
    state[4] = 0x510e527fu;
    state[5] = 0x9b05688cu;
    state[6] = 0x1f83d9abu;
    state[7] = 0x5be0cd19u;
    std::memset(buf, 0, sizeof(buf));
}

void continuum_sha256_ctx::update(const void * data, size_t len) {
    const uint8_t * p = static_cast<const uint8_t *>(data);
    size_t idx = size_t(count & 63u);
    count += uint64_t(len);
    if (idx > 0) {
        const size_t take = std::min(len, size_t(64) - idx);
        std::memcpy(buf + idx, p, take);
        p += take;
        len -= take;
        idx += take;
        if (idx == 64) {
            sha256_compress(state, buf);
            idx = 0;
        }
    }
    while (len >= 64) {
        sha256_compress(state, p);
        p += 64;
        len -= 64;
    }
    if (len > 0) {
        std::memcpy(buf, p, len);
    }
}

std::string continuum_sha256_ctx::final_hex() {
    const uint64_t bits = count * 8ULL;
    size_t idx = size_t(count & 63u);
    buf[idx++] = 0x80u;
    if (idx > 56) {
        std::memset(buf + idx, 0, 64 - idx);
        sha256_compress(state, buf);
        idx = 0;
    }
    std::memset(buf + idx, 0, 56 - idx);
    for (int i = 0; i < 8; ++i) {
        buf[56 + i] = uint8_t((bits >> (56 - i * 8)) & 0xffu);
    }
    sha256_compress(state, buf);
    uint8_t digest[32];
    for (int i = 0; i < 8; ++i) {
        digest[i * 4 + 0] = uint8_t((state[i] >> 24) & 0xffu);
        digest[i * 4 + 1] = uint8_t((state[i] >> 16) & 0xffu);
        digest[i * 4 + 2] = uint8_t((state[i] >> 8) & 0xffu);
        digest[i * 4 + 3] = uint8_t(state[i] & 0xffu);
    }
    return to_hex_lower(digest, 32);
}

std::string continuum_sha256_hex(const void * data, size_t len) {
    continuum_sha256_ctx ctx;
    if (len > 0 && data) {
        ctx.update(data, len);
    }
    return ctx.final_hex();
}

std::string continuum_tokens_sha256(const llama_token * tokens, size_t n_tokens) {
    continuum_sha256_ctx ctx;
    if (n_tokens > 0 && tokens) {
        ctx.update(tokens, n_tokens * sizeof(llama_token));
    }
    return ctx.final_hex();
}

bool continuum_is_valid_hex64(const std::string & s) {
    if (s.size() != 64) return false;
    for (char c : s) {
        const bool ok = (c >= '0' && c <= '9') || (c >= 'a' && c <= 'f');
        if (!ok) return false;
    }
    return true;
}

bool continuum_is_safe_name(const std::string & s) {
    if (s.empty() || s.size() > 128) return false;
    for (char c : s) {
        const bool ok = (c >= 'a' && c <= 'z') || (c >= 'A' && c <= 'Z') ||
                        (c >= '0' && c <= '9') || c == '-' || c == '_' || c == '.';
        if (!ok) return false;
    }
    if (s == "." || s == ".." || s.find("..") != std::string::npos) return false;
    return true;
}

const continuum_component * continuum_manifest::find(const std::string & comp_name) const {
    for (const auto & c : components) {
        if (c.name == comp_name) return &c;
    }
    return nullptr;
}

std::string continuum_identity::to_json_string() const {
    return identity_to_json(*this).dump();
}

bool continuum_identity_compatible(const continuum_identity & saved, const continuum_identity & current, std::string & err_out) {
    if (saved.state_format_version != current.state_format_version) {
        err_out = "state format version mismatch";
        return false;
    }
    if (saved.arch != current.arch) {
        err_out = "architecture mismatch: saved=" + saved.arch + " current=" + current.arch;
        return false;
    }
    if (saved.model_fingerprint != current.model_fingerprint) {
        err_out = "model fingerprint mismatch";
        return false;
    }
    if (saved.n_layer != current.n_layer || saved.n_vocab != current.n_vocab || saved.n_embd != current.n_embd) {
        err_out = "model geometry mismatch";
        return false;
    }
    if (saved.rope_type != current.rope_type ||
            saved.rope_freq_base != current.rope_freq_base ||
            saved.rope_freq_scale != current.rope_freq_scale) {
        err_out = "positional encoding mismatch";
        return false;
    }
    if (saved.type_k != current.type_k || saved.type_v != current.type_v || saved.type_idx != current.type_idx) {
        err_out = "KV cache representation mismatch";
        return false;
    }
    if (saved.v_trans != current.v_trans || saved.flash_attn != current.flash_attn) {
        err_out = "KV layout flag mismatch";
        return false;
    }
    if (saved.basinkv_enabled != current.basinkv_enabled) {
        err_out = "BasinKV mode mismatch";
        return false;
    }
    if (saved.basinkv_enabled &&
            (saved.basinkv_page_tokens != current.basinkv_page_tokens ||
             saved.basinkv_head_dim != current.basinkv_head_dim)) {
        err_out = "BasinKV geometry mismatch";
        return false;
    }
    if (saved.indexer_top_k != current.indexer_top_k || saved.indexer_head_size != current.indexer_head_size) {
        err_out = "indexer configuration mismatch";
        return false;
    }
    if (saved.n_tokens > current.n_ctx_seq) {
        err_out = "checkpoint token count exceeds current context capacity";
        return false;
    }
    if (saved.extra_config_hash != current.extra_config_hash) {
        err_out = "extra context configuration hash mismatch";
        return false;
    }
    return true;
}

//
// Component registry
//

void continuum_registry::register_handler(continuum_component_handler handler) {
    items.push_back(std::move(handler));
}

const continuum_component_handler * continuum_registry::find(const std::string & name) const {
    for (const auto & h : items) {
        if (h.name == name) return &h;
    }
    return nullptr;
}

continuum_registry continuum_registry::create_default() {
    continuum_registry reg;
    reg.register_handler({"tokens", "tokens_i32", 1, nullptr});
    reg.register_handler({"attn_meta", "kv_cells_meta_v1", 1, nullptr});
    reg.register_handler({"attn_kv", "kv_cache_v1", 1, nullptr});
    reg.register_handler({"basinkv", "basinkv_chunks_v1", 1, nullptr});
    reg.register_handler({"idx_kv", "kv_cache_v1", 1, nullptr});
    reg.register_handler({"recr_state", "recurrent_v1", 1, nullptr});
    reg.register_handler({"logits", "f32_vector", 1, nullptr});
    reg.register_handler({"sampler", "sampler_state_v1", 1, nullptr});
    return reg;
}

//
// Config
//

std::string continuum_config::default_dir() {
#ifdef _WIN32
    const char * local = std::getenv("LOCALAPPDATA");
    if (local && *local) {
        return (fs::path(local) / "Betelgeuse" / "Continuum").string();
    }
    return "Betelgeuse/Continuum";
#else
    const char * xdg = std::getenv("XDG_CACHE_HOME");
    if (xdg && *xdg) {
        return (fs::path(xdg) / "betelgeuse" / "continuum").string();
    }
    const char * home = std::getenv("HOME");
    if (home && *home) {
        return (fs::path(home) / ".cache" / "betelgeuse" / "continuum").string();
    }
    return ".cache/betelgeuse/continuum";
#endif
}

continuum_config continuum_config::from_env() {
    continuum_config cfg;
    if (const char * d = std::getenv("BEL_CONTINUUM_DIR"); d && *d) {
        cfg.root_dir = d;
    } else {
        cfg.root_dir = default_dir();
    }
    if (const char * mb = std::getenv("BEL_CONTINUUM_MAX_BYTES"); mb && *mb) {
        const long long v = std::strtoll(mb, nullptr, 10);
        if (v > 0) cfg.max_bytes = uint64_t(v);
    } else if (const char * mg = std::getenv("BEL_CONTINUUM_MAX_GB"); mg && *mg) {
        const double v = std::strtod(mg, nullptr);
        if (v > 0.0) cfg.max_bytes = uint64_t(v * 1024.0 * 1024.0 * 1024.0);
    }
    if (const char * ttl = std::getenv("BEL_CONTINUUM_TTL_SECONDS"); ttl && *ttl) {
        const long long v = std::strtoll(ttl, nullptr, 10);
        if (v >= 0) cfg.ttl_seconds = uint64_t(v);
    }
    if (const char * dis = std::getenv("BEL_CONTINUUM_DISABLE"); dis && std::atoi(dis) != 0) {
        cfg.disabled = true;
    }
    return cfg;
}

//
// Portable file lock
//

continuum_file_lock::continuum_file_lock(const std::string & path, bool exclusive) {
#ifdef _WIN32
    HANDLE h = CreateFileA(path.c_str(), GENERIC_READ | GENERIC_WRITE,
                           FILE_SHARE_READ | FILE_SHARE_WRITE, nullptr,
                           OPEN_ALWAYS, FILE_ATTRIBUTE_NORMAL, nullptr);
    if (h != INVALID_HANDLE_VALUE) {
        OVERLAPPED ov{};
        const DWORD flags = exclusive ? LOCKFILE_EXCLUSIVE_LOCK : 0;
        if (LockFileEx(h, flags, 0, 1, 0, &ov)) {
            handle = h;
            is_locked = true;
        } else {
            CloseHandle(h);
        }
    }
#else
    fd = ::open(path.c_str(), O_RDWR | O_CREAT, 0600);
    if (fd >= 0) {
        if (::flock(fd, exclusive ? LOCK_EX : LOCK_SH) == 0) {
            is_locked = true;
        } else {
            ::close(fd);
            fd = -1;
        }
    }
#endif
}

continuum_file_lock::~continuum_file_lock() {
#ifdef _WIN32
    if (handle) {
        OVERLAPPED ov{};
        UnlockFileEx(HANDLE(handle), 0, 1, 0, &ov);
        CloseHandle(HANDLE(handle));
        handle = nullptr;
    }
#else
    if (fd >= 0) {
        if (is_locked) ::flock(fd, LOCK_UN);
        ::close(fd);
        fd = -1;
    }
#endif
    is_locked = false;
}

//
// Store implementation
//

continuum_store::continuum_store(const continuum_config & cfg_in) : cfg(cfg_in) {}

std::string continuum_store::blob_path(const std::string & sha256) const {
    return (fs::path(cfg.root_dir) / "blobs" / sha256.substr(0, 2) / (sha256 + ".blob")).string();
}

std::string continuum_store::manifest_path(const std::string & ckpt_id) const {
    return (fs::path(cfg.root_dir) / "manifests" / (ckpt_id + ".json")).string();
}

std::string continuum_store::ref_path(const std::string & name) const {
    return (fs::path(cfg.root_dir) / "manifests" / "refs" / (name + ".ref")).string();
}

std::string continuum_store::expert_path(const std::string & id) const {
    return (fs::path(cfg.root_dir) / "experts" / (id + ".bin")).string();
}

std::string continuum_store::lock_path() const {
    return (fs::path(cfg.root_dir) / "store.lock").string();
}

bool continuum_store::ensure_dirs(std::string & err_out) const {
    if (cfg.disabled) {
        err_out = "continuum cache is disabled";
        return false;
    }
    try {
        const fs::path root(cfg.root_dir);
        fs::create_directories(root / "blobs");
        fs::create_directories(root / "manifests" / "refs");
        fs::create_directories(root / "tmp");
        fs::create_directories(root / "experts");
        return true;
    } catch (const std::exception & e) {
        err_out = std::string("failed to create continuum directories: ") + e.what();
        return false;
    }
}

bool continuum_store::write_file_atomic(const std::string & final_path, const void * data, size_t len, std::string & err_out) const {
    const fs::path dst(final_path);
    const fs::path tmp = fs::path(cfg.root_dir) / "tmp" / make_tmp_name("file");
    try {
        fs::create_directories(dst.parent_path());
    } catch (const std::exception & e) {
        err_out = std::string("mkdir failed: ") + e.what();
        return false;
    }
    FILE * fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) {
        err_out = "failed to open temp file for writing: " + tmp.string();
        return false;
    }
    bool ok = (len == 0) || (std::fwrite(data, 1, len, fp) == len);
    if (ok) ok = fsync_file_fd(fp);
    if (std::fclose(fp) != 0) ok = false;
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        err_out = "failed writing temp file: " + tmp.string();
        return false;
    }
    std::error_code ec;
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        err_out = "atomic rename failed: " + ec.message();
        return false;
    }
    fsync_dir_path(dst.parent_path());
    return true;
}

bool continuum_store::put_blob_stream(
        const std::function<bool(continuum_blob_sink & sink, std::string & err)> & writer,
        std::string & out_sha256,
        uint64_t & out_bytes,
        uint64_t & out_written_bytes,
        uint64_t & out_dedup_saved_bytes,
        std::string & err_out,
        bool nocow) const {
    if (!ensure_dirs(err_out)) return false;
    const fs::path tmp = fs::path(cfg.root_dir) / "tmp" / make_tmp_name("blob");
    FILE * fp = std::fopen(tmp.c_str(), "wb");
    if (!fp) {
        err_out = "failed to create temp blob file";
        return false;
    }
#ifdef __linux__
    // Set FS_NOCOW_FL before first write so btrfs skips compression/csums for random O_DIRECT blobs.
    if (nocow) {
        int attr = 0;
        const int fd = fileno(fp);
        if (fd >= 0 && ioctl(fd, FS_IOC_GETFLAGS, &attr) == 0) {
            attr |= FS_NOCOW_FL;
            (void) ioctl(fd, FS_IOC_SETFLAGS, &attr);
        }
    }
#else
    (void) nocow;
#endif
    file_sha_sink sink(fp);
    bool ok = writer(sink, err_out);
    if (ok && !fsync_file_fd(fp)) {
        err_out = "fsync failed on temp blob";
        ok = false;
    }
    if (std::fclose(fp) != 0 && ok) {
        err_out = "fclose failed on temp blob";
        ok = false;
    }
    if (!ok) {
        std::error_code ec;
        fs::remove(tmp, ec);
        return false;
    }
    out_sha256 = sink.sha.final_hex();
    out_bytes  = sink.total;

    const fs::path dst(blob_path(out_sha256));
    std::error_code ec;
    fs::create_directories(dst.parent_path(), ec);
    if (ec) {
        fs::remove(tmp, ec);
        err_out = "failed to create blob fanout dir: " + ec.message();
        return false;
    }
    if (fs::exists(dst, ec) && !ec) {
        const uint64_t existing = fs::file_size(dst, ec);
        if (!ec && existing == out_bytes) {
            fs::remove(tmp, ec);
            out_written_bytes = 0;
            out_dedup_saved_bytes = out_bytes;
            return true;
        }
    }
    fs::rename(tmp, dst, ec);
    if (ec) {
        fs::remove(tmp, ec);
        err_out = "failed to publish blob: " + ec.message();
        return false;
    }
    fsync_dir_path(dst.parent_path());
    out_written_bytes = out_bytes;
    out_dedup_saved_bytes = 0;
    return true;
}

bool continuum_store::put_blob_mem(
        const void * data, size_t len,
        std::string & out_sha256,
        uint64_t & out_written_bytes,
        uint64_t & out_dedup_saved_bytes,
        std::string & err_out) const {
    uint64_t bytes = 0;
    return put_blob_stream([&](continuum_blob_sink & sink, std::string & e) {
        if (len > 0 && !sink.write(data, len)) {
            e = "short write to blob sink";
            return false;
        }
        return true;
    }, out_sha256, bytes, out_written_bytes, out_dedup_saved_bytes, err_out);
}

bool continuum_store::read_blob_stream(
        const std::string & sha256,
        uint64_t expected_bytes,
        bool verify_checksum,
        const std::function<bool(const void * data, size_t len, std::string & err)> & consumer,
        uint64_t & out_read_bytes,
        std::string & err_out) const {
    out_read_bytes = 0;
    if (!continuum_is_valid_hex64(sha256)) {
        err_out = "invalid blob sha256";
        return false;
    }
    const fs::path p(blob_path(sha256));
    std::error_code ec;
    if (!fs::exists(p, ec) || ec) {
        err_out = "missing blob: " + sha256;
        return false;
    }
    const uint64_t fsz = fs::file_size(p, ec);
    if (ec || fsz != expected_bytes) {
        err_out = "blob size mismatch for " + sha256;
        return false;
    }
    FILE * fp = std::fopen(p.c_str(), "rb");
    if (!fp) {
        err_out = "failed to open blob: " + sha256;
        return false;
    }
    continuum_sha256_ctx sha;
    std::vector<uint8_t> buf(256 * 1024);
    uint64_t total = 0;
    while (true) {
        const size_t n = std::fread(buf.data(), 1, buf.size(), fp);
        if (n > 0) {
            if (verify_checksum) sha.update(buf.data(), n);
            if (consumer && !consumer(buf.data(), n, err_out)) {
                std::fclose(fp);
                return false;
            }
            total += uint64_t(n);
        }
        if (n < buf.size()) {
            if (std::ferror(fp)) {
                std::fclose(fp);
                err_out = "read error on blob: " + sha256;
                return false;
            }
            break;
        }
    }
    std::fclose(fp);
    out_read_bytes = total;
    if (total != expected_bytes) {
        err_out = "truncated blob: " + sha256;
        return false;
    }
    if (verify_checksum) {
        const std::string got = sha.final_hex();
        if (got != sha256) {
            err_out = "blob checksum mismatch for " + sha256 + " (got " + got + ")";
            return false;
        }
    }
    return true;
}

bool continuum_store::read_blob_mem(
        const std::string & sha256,
        uint64_t expected_bytes,
        bool verify_checksum,
        std::vector<uint8_t> & out_data,
        std::string & err_out) const {
    out_data.clear();
    out_data.reserve(size_t(std::min<uint64_t>(expected_bytes, 64ULL * 1024ULL * 1024ULL)));
    uint64_t read_bytes = 0;
    return read_blob_stream(sha256, expected_bytes, verify_checksum,
        [&](const void * data, size_t len, std::string &) {
            const uint8_t * p = static_cast<const uint8_t *>(data);
            out_data.insert(out_data.end(), p, p + len);
            return true;
        }, read_bytes, err_out);
}

bool continuum_store::put_expert_manifest(
        const void * data, size_t len,
        std::string & out_id,
        std::string & out_sha256,
        uint64_t & out_written_bytes,
        std::string & err_out) const {
    if (!ensure_dirs(err_out)) return false;
    out_sha256 = continuum_sha256_hex(data, len);
    out_id = out_sha256;
    const fs::path dst(expert_path(out_id));
    std::error_code ec;
    if (fs::exists(dst, ec) && !ec && fs::file_size(dst, ec) == len) {
        out_written_bytes = 0;
        return true;
    }
    if (!write_file_atomic(dst.string(), data, len, err_out)) {
        return false;
    }
    out_written_bytes = len;
    return true;
}

bool continuum_store::read_expert_manifest(
        const std::string & id_or_path,
        std::vector<uint8_t> & out_data,
        std::string & err_out) const {
    out_data.clear();
    fs::path p;
    if (continuum_is_valid_hex64(id_or_path)) {
        p = expert_path(id_or_path);
    } else {
        p = id_or_path;
    }
    std::error_code ec;
    if (!fs::exists(p, ec) || ec) {
        err_out = "expert manifest not found: " + p.string();
        return false;
    }
    const uint64_t fsz = fs::file_size(p, ec);
    if (ec || fsz == 0 || fsz > 64ULL * 1024ULL * 1024ULL) {
        err_out = "expert manifest invalid size: " + p.string();
        return false;
    }
    FILE * fp = std::fopen(p.c_str(), "rb");
    if (!fp) {
        err_out = "failed to open expert manifest: " + p.string();
        return false;
    }
    out_data.resize(size_t(fsz));
    const size_t n = std::fread(out_data.data(), 1, out_data.size(), fp);
    std::fclose(fp);
    if (n != out_data.size()) {
        out_data.clear();
        err_out = "short read on expert manifest: " + p.string();
        return false;
    }
    if (continuum_is_valid_hex64(id_or_path)) {
        const std::string got = continuum_sha256_hex(out_data.data(), out_data.size());
        if (got != id_or_path) {
            out_data.clear();
            err_out = "expert manifest checksum mismatch: " + id_or_path;
            return false;
        }
    }
    return true;
}

std::string continuum_store::compute_ckpt_id(
        const continuum_identity & id,
        const std::vector<continuum_component> & comps) {
    json key = {
        {"format", CONTINUUM_FORMAT_NAME},
        {"version", CONTINUUM_FORMAT_VERSION},
        {"identity", identity_to_json(id)},
        {"components", json::array()},
    };
    for (const auto & c : comps) {
        key["components"].push_back({
            {"name", c.name},
            {"kind", c.kind},
            {"version", c.version},
            {"blob", c.blob},
            {"bytes", c.bytes},
        });
    }
    const std::string s = key.dump();
    return continuum_sha256_hex(s.data(), s.size());
}

bool continuum_store::resolve_id_locked(const std::string & id_or_name, std::string & out_id, std::string & err_out) const {
    if (continuum_is_valid_hex64(id_or_name)) {
        out_id = id_or_name;
        return true;
    }
    if (continuum_is_safe_name(id_or_name)) {
        const fs::path rp(ref_path(id_or_name));
        std::error_code ec;
        if (fs::exists(rp, ec) && !ec) {
            std::ifstream f(rp);
            json j = json::parse(f, nullptr, false);
            if (!j.is_discarded() && j.contains("ckpt_id")) {
                const std::string id = j["ckpt_id"].get<std::string>();
                if (continuum_is_valid_hex64(id)) {
                    out_id = id;
                    return true;
                }
            }
        }
        // Fallback: prefix match on ckpt_id if >= 8 hex chars
        if (id_or_name.size() >= 8) {
            const fs::path mdir = fs::path(cfg.root_dir) / "manifests";
            if (fs::exists(mdir, ec)) {
                std::string match;
                int hits = 0;
                for (const auto & ent : fs::directory_iterator(mdir, ec)) {
                    if (!ent.is_regular_file()) continue;
                    const std::string fn = ent.path().filename().string();
                    if (fn.size() == 69 && fn.compare(64, 5, ".json") == 0 &&
                            fn.compare(0, id_or_name.size(), id_or_name) == 0) {
                        match = fn.substr(0, 64);
                        hits++;
                    }
                }
                if (hits == 1) {
                    out_id = match;
                    return true;
                }
            }
        }
    }
    err_out = "checkpoint not found: " + id_or_name;
    return false;
}

bool continuum_store::publish_manifest(
        continuum_manifest & manifest,
        bool pin,
        const std::string & name,
        std::string & out_manifest_path,
        uint64_t & out_physical_bytes,
        std::string & err_out) const {
    if (!ensure_dirs(err_out)) return false;
    continuum_file_lock lk(lock_path(), true);
    if (!lk.locked()) {
        err_out = "failed to acquire continuum store lock";
        return false;
    }

    if (!name.empty() && !continuum_is_safe_name(name)) {
        err_out = "invalid checkpoint name";
        return false;
    }
    manifest.format  = CONTINUUM_FORMAT_NAME;
    manifest.version = CONTINUUM_FORMAT_VERSION;
    manifest.ckpt_id = compute_ckpt_id(manifest.identity, manifest.components);
    const int64_t now = now_unix_sec();
    manifest.created_unix     = now;
    manifest.last_access_unix = now;
    manifest.pinned           = pin;
    manifest.name             = name;

    // Deduplicate blob sizes within this manifest for accurate logical accounting.
    std::set<std::string> seen_blobs;
    uint64_t logical = 0;
    for (const auto & c : manifest.components) {
        if (seen_blobs.insert(c.blob).second) {
            logical += c.bytes;
        }
    }
    manifest.logical_bytes = logical;

    // Verify every referenced blob exists before publishing manifest.
    if (!verify_manifest_blobs(manifest, false, err_out)) {
        return false;
    }

    // Write manifest atomically, then check budget and evict unpinned/expired if needed.
    const std::string m_json = manifest_to_json(manifest).dump(2);
    out_manifest_path = manifest_path(manifest.ckpt_id);
    if (!write_file_atomic(out_manifest_path, m_json.data(), m_json.size(), err_out)) {
        return false;
    }
    if (!name.empty()) {
        json ref = {
            {"name", name},
            {"ckpt_id", manifest.ckpt_id},
            {"pinned", pin},
            {"created_unix", now},
        };
        const std::string rs = ref.dump(2);
        if (!write_file_atomic(ref_path(name), rs.data(), rs.size(), err_out)) {
            return false;
        }
    }

    // Enforce cache budget while protecting the just-published checkpoint.
    continuum_gc_stats gcs{};
    std::string gc_err;
    if (!gc_locked(now, true, manifest.ckpt_id, gcs, gc_err)) {
        err_out = gc_err;
        return false;
    }
    const auto st = storage_stats_locked();
    out_physical_bytes = st.physical_bytes;
    if (cfg.max_bytes > 0 && st.physical_bytes > cfg.max_bytes) {
        // Never silently exceed budget: roll back manifest if we just blew the cap.
        std::error_code ec;
        fs::remove(out_manifest_path, ec);
        if (!name.empty()) fs::remove(ref_path(name), ec);
        continuum_gc_stats rollback_gc{};
        (void) gc_locked(now, false, "", rollback_gc, gc_err);
        err_out = "checkpoint exceeds configured continuum cache budget (" +
                  std::to_string(st.physical_bytes) + " > " + std::to_string(cfg.max_bytes) + " bytes)";
        return false;
    }
    return true;
}

bool continuum_store::load_manifest(const std::string & id_or_name, continuum_manifest & out_manifest, std::string & err_out) const {
    continuum_file_lock lk(lock_path(), false);
    std::string id;
    if (!resolve_id_locked(id_or_name, id, err_out)) return false;
    const fs::path mp(manifest_path(id));
    std::error_code ec;
    if (!fs::exists(mp, ec) || ec) {
        err_out = "manifest missing for ckpt_id " + id;
        return false;
    }
    std::ifstream f(mp);
    if (!f) {
        err_out = "failed to open manifest: " + mp.string();
        return false;
    }
    json j = json::parse(f, nullptr, false);
    if (j.is_discarded()) {
        err_out = "corrupt JSON in manifest: " + mp.string();
        return false;
    }
    return manifest_from_json(j, out_manifest, err_out);
}

bool continuum_store::list_manifests(std::vector<continuum_manifest> & out_list, std::string & err_out) const {
    out_list.clear();
    const fs::path mdir = fs::path(cfg.root_dir) / "manifests";
    std::error_code ec;
    if (!fs::exists(mdir, ec)) return true;
    for (const auto & ent : fs::directory_iterator(mdir, ec)) {
        if (!ent.is_regular_file()) continue;
        const std::string fn = ent.path().filename().string();
        if (fn.size() != 69 || fn.compare(64, 5, ".json") != 0) continue;
        std::ifstream f(ent.path());
        if (!f) continue;
        json j = json::parse(f, nullptr, false);
        if (j.is_discarded()) continue;
        continuum_manifest m;
        std::string perr;
        if (manifest_from_json(j, m, perr)) {
            out_list.push_back(std::move(m));
        }
    }
    std::sort(out_list.begin(), out_list.end(), [](const auto & a, const auto & b) {
        return a.last_access_unix > b.last_access_unix;
    });
    (void) err_out;
    return true;
}

bool continuum_store::touch_manifest(const std::string & ckpt_id) const {
    continuum_file_lock lk(lock_path(), true);
    if (!lk.locked()) return false;
    const fs::path mp(manifest_path(ckpt_id));
    std::ifstream f(mp);
    if (!f) return false;
    json j = json::parse(f, nullptr, false);
    f.close();
    if (j.is_discarded()) return false;
    j["last_access_unix"] = now_unix_sec();
    const std::string s = j.dump(2);
    std::string err;
    return write_file_atomic(mp.string(), s.data(), s.size(), err);
}

bool continuum_store::verify_manifest_blobs(const continuum_manifest & manifest, bool verify_checksums, std::string & err_out) const {
    std::set<std::string> verified;
    for (const auto & c : manifest.components) {
        if (!verified.insert(c.blob).second) continue;
        if (!verify_checksums) {
            const fs::path p(blob_path(c.blob));
            std::error_code ec;
            if (!fs::exists(p, ec) || ec) {
                err_out = "missing blob for component " + c.name + ": " + c.blob;
                return false;
            }
            const uint64_t fsz = fs::file_size(p, ec);
            if (ec || fsz != c.bytes) {
                err_out = "size mismatch for component " + c.name + ": " + c.blob;
                return false;
            }
        } else {
            uint64_t rb = 0;
            if (!read_blob_stream(c.blob, c.bytes, true, nullptr, rb, err_out)) {
                err_out = "component " + c.name + ": " + err_out;
                return false;
            }
        }
    }
    if (!manifest.expert_manifest.empty()) {
        if (!continuum_is_valid_hex64(manifest.expert_manifest)) {
            err_out = "invalid expert manifest id";
            return false;
        }
        const fs::path ep(expert_path(manifest.expert_manifest));
        std::error_code ec;
        if (!fs::exists(ep, ec) || ec) {
            err_out = "missing expert manifest: " + manifest.expert_manifest;
            return false;
        }
        if (verify_checksums) {
            std::vector<uint8_t> tmp;
            if (!read_expert_manifest(manifest.expert_manifest, tmp, err_out)) {
                return false;
            }
        }
    }
    return true;
}

bool continuum_store::find_longest_prefix(
        const continuum_identity & current,
        const llama_token * tokens,
        size_t n_tokens,
        uint32_t & out_match_len,
        continuum_manifest & out_manifest,
        std::string & err_out) const {
    out_match_len = 0;
    if (!tokens || n_tokens == 0) return false;
    std::vector<continuum_manifest> list;
    if (!list_manifests(list, err_out)) return false;

    uint32_t best_len = 0;
    continuum_manifest best;
    for (const auto & m : list) {
        std::string cerr;
        if (!continuum_identity_compatible(m.identity, current, cerr)) continue;
        if (m.identity.n_tokens == 0 || m.identity.n_tokens > n_tokens) continue;
        // For recurrent models, arbitrary state truncation is unsafe: only exact full checkpoints match.
        if (m.identity.n_tokens <= best_len) continue;
        const std::string psha = continuum_tokens_sha256(tokens, m.identity.n_tokens);
        if (psha != m.identity.tokens_sha256) continue;
        // Confirm stored token blob matches exact token sequence.
        const auto * tc = m.find("tokens");
        if (!tc) continue;
        std::vector<uint8_t> tbytes;
        if (!read_blob_mem(tc->blob, tc->bytes, false, tbytes, cerr)) continue;
        if (tbytes.size() != size_t(m.identity.n_tokens) * sizeof(llama_token)) continue;
        if (std::memcmp(tbytes.data(), tokens, tbytes.size()) != 0) continue;
        best_len = m.identity.n_tokens;
        best = m;
    }
    if (best_len == 0) return false;
    out_match_len = best_len;
    out_manifest = std::move(best);
    return true;
}

bool continuum_store::delete_checkpoint(const std::string & id_or_name, bool force, uint64_t & out_freed_bytes, std::string & err_out) const {
    out_freed_bytes = 0;
    if (!ensure_dirs(err_out)) return false;
    continuum_file_lock lk(lock_path(), true);
    if (!lk.locked()) {
        err_out = "failed to acquire continuum store lock";
        return false;
    }
    std::string id;
    if (!resolve_id_locked(id_or_name, id, err_out)) return false;
    if (is_active(id)) {
        err_out = "checkpoint is currently active and cannot be deleted";
        return false;
    }
    const fs::path mp(manifest_path(id));
    std::error_code ec;
    if (!fs::exists(mp, ec) || ec) {
        err_out = "checkpoint manifest does not exist: " + id;
        return false;
    }
    std::ifstream f(mp);
    json j = json::parse(f, nullptr, false);
    f.close();
    if (!j.is_discarded() && j.value("pinned", false) && !force) {
        err_out = "checkpoint is pinned; pass force=true to delete";
        return false;
    }
    const uint64_t before = storage_stats_locked().physical_bytes;
    fs::remove(mp, ec);
    // Remove any refs pointing to this ckpt_id.
    const fs::path rdir = fs::path(cfg.root_dir) / "manifests" / "refs";
    if (fs::exists(rdir, ec)) {
        for (const auto & ent : fs::directory_iterator(rdir, ec)) {
            if (!ent.is_regular_file()) continue;
            std::ifstream rf(ent.path());
            json rj = json::parse(rf, nullptr, false);
            rf.close();
            if (!rj.is_discarded() && rj.value("ckpt_id", "") == id) {
                fs::remove(ent.path(), ec);
            }
        }
    }
    continuum_gc_stats gcs{};
    (void) gc_locked(now_unix_sec(), false, "", gcs, err_out);
    const uint64_t after = storage_stats_locked().physical_bytes;
    out_freed_bytes = before > after ? (before - after) : 0;
    return true;
}

bool continuum_store::gc_locked(int64_t now_unix, bool enforce_budget, const std::string & protect_id, continuum_gc_stats & out_stats, std::string & err_out) const {
    out_stats = continuum_gc_stats{};
    const uint64_t before = storage_stats_locked().physical_bytes;
    std::error_code ec;

    // 1. Sweep interrupted writes in tmp/.
    const fs::path tdir = fs::path(cfg.root_dir) / "tmp";
    if (fs::exists(tdir, ec)) {
        for (const auto & ent : fs::directory_iterator(tdir, ec)) {
            if (!ent.is_regular_file()) continue;
            const auto lwt = fs::last_write_time(ent.path(), ec);
            if (!ec) {
                // Only remove stale tmp files older than 60s unless actively protecting another save.
                const auto age = fs::file_time_type::clock::now() - lwt;
                if (protect_id.empty() || age > std::chrono::seconds(60)) {
                    fs::remove(ent.path(), ec);
                    if (!ec) out_stats.tmp_removed++;
                }
            }
        }
    }

    // 2. Load surviving manifests.
    std::vector<continuum_manifest> list;
    (void) list_manifests(list, err_out);

    // Expire old unpinned, non-active manifests.
    std::vector<continuum_manifest> live;
    for (auto & m : list) {
        const bool protected_m = m.pinned || m.ckpt_id == protect_id || is_active(m.ckpt_id);
        const bool expired = cfg.ttl_seconds > 0 && m.last_access_unix > 0 &&
                             uint64_t(std::max<int64_t>(0, now_unix - m.last_access_unix)) > cfg.ttl_seconds;
        if (!protected_m && expired) {
            fs::remove(manifest_path(m.ckpt_id), ec);
            out_stats.expired_manifests++;
        } else {
            live.push_back(std::move(m));
        }
    }

    auto sweep_orphans = [&]() {
        std::set<std::string> ref_blobs;
        std::set<std::string> ref_experts;
        for (const auto & m : live) {
            for (const auto & c : m.components) ref_blobs.insert(c.blob);
            if (!m.expert_manifest.empty()) ref_experts.insert(m.expert_manifest);
        }
        const fs::path bdir = fs::path(cfg.root_dir) / "blobs";
        if (fs::exists(bdir, ec)) {
            for (const auto & sub : fs::directory_iterator(bdir, ec)) {
                if (!sub.is_directory()) continue;
                for (const auto & ent : fs::directory_iterator(sub.path(), ec)) {
                    if (!ent.is_regular_file()) continue;
                    const std::string fn = ent.path().filename().string();
                    if (fn.size() == 69 && fn.compare(64, 5, ".blob") == 0) {
                        const std::string sha = fn.substr(0, 64);
                        if (ref_blobs.find(sha) == ref_blobs.end()) {
                            fs::remove(ent.path(), ec);
                            if (!ec) out_stats.orphan_blobs++;
                        }
                    }
                }
            }
        }
        const fs::path edir = fs::path(cfg.root_dir) / "experts";
        if (fs::exists(edir, ec)) {
            for (const auto & ent : fs::directory_iterator(edir, ec)) {
                if (!ent.is_regular_file()) continue;
                const std::string fn = ent.path().filename().string();
                if (fn.size() == 68 && fn.compare(64, 4, ".bin") == 0) {
                    const std::string id = fn.substr(0, 64);
                    if (ref_experts.find(id) == ref_experts.end()) {
                        fs::remove(ent.path(), ec);
                        if (!ec) out_stats.orphan_experts++;
                    }
                }
            }
        }
        // Clean dangling refs.
        std::set<std::string> live_ids;
        for (const auto & m : live) live_ids.insert(m.ckpt_id);
        const fs::path rdir = fs::path(cfg.root_dir) / "manifests" / "refs";
        if (fs::exists(rdir, ec)) {
            for (const auto & ent : fs::directory_iterator(rdir, ec)) {
                if (!ent.is_regular_file()) continue;
                std::ifstream rf(ent.path());
                json rj = json::parse(rf, nullptr, false);
                rf.close();
                if (rj.is_discarded() || live_ids.find(rj.value("ckpt_id", "")) == live_ids.end()) {
                    fs::remove(ent.path(), ec);
                }
            }
        }
    };

    sweep_orphans();

    // 3. Enforce max_bytes via LRU eviction of unpinned, non-active manifests.
    if (enforce_budget && cfg.max_bytes > 0) {
        // Sort oldest access first.
        std::sort(live.begin(), live.end(), [](const auto & a, const auto & b) {
            return a.last_access_unix < b.last_access_unix;
        });
        while (storage_stats_locked().physical_bytes > cfg.max_bytes) {
            bool evicted_any = false;
            for (auto it = live.begin(); it != live.end(); ++it) {
                if (it->pinned || it->ckpt_id == protect_id || is_active(it->ckpt_id)) continue;
                fs::remove(manifest_path(it->ckpt_id), ec);
                live.erase(it);
                out_stats.evicted_manifests++;
                evicted_any = true;
                sweep_orphans();
                break;
            }
            if (!evicted_any) break;
        }
    }

    const uint64_t after = storage_stats_locked().physical_bytes;
    out_stats.physical_after = after;
    out_stats.freed_bytes = before > after ? (before - after) : 0;
    return true;
}

bool continuum_store::gc(int64_t now_unix, bool enforce_budget, continuum_gc_stats & out_stats, std::string & err_out) const {
    if (!ensure_dirs(err_out)) return false;
    continuum_file_lock lk(lock_path(), true);
    if (!lk.locked()) {
        err_out = "failed to acquire continuum store lock";
        return false;
    }
    return gc_locked(now_unix, enforce_budget, "", out_stats, err_out);
}

bool continuum_store::clear(bool force, continuum_gc_stats & out_stats, std::string & err_out) const {
    if (!ensure_dirs(err_out)) return false;
    continuum_file_lock lk(lock_path(), true);
    if (!lk.locked()) {
        err_out = "failed to acquire continuum store lock";
        return false;
    }
    std::vector<continuum_manifest> list;
    (void) list_manifests(list, err_out);
    std::error_code ec;
    for (const auto & m : list) {
        if (is_active(m.ckpt_id)) continue;
        if (m.pinned && !force) continue;
        fs::remove(manifest_path(m.ckpt_id), ec);
    }
    return gc_locked(now_unix_sec(), false, "", out_stats, err_out);
}

continuum_storage_stats continuum_store::storage_stats_locked() const {
    continuum_storage_stats st;
    std::error_code ec;
    const fs::path root(cfg.root_dir);
    if (!fs::exists(root, ec)) return st;

    // Count unique physical blob files exactly once.
    const fs::path bdir = root / "blobs";
    if (fs::exists(bdir, ec)) {
        for (const auto & sub : fs::directory_iterator(bdir, ec)) {
            if (!sub.is_directory()) continue;
            for (const auto & ent : fs::directory_iterator(sub.path(), ec)) {
                if (!ent.is_regular_file()) continue;
                st.blob_physical_bytes += physical_file_bytes(ent.path());
                st.unique_blobs++;
            }
        }
    }
    const fs::path edir = root / "experts";
    if (fs::exists(edir, ec)) {
        for (const auto & ent : fs::directory_iterator(edir, ec)) {
            if (!ent.is_regular_file()) continue;
            st.expert_physical_bytes += physical_file_bytes(ent.path());
            st.expert_manifests++;
        }
    }
    const fs::path mdir = root / "manifests";
    if (fs::exists(mdir, ec)) {
        for (const auto & ent : fs::directory_iterator(mdir, ec)) {
            if (!ent.is_regular_file()) continue;
            const std::string fn = ent.path().filename().string();
            if (fn.size() == 69 && fn.compare(64, 5, ".json") == 0) {
                st.manifest_bytes += physical_file_bytes(ent.path());
                std::ifstream f(ent.path());
                json j = json::parse(f, nullptr, false);
                if (!j.is_discarded()) {
                    st.manifests++;
                    if (j.value("pinned", false)) st.pinned_manifests++;
                    st.logical_ref_bytes += j.value("logical_bytes", uint64_t(0));
                }
            }
        }
    }
    const fs::path tdir = root / "tmp";
    if (fs::exists(tdir, ec)) {
        for (const auto & ent : fs::directory_iterator(tdir, ec)) {
            if (ent.is_regular_file()) st.tmp_files++;
        }
    }
    st.physical_bytes = st.blob_physical_bytes + st.expert_physical_bytes + st.manifest_bytes;
    return st;
}

continuum_storage_stats continuum_store::storage_stats() const {
    continuum_file_lock lk(lock_path(), false);
    return storage_stats_locked();
}

void continuum_store::pin_active(const std::string & ckpt_id) {
    std::lock_guard<std::mutex> lk(g_active_mu);
    g_active_refs[ckpt_id]++;
}

void continuum_store::unpin_active(const std::string & ckpt_id) {
    std::lock_guard<std::mutex> lk(g_active_mu);
    auto it = g_active_refs.find(ckpt_id);
    if (it == g_active_refs.end()) return;
    if (--it->second == 0) g_active_refs.erase(it);
}

bool continuum_store::is_active(const std::string & ckpt_id) {
    std::lock_guard<std::mutex> lk(g_active_mu);
    auto it = g_active_refs.find(ckpt_id);
    return it != g_active_refs.end() && it->second > 0;
}

uint64_t continuum_current_peak_rss_bytes() {
#ifdef _WIN32
    PROCESS_MEMORY_COUNTERS pmc{};
    if (GetProcessMemoryInfo(GetCurrentProcess(), &pmc, sizeof(pmc))) {
        return uint64_t(pmc.PeakWorkingSetSize);
    }
    return 0;
#else
    struct rusage ru{};
    if (getrusage(RUSAGE_SELF, &ru) == 0) {
        return uint64_t(ru.ru_maxrss) * 1024ULL;
    }
    return 0;
#endif
}

const char * continuum_expert_mode_name(continuum_expert_mode mode) {
    switch (mode) {
        case CONTINUUM_EXPERT_EMPTY:    return "empty";
        case CONTINUUM_EXPERT_SEED:     return "seed";
        case CONTINUUM_EXPERT_SAVED:    return "saved";
        case CONTINUUM_EXPERT_PRESERVE: return "preserve";
    }
    return "unknown";
}

bool continuum_parse_expert_mode(const std::string & s, continuum_expert_mode & out) {
    if (s.empty() || s == "empty" || s == "A" || s == "a") {
        out = CONTINUUM_EXPERT_EMPTY;
        return true;
    }
    if (s == "seed" || s == "B" || s == "b") {
        out = CONTINUUM_EXPERT_SEED;
        return true;
    }
    if (s == "saved" || s == "C" || s == "c") {
        out = CONTINUUM_EXPERT_SAVED;
        return true;
    }
    if (s == "preserve" || s == "D" || s == "d") {
        out = CONTINUUM_EXPERT_PRESERVE;
        return true;
    }
    return false;
}
