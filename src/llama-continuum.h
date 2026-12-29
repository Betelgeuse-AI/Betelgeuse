#pragma once

#include "llama.h"

#include <cstdint>
#include <functional>
#include <map>
#include <string>
#include <vector>

// Betelgeuse Continuum: content-addressed, integrity-checked, persistent inference state.

static constexpr const char * CONTINUUM_FORMAT_NAME    = "betelgeuse.continuum";
static constexpr uint32_t     CONTINUUM_FORMAT_VERSION = 1;
static constexpr uint32_t     CONTINUUM_STATE_VERSION  = 1;
static constexpr uint32_t     CONTINUUM_EXPERT_MAGIC   = 0x31505845u; // "EXP1"
static constexpr uint32_t     CONTINUUM_EXPERT_VERSION = 1;
static constexpr uint64_t     CONTINUUM_DEFAULT_MAX_BYTES = 10ULL * 1024ULL * 1024ULL * 1024ULL; // 10 GiB
static constexpr uint64_t     CONTINUUM_DEFAULT_TTL_SECS  = 7ULL * 86400ULL;                     // 7 days

enum continuum_expert_mode {
    CONTINUUM_EXPERT_EMPTY    = 0, // Mode A: context-only restore with empty expert residency
    CONTINUUM_EXPERT_SEED     = 1, // Mode B: restore with explicitly supplied expert seed manifest
    CONTINUUM_EXPERT_SAVED    = 2, // Mode C: restore with the checkpoint's saved expert manifest
    CONTINUUM_EXPERT_PRESERVE = 3, // Mode D: keep current live expert cache if compatible
};

struct continuum_config {
    std::string root_dir;
    uint64_t    max_bytes   = CONTINUUM_DEFAULT_MAX_BYTES;
    uint64_t    ttl_seconds = CONTINUUM_DEFAULT_TTL_SECS;
    bool        disabled    = false;

    static continuum_config from_env();
    static std::string      default_dir();
};

struct continuum_identity {
    std::string arch;
    std::string model_name;
    std::string model_fingerprint;
    uint32_t    state_format_version = CONTINUUM_STATE_VERSION;

    uint32_t n_layer             = 0;
    uint32_t n_vocab             = 0;
    uint32_t n_embd              = 0;
    uint32_t n_ctx_train         = 0;
    uint32_t n_ctx_seq           = 0;
    int32_t  rope_type           = 0;
    float    rope_freq_base      = 0.0f;
    float    rope_freq_scale     = 0.0f;
    std::string type_k;
    std::string type_v;
    std::string type_idx;
    bool     v_trans             = false;
    bool     flash_attn          = false;
    bool     basinkv_enabled     = false;
    int32_t  basinkv_page_tokens = 0;
    int32_t  basinkv_head_dim    = 0;
    uint32_t indexer_top_k       = 0;
    uint32_t indexer_head_size   = 0;
    bool     is_recurrent        = false;

    uint32_t    n_tokens         = 0;
    std::string tokens_sha256;
    int32_t     pos_min          = 0;
    int32_t     pos_max          = -1;
    int32_t     seq_id           = 0;
    std::string extra_config_hash;

    std::string to_json_string() const;
};

struct continuum_component {
    std::string name;
    std::string kind;
    uint32_t    version = 1;
    std::string blob;
    uint64_t    bytes   = 0;
    std::string meta_json; // optional small JSON object serialized as string
};

struct continuum_manifest {
    std::string format   = CONTINUUM_FORMAT_NAME;
    uint32_t    version  = CONTINUUM_FORMAT_VERSION;
    std::string ckpt_id;
    int64_t     created_unix     = 0;
    int64_t     last_access_unix = 0;
    bool        pinned           = false;
    std::string name;
    std::string parent_ckpt_id;
    std::string expert_manifest; // filename inside experts/ dir, or empty
    std::string expert_manifest_sha256;
    uint64_t    expert_manifest_bytes = 0;
    uint64_t    logical_bytes         = 0; // sum of unique referenced component bytes
    continuum_identity identity;
    std::vector<continuum_component> components;

    const continuum_component * find(const std::string & comp_name) const;
};

struct continuum_storage_stats {
    uint64_t physical_bytes       = 0; // unique physical disk bytes (blobs + experts + manifests)
    uint64_t blob_physical_bytes  = 0;
    uint64_t expert_physical_bytes = 0;
    uint64_t manifest_bytes       = 0;
    uint64_t logical_ref_bytes    = 0; // sum of logical bytes across all manifests
    uint64_t unique_blobs         = 0;
    uint64_t manifests            = 0;
    uint64_t pinned_manifests     = 0;
    uint64_t expert_manifests     = 0;
    uint64_t tmp_files            = 0;
};

struct continuum_gc_stats {
    uint64_t tmp_removed       = 0;
    uint64_t expired_manifests = 0;
    uint64_t evicted_manifests = 0;
    uint64_t orphan_blobs      = 0;
    uint64_t orphan_experts    = 0;
    uint64_t freed_bytes       = 0;
    uint64_t physical_after    = 0;
};

struct continuum_expert_restore_stats {
    int32_t  gpu_slots      = 0;
    int32_t  host_slots     = 0;
    int32_t  gpu_loaded     = 0;
    int32_t  host_loaded    = 0;
    uint64_t ssd_read_bytes = 0;
    uint64_t h2d_bytes      = 0;
    double   restore_ms     = 0.0;
};

struct continuum_sha256_ctx {
    uint32_t state[8];
    uint64_t count;
    uint8_t  buf[64];

    continuum_sha256_ctx();
    void update(const void * data, size_t len);
    std::string final_hex();
};

std::string continuum_sha256_hex(const void * data, size_t len);
std::string continuum_tokens_sha256(const llama_token * tokens, size_t n_tokens);
bool        continuum_is_valid_hex64(const std::string & s);
bool        continuum_is_safe_name(const std::string & s);
bool        continuum_identity_compatible(const continuum_identity & saved, const continuum_identity & current, std::string & err_out);

// Component registry entry for architecture-aware serialization.
struct continuum_component_handler {
    std::string name;
    std::string kind;
    uint32_t    version = 1;
    std::function<bool(const continuum_identity & id, std::string & err_out)> validate_compat;
};

class continuum_registry {
public:
    void register_handler(continuum_component_handler handler);
    const continuum_component_handler * find(const std::string & name) const;
    const std::vector<continuum_component_handler> & handlers() const { return items; }
    static continuum_registry create_default();

private:
    std::vector<continuum_component_handler> items;
};

// Portable advisory lock over <root>/store.lock.
class continuum_file_lock {
public:
    explicit continuum_file_lock(const std::string & path, bool exclusive = true);
    ~continuum_file_lock();

    continuum_file_lock(const continuum_file_lock &) = delete;
    continuum_file_lock & operator=(const continuum_file_lock &) = delete;

    bool locked() const { return is_locked; }

private:
    bool is_locked = false;
#ifdef _WIN32
    void * handle = nullptr;
#else
    int fd = -1;
#endif
};

// Streaming writer passed into put_blob_stream callbacks.
class continuum_blob_sink {
public:
    virtual ~continuum_blob_sink() = default;
    virtual bool write(const void * data, size_t len) = 0;
};

class continuum_store {
public:
    explicit continuum_store(const continuum_config & cfg);

    const continuum_config & config() const { return cfg; }
    bool ensure_dirs(std::string & err_out) const;

    // Content-addressed blob I/O (streaming, bounded RAM, SHA-256 verified).
    bool put_blob_stream(const std::function<bool(continuum_blob_sink & sink, std::string & err)> & writer,
                         std::string & out_sha256,
                         uint64_t & out_bytes,
                         uint64_t & out_written_bytes,
                         uint64_t & out_dedup_saved_bytes,
                         std::string & err_out,
                         bool nocow = false) const;

    bool put_blob_mem(const void * data, size_t len,
                      std::string & out_sha256,
                      uint64_t & out_written_bytes,
                      uint64_t & out_dedup_saved_bytes,
                      std::string & err_out) const;

    bool read_blob_stream(const std::string & sha256,
                          uint64_t expected_bytes,
                          bool verify_checksum,
                          const std::function<bool(const void * data, size_t len, std::string & err)> & consumer,
                          uint64_t & out_read_bytes,
                          std::string & err_out) const;

    bool read_blob_mem(const std::string & sha256,
                       uint64_t expected_bytes,
                       bool verify_checksum,
                       std::vector<uint8_t> & out_data,
                       std::string & err_out) const;

    // Independent expert residency manifest I/O (never embeds weights).
    bool put_expert_manifest(const void * data, size_t len,
                             std::string & out_id,
                             std::string & out_sha256,
                             uint64_t & out_written_bytes,
                             std::string & err_out) const;

    bool read_expert_manifest(const std::string & id_or_path,
                              std::vector<uint8_t> & out_data,
                              std::string & err_out) const;

    // Manifest publication and lookup.
    bool publish_manifest(continuum_manifest & manifest,
                          bool pin,
                          const std::string & name,
                          std::string & out_manifest_path,
                          uint64_t & out_physical_bytes,
                          std::string & err_out) const;

    bool load_manifest(const std::string & id_or_name, continuum_manifest & out_manifest, std::string & err_out) const;
    bool list_manifests(std::vector<continuum_manifest> & out_list, std::string & err_out) const;
    bool touch_manifest(const std::string & ckpt_id) const;

    bool verify_manifest_blobs(const continuum_manifest & manifest, bool verify_checksums, std::string & err_out) const;

    // Find the compatible manifest sharing the longest exact prefix of tokens.
    // For recurrent models, only manifests with saved.n_tokens <= tokens.size() are eligible.
    bool find_longest_prefix(const continuum_identity & current,
                             const llama_token * tokens,
                             size_t n_tokens,
                             uint32_t & out_match_len,
                             continuum_manifest & out_manifest,
                             std::string & err_out) const;

    bool delete_checkpoint(const std::string & id_or_name, bool force, uint64_t & out_freed_bytes, std::string & err_out) const;
    bool gc(int64_t now_unix, bool enforce_budget, continuum_gc_stats & out_stats, std::string & err_out) const;
    bool clear(bool force, continuum_gc_stats & out_stats, std::string & err_out) const;
    continuum_storage_stats storage_stats() const;

    // Active checkpoint protection (in-process refcounts prevent GC eviction while in use).
    static void pin_active(const std::string & ckpt_id);
    static void unpin_active(const std::string & ckpt_id);
    static bool is_active(const std::string & ckpt_id);

    std::string blob_path(const std::string & sha256) const;
    std::string manifest_path(const std::string & ckpt_id) const;
    std::string ref_path(const std::string & name) const;
    std::string expert_path(const std::string & id) const;
    std::string lock_path() const;

    // Deterministic checkpoint ID from identity + component digests.
    static std::string compute_ckpt_id(const continuum_identity & id,
                                       const std::vector<continuum_component> & comps);

private:
    continuum_config cfg;

    bool write_file_atomic(const std::string & final_path, const void * data, size_t len, std::string & err_out) const;
    bool gc_locked(int64_t now_unix, bool enforce_budget, const std::string & protect_id, continuum_gc_stats & out_stats, std::string & err_out) const;
    continuum_storage_stats storage_stats_locked() const;
    bool resolve_id_locked(const std::string & id_or_name, std::string & out_id, std::string & err_out) const;
};

struct continuum_save_options {
    std::string  name;
    bool         pin             = false;
    bool         save_experts    = true;
    bool         include_logits  = true;
    bool         include_sampler = true;
    llama_seq_id seq_id          = 0;
    std::vector<uint8_t> sampler_blob; // optional serialized server sampler state
    std::string  sampler_meta_json;
    std::string  parent_ckpt_id;
};

struct continuum_restore_options {
    std::string           ckpt_id_or_name;
    llama_seq_id          seq_id               = 0;
    continuum_expert_mode expert_mode          = CONTINUUM_EXPERT_EMPTY;
    std::string           expert_manifest_path; // Mode B (seed)
    bool                  restore_reuse_policy = true;
    bool                  verify_checksums     = true;
    bool                  restore_logits       = true;
};

struct continuum_save_result {
    bool        ok = false;
    std::string error;
    std::string ckpt_id;
    std::string name;
    std::string manifest_path;
    std::string expert_manifest;
    uint32_t    n_tokens          = 0;
    uint64_t    logical_bytes     = 0;
    uint64_t    written_bytes     = 0;
    uint64_t    dedup_saved_bytes = 0;
    uint64_t    physical_bytes    = 0;
    double      save_ms           = 0.0;
};

struct continuum_restore_result {
    bool        ok = false;
    std::string error;
    std::string ckpt_id;
    std::string name;
    uint32_t    n_tokens            = 0;
    bool        logits_restored     = false;
    bool        sampler_restored    = false;
    std::vector<llama_token> tokens;
    std::vector<uint8_t>     sampler_blob;
    std::string              sampler_meta_json;
    std::string              expert_mode;
    uint64_t    context_read_bytes  = 0;
    uint64_t    context_h2d_bytes   = 0;
    double      restore_ms          = 0.0;
    continuum_expert_restore_stats expert_stats;
    uint64_t    peak_rss_bytes      = 0;
};

uint64_t continuum_current_peak_rss_bytes();
const char * continuum_expert_mode_name(continuum_expert_mode mode);
bool continuum_parse_expert_mode(const std::string & s, continuum_expert_mode & out);
