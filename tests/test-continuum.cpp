#include "llama-continuum.h"

#include <cassert>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <string>
#include <vector>

namespace fs = std::filesystem;

static continuum_identity make_id(const std::vector<llama_token> & toks, bool is_recr = true) {
    continuum_identity id;
    id.arch = "nemochonk";
    id.model_name = "test-model";
    id.model_fingerprint = continuum_sha256_hex("model-v1", 8);
    id.state_format_version = CONTINUUM_STATE_VERSION;
    id.n_layer = 40;
    id.n_vocab = 262144;
    id.n_embd = 3584;
    id.n_ctx_train = 131072;
    id.n_ctx_seq = 135168;
    id.rope_type = 0;
    id.rope_freq_base = 1000000.0f;
    id.rope_freq_scale = 1.0f;
    id.type_k = "f16";
    id.type_v = "f16";
    id.type_idx = "f16";
    id.basinkv_enabled = true;
    id.basinkv_page_tokens = 256;
    id.basinkv_head_dim = 256;
    id.indexer_top_k = 2048;
    id.indexer_head_size = 128;
    id.is_recurrent = is_recr;
    id.n_tokens = uint32_t(toks.size());
    id.tokens_sha256 = continuum_tokens_sha256(toks.data(), toks.size());
    id.pos_min = 0;
    id.pos_max = int32_t(toks.size()) - 1;
    id.seq_id = 0;
    id.extra_config_hash = continuum_sha256_hex("extra", 5);
    return id;
}

static bool save_fake_ckpt(continuum_store & store, const std::vector<llama_token> & toks,
                           const std::vector<uint8_t> & shared_blob, const std::vector<uint8_t> & unique_blob,
                           bool pin, const std::string & name, std::string & out_id, std::string & out_err) {
    continuum_manifest m;
    m.identity = make_id(toks, true);
    std::string sha_t, sha_s, sha_u;
    uint64_t wb = 0, db = 0;
    if (!store.put_blob_mem(toks.data(), toks.size() * sizeof(llama_token), sha_t, wb, db, out_err)) return false;
    m.components.push_back({"tokens", "tokens_i32", 1, sha_t, toks.size() * sizeof(llama_token), ""});
    if (!store.put_blob_mem(shared_blob.data(), shared_blob.size(), sha_s, wb, db, out_err)) return false;
    m.components.push_back({"shared", "basinkv_chunk_v1", 1, sha_s, shared_blob.size(), ""});
    if (!store.put_blob_mem(unique_blob.data(), unique_blob.size(), sha_u, wb, db, out_err)) return false;
    m.components.push_back({"unique", "recurrent_v1", 1, sha_u, unique_blob.size(), ""});
    std::string mpath;
    uint64_t phys = 0;
    if (!store.publish_manifest(m, pin, name, mpath, phys, out_err)) return false;
    out_id = m.ckpt_id;
    return true;
}

int main() {
    // 1. FIPS 180-4 SHA-256 vectors.
    assert(continuum_sha256_hex("", 0) == "e3b0c44298fc1c149afbf4c8996fb92427ae41e4649b934ca495991b7852b855");
    assert(continuum_sha256_hex("abc", 3) == "ba7816bf8f01cfea414140de5dae2223b00361a396177a9cb410ff61f20015ad");

    const fs::path root = "/tmp/test_continuum_store_n32";
    std::error_code ec;
    fs::remove_all(root, ec);

    continuum_config cfg;
    cfg.root_dir = root.string();
    cfg.max_bytes = 256 * 1024; // 256 KiB budget for eviction tests
    cfg.ttl_seconds = 60;
    continuum_store store(cfg);
    std::string err;
    assert(store.ensure_dirs(err));

    // 2. Deduplication and physical storage accounting.
    std::vector<uint8_t> shared(64 * 1024, 0xAB);
    std::vector<uint8_t> u1(16 * 1024, 0x11);
    std::vector<uint8_t> u2(16 * 1024, 0x22);
    std::vector<llama_token> t1 = {1, 2, 3, 4, 5};
    std::vector<llama_token> t2 = {1, 2, 3, 4, 5, 6, 7};
    std::string id1, id2;
    assert(save_fake_ckpt(store, t1, shared, u1, true, "c1", id1, err));
    const auto st1 = store.storage_stats();
    assert(save_fake_ckpt(store, t2, shared, u2, false, "c2", id2, err));
    const auto st2 = store.storage_stats();
    // Shared 64 KiB blob must be stored and counted ONCE.
    assert(st2.unique_blobs == st1.unique_blobs + 2);
    assert(st2.logical_ref_bytes > st2.blob_physical_bytes);
    printf("PASS dedup: unique_blobs=%llu phys=%llu logical_ref=%llu\n",
           (unsigned long long) st2.unique_blobs,
           (unsigned long long) st2.blob_physical_bytes,
           (unsigned long long) st2.logical_ref_bytes);

    // 3. Longest prefix lookup & early-token invalidation.
    auto cur = make_id(t2, true);
    uint32_t mlen = 0;
    continuum_manifest matched;
    std::vector<llama_token> q_ext = {1, 2, 3, 4, 5, 6, 7, 8, 9};
    assert(store.find_longest_prefix(cur, q_ext.data(), q_ext.size(), mlen, matched, err));
    assert(mlen == 7 && matched.ckpt_id == id2);
    std::vector<llama_token> q_mid = {1, 2, 3, 4, 5, 99};
    assert(store.find_longest_prefix(cur, q_mid.data(), q_mid.size(), mlen, matched, err));
    assert(mlen == 5 && matched.ckpt_id == id1);
    std::vector<llama_token> q_early = {99, 2, 3, 4, 5, 6, 7};
    assert(!store.find_longest_prefix(cur, q_early.data(), q_early.size(), mlen, matched, err));
    printf("PASS prefix lookup & early invalidation\n");

    // 4. Compatibility fail-closed checks.
    auto bad_id = cur;
    bad_id.model_fingerprint = continuum_sha256_hex("model-v2", 8);
    assert(!continuum_identity_compatible(matched.identity, bad_id, err));
    bad_id = cur;
    bad_id.rope_freq_base = 500000.0f;
    assert(!continuum_identity_compatible(matched.identity, bad_id, err));
    bad_id = cur;
    bad_id.n_ctx_seq = 4; // smaller than n_tokens=5
    assert(!continuum_identity_compatible(matched.identity, bad_id, err));
    printf("PASS compatibility checks\n");

    // 5. Corruption detection fails closed.
    continuum_manifest m1;
    assert(store.load_manifest("c1", m1, err));
    assert(store.verify_manifest_blobs(m1, true, err));
    const std::string bpath = store.blob_path(m1.find("unique")->blob);
    std::vector<uint8_t> orig = u1;
    {
        std::ofstream f(bpath, std::ios::binary | std::ios::trunc);
        std::vector<uint8_t> mut = orig;
        mut[3] ^= 0x55;
        f.write(reinterpret_cast<const char *>(mut.data()), mut.size());
    }
    assert(!store.verify_manifest_blobs(m1, true, err));
    {
        std::ofstream f(bpath, std::ios::binary | std::ios::trunc);
        f.write(reinterpret_cast<const char *>(orig.data()), orig.size());
    }
    assert(store.verify_manifest_blobs(m1, true, err));
    printf("PASS corruption detection\n");

    // 6. Interrupted-write tmp cleanup + pinned delete protection + active ref protection.
    {
        std::ofstream f(root / "tmp" / "stale.tmp");
        f << "partial";
    }
    continuum_gc_stats gs{};
    assert(store.gc(0, false, gs, err));
    assert(gs.tmp_removed >= 1);
    uint64_t freed = 0;
    assert(!store.delete_checkpoint("c1", false, freed, err)); // pinned!
    continuum_store::pin_active(id2);
    assert(!store.delete_checkpoint("c2", false, freed, err)); // active!
    continuum_store::unpin_active(id2);
    assert(store.delete_checkpoint("c2", false, freed, err));
    // Shared blob must STILL exist because c1 references it!
    assert(store.verify_manifest_blobs(m1, true, err));
    printf("PASS tmp recovery, pinned/active protection, shared-blob safe delete\n");

    // 7. Oversized single checkpoint rejected without silently exceeding budget.
    std::vector<uint8_t> huge(300 * 1024, 0x77);
    std::string id_huge;
    assert(!save_fake_ckpt(store, {1, 2}, shared, huge, false, "huge", id_huge, err));
    assert(store.storage_stats().physical_bytes <= cfg.max_bytes);
    printf("PASS budget enforcement (rejected oversized checkpoint cleanly)\n");

    fs::remove_all(root, ec);
    printf("ALL CONTINUUM UNIT TESTS PASSED\n");
    return 0;
}
