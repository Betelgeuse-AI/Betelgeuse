#pragma once

#include "llama-model.h"
#include "llama-moe-cache-lru.h"
#include "llama-nemochonk-trace.h"

#include <cuda_runtime_api.h>
#include <liburing.h>
#include <sys/mman.h>

// One pager per CUDA context. The scheduler fences the previous layer before plan().
struct llama_nemo_pager {
    static constexpr size_t projection = BEL_NEMO_EXPERT_BYTES / 2;
    static constexpr size_t page = 4096;
    static constexpr size_t stride = projection + page;
    static constexpr int depth = 32;
    static constexpr int pf_experts = 16;
    static constexpr uint64_t PF_TAG = 1ULL << 63;
    static_assert(projection % page == 0);

    int fd = -1;
    std::vector<std::array<size_t, 2>> offsets;
    std::array<char *, 2> banks;
    std::vector<int> directory, keys, free_slots;
    std::vector<uint8_t> second_chance;
    std::vector<uint8_t> shadow;
    size_t shadow_hand = 0;
    size_t shadow_count = 0;
    size_t shadow_limit = 0;
    bool pressure = false;
    bool probation = false;
    bool keep_evicted = false;
    uint32_t disk_history = 0;
    size_t hand = 0;
    size_t bytes = 0;
    char * memory = nullptr;
    bool registered = false;
    cudaStream_t stream = nullptr;
    io_uring ring{};
    bool initialized = false;

    struct transfer {
        char * device;
        char * source;
        unsigned length;
    };
    std::array<transfer, depth> reads;
    int pending = 0;

    // Dedicated async prefetch staging ring (never evicts GPU slots on mispredict).
    // pf_state: 0=free, 1=inflight_unbound, 2=ready_unbound, 3=copying_to_gpu, 4=inflight_bound_to_demand
    std::array<uint8_t, pf_experts> pf_state{};
    std::array<uint8_t, pf_experts> pf_parts_done{};
    std::array<uint8_t, pf_experts> pf_parts_issued{};
    std::array<int32_t, pf_experts> pf_key{};
    std::array<std::array<char *, 2>, pf_experts> pf_dst{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_len{};
    std::array<std::array<unsigned, 2>, pf_experts> pf_pad{};
    std::array<std::array<bool, 2>, pf_experts> pf_part_ok{};
    std::vector<int32_t> pf_dir;
    int pf_inflight = 0;
    int pf_demand_wait = 0;
    uint64_t pf_submitted = 0;
    uint64_t pf_bytes = 0;
    uint64_t pf_hits = 0;
    uint64_t pf_ontime = 0;
    uint64_t pf_late = 0;
    uint64_t pf_wasted = 0;
    size_t host_hits = 0;
    size_t saves = 0;
    size_t read_bytes = 0;
    uint64_t completed_reads = 0;
    uint64_t completed_bytes = 0;

    ~llama_nemo_pager() {
        if (initialized) io_uring_queue_exit(&ring);
        if (stream) {
            cudaStreamSynchronize(stream);
            cudaStreamDestroy(stream);
        }
        if (registered) cudaHostUnregister(memory);
        if (memory) munmap(memory, bytes);
    }

    void init(size_t mib, const moe_cache_lru & lru, const std::vector<ggml_tensor *> & pool) {
        if (fd < 0 || pool.size() != 2 || mib < 2048 || mib > 65536) {
            throw std::runtime_error("Nemo pager needs mapped experts and a victim budget of 2048..65536 MiB");
        }
        for (size_t i = 0; i < 2; ++i) {
            banks[i] = static_cast<char *>(pool[i]->data);
        }
        bytes = mib * 1024 * 1024;
        const size_t stage_bytes = (depth + pf_experts * 2) * stride;
        const int slots = (bytes - stage_bytes) / BEL_NEMO_EXPERT_BYTES;
        directory.assign(lru.crf.size(), -1);
        pf_dir.assign(lru.crf.size(), -1);
        pf_key.fill(-1);
        pf_state.fill(0);
        pf_parts_done.fill(0);
        pf_parts_issued.fill(0);
        keys.assign(slots, -1);
        second_chance.resize(slots);
        const char * flag = std::getenv("BEL_NEMO_SHADOW");
        const char * nosh = std::getenv("BEL_NEMO_NO_SHADOW");
        if (flag && std::atoi(flag) != 0 && !(nosh && std::atoi(nosh) != 0)) {
            shadow_limit = std::min(lru.n_slots / 3, slots / 8);
            shadow.resize(slots);
            const char * mode = std::getenv("BEL_NEMO_PRESSURE");
            pressure = mode && std::atoi(mode) != 0;
            probation = mode && std::atoi(mode) == 2;
        }
        const char * ke = std::getenv("BEL_NEMO_KEEP_EVICTED");
        keep_evicted = ke && std::atoi(ke) != 0;
        for (int i = slots - 1; i >= 0; --i) free_slots.push_back(i);
        if (io_uring_queue_init(depth + pf_experts * 2, &ring, 0) < 0) {
            throw std::runtime_error("Nemo io_uring setup failed");
        }
        initialized = true;
        void * base = mmap(nullptr, bytes, PROT_READ | PROT_WRITE, MAP_ANONYMOUS | MAP_PRIVATE, -1, 0);
        if (base == MAP_FAILED) throw std::runtime_error("Nemo victim allocation failed");
        memory = static_cast<char *>(base);
        if (cudaHostRegister(memory, bytes, cudaHostRegisterDefault) != cudaSuccess) {
            throw std::runtime_error("Nemo victim registration failed");
        }
        registered = true;
        if (cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) != cudaSuccess) {
            throw std::runtime_error("Nemo DMA stream creation failed");
        }
        LLAMA_LOG_INFO("Nemo pager: GPU %d, host %d slots, %d projection stages\n", lru.n_slots, slots, depth);
    }

    char * host(int slot, int part) const {
        return memory + (depth + pf_experts * 2) * stride + (size_t(slot) * 2 + part) * projection;
    }

    char * pf_stage(int pf_slot, int part) const {
        return memory + (depth + size_t(pf_slot) * 2 + part) * stride;
    }

    void handle_pf_cqe(uint64_t tag, int res) {
        const int ps = int((tag & ~PF_TAG) >> 1);
        const int part = int(tag & 1);
        if (res != int(pf_len[ps][part])) GGML_ABORT("Nemo PF short read: %d / %u", res, pf_len[ps][part]);
        ++completed_reads;
        completed_bytes += res;
        pf_part_ok[ps][part] = true;
        pf_parts_done[ps]++;
        if (pf_dst[ps][part] != nullptr) {
            check(cudaMemcpyAsync(pf_dst[ps][part], pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
            pf_dst[ps][part] = nullptr;
            --pf_demand_wait;
        }
        if (pf_parts_done[ps] == 2) {
            --pf_inflight;
            if (pf_state[ps] == 1) {
                pf_state[ps] = 2; // ready (unbound)
            } else if (pf_state[ps] == 4) {
                pf_state[ps] = 3; // bound demand H2D queued; free only after stream sync in finish()
            }
        }
    }

    void poll_pf_cqes() {
        io_uring_cqe * cqe = nullptr;
        while (io_uring_peek_cqe(&ring, &cqe) == 0 && cqe != nullptr) {
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (!(tag & PF_TAG)) break; // leave demand CQEs for finish()
            handle_pf_cqe(tag, cqe->res);
            io_uring_cqe_seen(&ring, cqe);
            cqe = nullptr;
        }
    }

    void prefetch_submit(int tgt_il, const moe_cache_lru & lru, const int32_t * pred_ids,
                         const float * pred_scores, int n_pred, float tau, int budget) {
        poll_pf_cqes();
        // Reclaim ONLY unbound ready buffers from other layers (never 3=copying or 4=bound).
        for (int s = 0; s < pf_experts; ++s) {
            if (pf_state[s] == 2 && pf_key[s] >= 0 && lru.key_layer(pf_key[s]) != tgt_il) {
                pf_dir[pf_key[s]] = -1;
                pf_key[s] = -1;
                pf_state[s] = 0;
                ++pf_wasted;
            }
        }
        int issued = 0;
        for (int i = 0; i < n_pred && issued < budget; ++i) {
            if (pred_scores && pred_scores[i] < tau) continue;
            const int e = pred_ids[i];
            if (e < 0 || e >= lru.n_expert) continue;
            if (lru.slot_map[tgt_il][e] < lru.n_slots) continue; // already in GPU
            const int key = lru.make_key(tgt_il, e);
            if (directory[key] >= 0) continue;                   // already in host RAM
            if (pf_dir[key] >= 0) continue;                      // already in prefetch ring
            int ps = -1;
            for (int s = 0; s < pf_experts; ++s) {
                if (pf_state[s] == 0) { ps = s; break; }
            }
            if (ps < 0) break;
            pf_state[ps] = 1;
            pf_key[ps] = key;
            pf_parts_done[ps] = 0;
            pf_parts_issued[ps] = 2;
            pf_dir[key] = ps;
            for (int part = 0; part < 2; ++part) {
                const size_t offset = offsets[tgt_il][part] + size_t(e) * projection;
                const size_t pad = offset % page;
                const unsigned len = pad ? stride : projection;
                pf_len[ps][part] = len;
                pf_pad[ps][part] = pad;
                pf_dst[ps][part] = nullptr;
                pf_part_ok[ps][part] = false;
                auto * sqe = io_uring_get_sqe(&ring);
                if (!sqe) { pf_state[ps] = 0; pf_dir[key] = -1; pf_key[ps] = -1; return; }
                io_uring_prep_read(sqe, fd, pf_stage(ps, part), len, offset - pad);
                io_uring_sqe_set_data64(sqe, PF_TAG | (uint64_t(ps) << 1) | uint64_t(part));
                pf_bytes += len;
            }
            ++pf_inflight;
            ++pf_submitted;
            ++issued;
        }
        if (issued > 0) submit();
    }

    double eviction_score(const moe_cache_lru & lru, int key) const {
        const double age = lru.eff_age(key);
        return pressure ? age / std::sqrt(2.0 * lru.crf[key] - 1.0) : age;
    }

    int reserve(const moe_cache_lru & lru, int layer, int key, bool promotion) {
        // Keep shadows for cheap promotions until disk misses compete for capacity.
        const size_t limit = pressure && disk_history ? std::min<size_t>(shadow_limit, 16) : shadow_limit;
        int slot;
        if (!free_slots.empty()) {
            slot = free_slots.back();
            free_slots.pop_back();
        } else if (shadow_count > (promotion ? limit : limit / 2)) {
            // Reclaim duplicates first under SSD pressure. Their H2Ds precede this save on the same stream.
            while (!shadow[shadow_hand]) {
                shadow_hand = (shadow_hand + 1) % keys.size();
            }
            slot = shadow_hand;
            shadow_hand = (shadow_hand + 1) % keys.size();
            directory[keys[slot]] = -1;
        } else if (shadow_limit) {
            // Sample last demand times, not the order in which pairs left the GPU.
            double oldest = -1;
            slot = -1;
            for (int i = 0; i < 64 || slot < 0; ++i) {
                const int candidate = hand;
                hand = (hand + 1) % keys.size();
                const int cached = keys[candidate];
                if (lru.is_selected(layer, cached) || shadow[candidate]) {
                    continue;
                }
                const double age = eviction_score(lru, cached);
                if (age > oldest) {
                    oldest = age;
                    slot = candidate;
                }
            }
            if (!keep_evicted && pressure && eviction_score(lru, key) >= oldest) {
                return -1;
            }
            directory[keys[slot]] = -1;
        } else {
            // A second chance for recurring experts. Never evict a pending promotion.
            for (;;) {
                slot = hand;
                hand = (hand + 1) % keys.size();
                if (lru.is_selected(layer, keys[slot])) continue;
                if (!second_chance[slot]) break;
                second_chance[slot] = 0;
            }
            directory[keys[slot]] = -1;
        }
        if (shadow_limit && shadow[slot]) {
            shadow[slot] = 0;
            --shadow_count;
        }
        GGML_ASSERT(directory[key] == -1);
        directory[key] = slot;
        keys[slot] = key;
        second_chance[slot] = lru.crf[key] >= 1.5f;
        return slot;
    }

    static void check(cudaError_t status) {
        if (status != cudaSuccess) GGML_ABORT("Nemo DMA: %s", cudaGetErrorString(status));
    }

    void submit() {
        while (io_uring_sq_ready(&ring)) {
            const int n = io_uring_submit(&ring);
            if (n <= 0 && n != -EINTR) GGML_ABORT("Nemo submission failed: %d", n);
        }
    }

    void finish() {
        while (pending || pf_demand_wait) {
            io_uring_cqe * cqe = nullptr;
            const int rc = io_uring_wait_cqe(&ring, &cqe);
            if (rc == -EINTR) continue;
            if (rc < 0) GGML_ABORT("Nemo completion failed: %d", rc);
            const uint64_t tag = io_uring_cqe_get_data64(cqe);
            if (tag & PF_TAG) {
                handle_pf_cqe(tag, cqe->res);
                io_uring_cqe_seen(&ring, cqe);
                continue;
            }
            const transfer & t = reads[tag];
            if (cqe->res != int(t.length)) GGML_ABORT("Nemo short read: %d / %u", cqe->res, t.length);
            ++completed_reads;
            completed_bytes += cqe->res;
            check(cudaMemcpyAsync(t.device, t.source, projection, cudaMemcpyHostToDevice, stream));
            io_uring_cqe_seen(&ring, cqe);
            --pending;
        }
        check(cudaStreamSynchronize(stream));
        for (int s = 0; s < pf_experts; ++s) {
            if (pf_state[s] == 3) {
                if (pf_key[s] >= 0) pf_dir[pf_key[s]] = -1;
                pf_key[s] = -1;
                pf_state[s] = 0;
            }
        }
    }

    void start(int layer, moe_cache_lru & lru, const std::vector<moe_cache_lru::fill> & fills,
               const std::vector<int32_t> & previous, bool overlap) {
        host_hits = saves = read_bytes = 0;
        GGML_ASSERT(pending == 0);
        for (const auto & f : fills) {
            const int key = lru.make_key(layer, f.expert);
            const int src = directory[key];
            const int victim = previous[f.slot];
            int dst = -1;
            if (victim >= 0 && directory[victim] >= 0) {
                // The immutable pair still has its original host copy.
                const int slot = directory[victim];
                GGML_ASSERT(shadow_limit && shadow[slot]);
                shadow[slot] = 0;
                --shadow_count;
                second_chance[slot] = lru.crf[victim] >= 1.5f;
            } else if (victim >= 0) {
                dst = reserve(lru, layer, victim, src >= 0);
            }
            if (dst >= 0) ++saves;
            if (src >= 0) ++host_hits;
            for (int part = 0; part < 2; ++part) {
                char * gpu = banks[part] + f.slot * projection;
                if (dst >= 0) {
                    check(cudaMemcpyAsync(host(dst, part), gpu, projection, cudaMemcpyDeviceToHost, stream));
                }
                if (src >= 0) {
                    check(cudaMemcpyAsync(gpu, host(src, part), projection, cudaMemcpyHostToDevice, stream));
                    continue;
                }
                const int ps = pf_dir[key];
                if (ps >= 0 && (pf_state[ps] == 1 || pf_state[ps] == 2 || pf_state[ps] == 4)) {
                    if (part == 0) ++pf_hits;
                    if (pf_part_ok[ps][part]) {
                        if (part == 0) ++pf_ontime;
                        check(cudaMemcpyAsync(gpu, pf_stage(ps, part) + pf_pad[ps][part], projection, cudaMemcpyHostToDevice, stream));
                    } else {
                        if (part == 0) ++pf_late;
                        pf_dst[ps][part] = gpu;
                        ++pf_demand_wait;
                    }
                    if (part == 1) {
                        pf_state[ps] = (pf_parts_done[ps] == 2) ? 3 : 4;
                        pf_dir[key] = -1; // demand now owns this buffer until finish() syncs
                    }
                    continue;
                }
                const size_t offset = offsets[layer][part] + f.expert * projection;
                const size_t pad = offset % page;
                char * stage = memory + pending * stride;
                const unsigned len = pad ? stride : projection;
                auto * sqe = io_uring_get_sqe(&ring);
                GGML_ASSERT(sqe);
                io_uring_prep_read(sqe, fd, stage, len, offset - pad);
                io_uring_sqe_set_data64(sqe, pending);
                reads[pending++] = {gpu, stage + pad, len};
                read_bytes += len;
                if (pending == depth) {
                    submit();
                    finish();
                }
            }
            // A later D2H on the same stream can reuse this slot after both H2Ds.
            if (src >= 0 && shadow_limit) {
                GGML_ASSERT(!shadow[src]);
                shadow[src] = 1;
                second_chance[src] = 0;
                ++shadow_count;
            } else if (src >= 0) {
                directory[key] = -1;
                keys[src] = -1;
                free_slots.push_back(src);
            }
        }
        disk_history = (disk_history << 1) | (read_bytes != 0);
        lru.recyclable.clear();
        if (probation && disk_history && lru.n_filled == lru.n_slots && fills.size() <= BEL_NEMO_TOPK) {
            // Recycle low-frequency promotions before paying for another GPU eviction.
            for (const auto & f : fills) {
                const int key = lru.make_key(layer, f.expert);
                if (directory[key] >= 0 && lru.crf[key] < 8.0f) {
                    lru.recyclable.push_back(f.slot);
                }
            }
        }
        submit();
        if (!overlap && !fills.empty()) finish();
    }
};
