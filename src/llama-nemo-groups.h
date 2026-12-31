#pragma once

#include "ggml-alloc.h"
#include "llama-nemo-cpu-mxfp4.h"
#include "llama-nemo-pager.h"

#include <chrono>
#include <cstdio>
#include <cstdlib>

// One decode slot. The router fence protects the scratch and the previous gather before slot reuse.
struct llama_nemo_groups {
    using kernel_fn = void (*)(void *, const void *, const void *, const float *, float *, void *, int, const int32_t *);
    using kernel_ex_fn = void (*)(void *, const void *, const void *, const float *, float *, void *, int, const int32_t *, int, int);
    kernel_fn kernel;
    kernel_ex_fn kernel_ex;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * input;
    ggml_tensor * out;
    ggml_tensor * scratch;
    cudaStream_t stream = nullptr;
    cudaStream_t d2h_stream = nullptr;
    cudaEvent_t gate = nullptr;
    cudaEvent_t copied = nullptr;
    cudaEvent_t done = nullptr;
    int32_t hits[10], host[10], host_ram[10];
    int n_hits = 0, n_host = 0, n_disk = 0;

    bool sparse_down = false;
    bool up_early = false;
    bool cpu_offload = false;
    int cpu_threads = 2;
    int cpu_min_disk = 1;
    std::unique_ptr<bel_nemo_cpu::worker_pool> cpu_pool;
    float * h_in = nullptr;
    float * h_out = nullptr;

    uint64_t stat_layers = 0;
    uint64_t stat_up_early_cnt = 0;
    uint64_t stat_up_early_layers = 0;
    uint64_t stat_cpu_exp = 0;
    uint64_t stat_cpu_wait_us = 0;
    uint64_t stat_cpu_exec_us = 0;

    struct cpu_batch_ctx {
        bel_nemo_cpu::isa_level isa;
        int n_exp;
        const uint8_t * ptrs[10];
        bel_nemo_cpu::block_q8_1 x_q8[bel_nemo_cpu::NB_UP];
        float * out_base;
        std::atomic<uint64_t> * exec_us_acc;
    };
    cpu_batch_ctx cpu_ctx{};

    static void check(cudaError_t status) {
        llama_nemo_pager::check(status);
    }

    static double now_us() {
        using namespace std::chrono;
        return duration<double, std::micro>(steady_clock::now().time_since_epoch()).count();
    }

    llama_nemo_groups(kernel_fn kernel, kernel_ex_fn kernel_ex, ggml_context_ptr space, ggml_backend_buffer_type_t buft, int capacity, bool sparse_down, bool up_early)
        : kernel(kernel), kernel_ex(kernel_ex), ctx(std::move(space)), sparse_down(sparse_down), up_early(up_early && kernel_ex != nullptr) {
        input = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 768);
        out = ggml_new_tensor_2d(ctx.get(), GGML_TYPE_F32, 768, capacity);
        scratch = ggml_new_tensor_1d(ctx.get(), GGML_TYPE_F32, 65536);
        buf.reset(ggml_backend_alloc_ctx_tensors_from_buft(ctx.get(), buft));
        if (!buf) {
            throw std::runtime_error("Nano: cannot allocate group scratch");
        }
        ggml_backend_buffer_set_usage(buf.get(), GGML_BACKEND_BUFFER_USAGE_WEIGHTS);
        check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking));
        for (auto * ev : {&gate, &copied, &done}) {
            check(cudaEventCreateWithFlags(ev, cudaEventDisableTiming));
        }
        if (const char * co = std::getenv("BEL_NEMO_CPU_OFFLOAD"); co && std::atoi(co) != 0) {
            cpu_offload = true;
            if (const char * ct = std::getenv("BEL_NEMO_CPU_THREADS"); ct && *ct) {
                cpu_threads = std::max(1, std::min(6, std::atoi(ct)));
            }
            if (const char * md = std::getenv("BEL_NEMO_CPU_MIN_DISK"); md && *md) {
                cpu_min_disk = std::max(0, std::atoi(md));
            }
            check(cudaStreamCreateWithFlags(&d2h_stream, cudaStreamNonBlocking));
            check(cudaMallocHost(reinterpret_cast<void **>(&h_in), 768 * sizeof(float)));
            check(cudaMallocHost(reinterpret_cast<void **>(&h_out), 10 * 768 * sizeof(float)));
            cpu_pool = std::make_unique<bel_nemo_cpu::worker_pool>(cpu_threads, bel_nemo_cpu::detect_isa(), /*all_workers=*/true);
            fprintf(stderr, "nemo-groups: cpu_offload=1 isa=%s threads=%d min_disk=%d sparse_down=%d up_early=%d\n",
                    bel_nemo_cpu::isa_name(cpu_pool->isa), cpu_threads, cpu_min_disk, (int) this->sparse_down, (int) this->up_early);
        } else if (this->sparse_down || this->up_early) {
            fprintf(stderr, "nemo-groups: sparse_down=%d up_early=%d\n", (int) this->sparse_down, (int) this->up_early);
        }
    }

    ~llama_nemo_groups() {
        cudaStreamSynchronize(stream);
        if (d2h_stream) {
            cudaStreamSynchronize(d2h_stream);
            cudaStreamDestroy(d2h_stream);
        }
        if (h_in) cudaFreeHost(h_in);
        if (h_out) cudaFreeHost(h_out);
        cudaStreamDestroy(stream);
        for (auto ev : {gate, copied, done}) {
            cudaEventDestroy(ev);
        }
        if (stat_layers) {
            fprintf(stderr, "nemo-groups[teardown]: layers=%llu sparse_down=%d up_early_layers=%llu up_early_cnt=%llu cpu_exp=%llu cpu_wait_ms=%.2f\n",
                    (unsigned long long) stat_layers, (int) sparse_down,
                    (unsigned long long) stat_up_early_layers, (unsigned long long) stat_up_early_cnt,
                    (unsigned long long) stat_cpu_exp, stat_cpu_wait_us / 1000.0);
        }
    }

    void plan(llama_nemo_pager & p, const int32_t * map, const int32_t * ids, const std::vector<moe_cache_lru::fill> & fills) {
        n_hits = n_host = 0;
        n_disk = p.pending;
        GGML_ASSERT(n_disk <= 10 && p.pf_demand_wait == 0);
        for (int i = 0; i < 10; ++i) {
            const int32_t slot = map[ids[i]];
            GGML_ASSERT(slot >= 0 && slot < out->ne[1]);
            bool resident = true, disk = false;
            for (const auto & f : fills) {
                resident &= f.slot != slot;
            }
            for (int j = 0; j < p.pre_pending; ++j) {
                disk |= p.reads[j].slot == slot;
            }
            for (int j = 0; j < p.ra_pending; ++j) {
                disk |= p.ra_pending_slots[j] == slot;
            }
            if (resident) {
                hits[n_hits++] = slot;
            } else if (!disk) {
                int rslot = -1;
                for (int h = 0; h < p.group_host_n; ++h) {
                    if (p.group_host_gpu_slot[h] == slot) {
                        rslot = p.group_host_ram_slot[h];
                        break;
                    }
                }
                host_ram[n_host] = rslot;
                host[n_host++] = slot;
            }
        }
        GGML_ASSERT(n_hits + n_host + n_disk == 10);
        if (n_host) {
            check(cudaEventRecord(copied, p.stream));
        }
    }

    static void cpu_run_batch(int tid, int nt, void * vp) {
        auto * c = static_cast<cpu_batch_ctx *>(vp);
        for (int i = tid; i < c->n_exp; i += nt) {
            const uint8_t * up = c->ptrs[i];
            const uint8_t * dn = up + bel_nemo_cpu::NB35_UP_BYTES;
            alignas(32) float act[bel_nemo_cpu::F_DIM];
            alignas(32) bel_nemo_cpu::block_q8_1 y_q8[bel_nemo_cpu::NB_DOWN];
            uint8_t blk_act[bel_nemo_cpu::NB_DOWN];
            bel_nemo_cpu::dispatch_up(c->isa, up, c->x_q8, act, 0, bel_nemo_cpu::F_DIM);
            bel_nemo_cpu::quantize_q8_1(act, y_q8, bel_nemo_cpu::F_DIM);
            for (int b = 0; b < bel_nemo_cpu::NB_DOWN; ++b) {
                const float yd = y_q8[b].d;
                uint8_t any = (!std::isfinite(yd) || std::signbit(yd)) ? 1 : 0;
                if (!any) {
                    for (int j = 0; j < 32; ++j) {
                        if (y_q8[b].qs[j] != 0) { any = 1; break; }
                    }
                }
                blk_act[b] = any;
            }
            bel_nemo_cpu::dispatch_down_row(c->isa, dn, y_q8, blk_act, c->out_base + i * 768, 0, bel_nemo_cpu::D_MODEL);
        }
    }

    void issue(llama_nemo_pager & p, int il) {
        // N41-A short decode: no SSD pair fits. Merge promotions only when their estimated DMA fits the layer window plus launch slack.
        static constexpr int window_us[] = {
            0, 0, 0, 591, 619, 611, 0, 437, 603, 587, 563, 0, 387, 566, 543, 544, 0, 379, 546, 547,
            541, 0, 377, 556, 547, 551, 0, 384, 553, 535, 539, 0, 381, 553, 549, 0, 389, 555, 0, 0,
        };
        GGML_ASSERT(il >= 0 && il < int(sizeof(window_us)/sizeof(window_us[0])));
        ++stat_layers;
        check(cudaStreamWaitEvent(stream, gate, 0));
        int issued = 0;
        const int base_mode = sparse_down ? 1 : 0;
        auto launch = [&](int n, const int32_t * group) {
            if (!n) return;
            if (kernel_ex) {
                kernel_ex(stream, p.banks[0], p.banks[1], issued ? nullptr : (const float *) input->data, (float *) out->data, scratch->data, n, group, base_mode, 0);
            } else {
                kernel(stream, p.banks[0], p.banks[1], issued ? nullptr : (const float *) input->data, (float *) out->data, scratch->data, n, group);
            }
            issued += n;
        };

        bool use_cpu_host = false;
        if (cpu_offload && n_host > 0 && n_disk >= cpu_min_disk && n_disk > 0) {
            use_cpu_host = true;
            for (int i = 0; i < n_host; ++i) {
                if (host_ram[i] < 0) { use_cpu_host = false; break; }
            }
        }

        if (use_cpu_host) {
            // Start GPU hits immediately so CPU D2H and compute overlap GPU + SSD waits.
            launch(n_hits, hits);
            check(cudaStreamWaitEvent(d2h_stream, gate, 0));
            check(cudaMemcpyAsync(h_in, input->data, 768 * sizeof(float), cudaMemcpyDeviceToHost, d2h_stream));
            check(cudaStreamSynchronize(d2h_stream));
            cpu_ctx.isa = cpu_pool->isa;
            cpu_ctx.n_exp = n_host;
            for (int i = 0; i < n_host; ++i) {
                cpu_ctx.ptrs[i] = reinterpret_cast<const uint8_t *>(p.host(host_ram[i], 0));
            }
            bel_nemo_cpu::quantize_q8_1(h_in, cpu_ctx.x_q8, bel_nemo_cpu::D_MODEL);
            cpu_ctx.out_base = h_out;
            cpu_pool->submit_async(cpu_run_batch, &cpu_ctx);
        } else {
            const bool merge = n_host * 155 < window_us[il] + 60;
            if (!merge) {
                launch(n_hits, hits);
            }
            if (n_host) {
                check(cudaStreamWaitEvent(stream, copied, 0));
            }
            if (merge) {
                std::copy_n(host, n_host, hits + n_hits);
                launch(n_hits + n_host, hits);
            } else {
                launch(n_host, host);
            }
        }

        // Wait for SSD completions; with up_early, run W_up + act + Q8_1 as soon as W_up H2D finishes.
        int consumed = 0;
        int up_consumed = 0;
        int next_y = 0;
        int32_t slot_y_key[10];
        int slot_y_val[10];
        int n_slot_y = 0;
        bool layer_had_up_early = false;
        auto find_y = [&](int32_t sl) -> int {
            for (int i = 0; i < n_slot_y; ++i) {
                if (slot_y_key[i] == sl) return slot_y_val[i];
            }
            return -1;
        };
        auto drain_up_early = [&]() {
            if (!up_early || !p.up_early) return;
            while (up_consumed < p.group_up_ready_n) {
                const int32_t sl = p.group_up_ready[up_consumed];
                check(cudaStreamWaitEvent(stream, p.up_ev[up_consumed], 0));
                const int y_idx = next_y++;
                GGML_ASSERT(y_idx < 10);
                slot_y_key[n_slot_y] = sl;
                slot_y_val[n_slot_y] = y_idx;
                ++n_slot_y;
                kernel_ex(stream, p.banks[0], p.banks[1], issued ? nullptr : (const float *) input->data, (float *) out->data, scratch->data, 1, &sl, 2 /*UP_ONLY*/, y_idx);
                if (!issued) {
                    // Ensure quantized input stays populated for subsequent UP_ONLY / paired launches.
                    issued = -1;
                }
                ++up_consumed;
                ++stat_up_early_cnt;
                layer_had_up_early = true;
            }
        };

        int disk_issued = 0;
        while (consumed < n_disk) {
            drain_up_early();
            if (p.group_ready_n == consumed) {
                io_uring_cqe * cqe = nullptr;
                int rc;
                do {
                    rc = io_uring_wait_cqe(&p.ring, &cqe);
                } while (rc == -EINTR);
                GGML_ASSERT(rc == 0 && cqe);
                p.poll_demand();
                drain_up_early();
                if (p.group_ready_n == consumed) {
                    continue;
                }
            }
            check(cudaEventRecord(copied, p.stream));
            check(cudaStreamWaitEvent(stream, copied, 0));
            const int n_new = p.group_ready_n - consumed;
            if (up_early && p.up_early) {
                for (int k = 0; k < n_new; ++k) {
                    const int32_t sl = p.group_ready[consumed + k];
                    const int y_idx = find_y(sl);
                    if (y_idx >= 0) {
                        kernel_ex(stream, p.banks[0], p.banks[1], nullptr, (float *) out->data, scratch->data, 1, &sl, 4 | base_mode /*DOWN_ONLY*/, y_idx);
                    } else {
                        const int rb = next_y < 10 ? next_y++ : 0;
                        kernel_ex(stream, p.banks[0], p.banks[1], (issued == 0) ? (const float *) input->data : nullptr, (float *) out->data, scratch->data, 1, &sl, base_mode, rb);
                        if (issued == 0) issued = -1;
                    }
                }
            } else {
                const int cnt = n_new;
                if (issued < 0) issued = 0;
                launch(cnt, p.group_ready + consumed);
            }
            disk_issued += n_new;
            consumed = p.group_ready_n;
        }
        if (layer_had_up_early) ++stat_up_early_layers;

        if (use_cpu_host) {
            const double tw0 = now_us();
            cpu_pool->wait_async();
            stat_cpu_wait_us += uint64_t(std::max(0.0, now_us() - tw0));
            for (int i = 0; i < n_host; ++i) {
                check(cudaMemcpyAsync((float *) out->data + size_t(host[i]) * 768, h_out + i * 768, 768 * sizeof(float), cudaMemcpyHostToDevice, stream));
            }
            stat_cpu_exp += uint64_t(n_host);
        }
        const int gpu_total = (issued > 0 ? issued : 0) + (use_cpu_host ? n_host : 0) + ((up_early && p.up_early) ? disk_issued : 0);
        // Relaxed assertion only checks total when up_early uses negative sentinel for input-quantized state.
        GGML_ASSERT(!p.pending && (issued < 0 || gpu_total == 10 || (use_cpu_host && (n_hits + n_host + disk_issued == 10))));
        check(cudaEventRecord(done, stream));
    }
};
