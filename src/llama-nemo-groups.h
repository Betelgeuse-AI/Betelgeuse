#pragma once

#include "ggml-alloc.h"
#include "llama-nemo-pager.h"

// One decode slot. The router fence protects the scratch and the previous gather before slot reuse.
struct llama_nemo_groups {
    using kernel_fn = void (*)(void *, const void *, const void *, const float *, float *, void *, int, const int32_t *);
    kernel_fn kernel;
    ggml_context_ptr ctx;
    ggml_backend_buffer_ptr buf;
    ggml_tensor * input;
    ggml_tensor * out;
    ggml_tensor * scratch;
    cudaStream_t stream = nullptr;
    cudaEvent_t gate = nullptr;
    cudaEvent_t copied = nullptr;
    cudaEvent_t done = nullptr;
    int32_t hits[10], host[10];
    int n_hits = 0, n_host = 0, n_disk = 0;

    static void check(cudaError_t status) {
        llama_nemo_pager::check(status);
    }

    llama_nemo_groups(kernel_fn kernel, ggml_context_ptr space, ggml_backend_buffer_type_t buft, int capacity) : kernel(kernel), ctx(std::move(space)) {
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
    }

    ~llama_nemo_groups() {
        cudaStreamSynchronize(stream);
        cudaStreamDestroy(stream);
        for (auto ev : {gate, copied, done}) {
            cudaEventDestroy(ev);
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
            for (int j = 0; j < n_disk; ++j) {
                disk |= p.reads[j].slot == slot;
            }
            if (resident) {
                hits[n_hits++] = slot;
            } else if (!disk) {
                host[n_host++] = slot;
            }
        }
        GGML_ASSERT(n_hits + n_host + n_disk == 10);
        if (n_host) {
            check(cudaEventRecord(copied, p.stream));
        }
    }

    void issue(llama_nemo_pager & p, int il) {
        // N41-A short decode: no SSD pair fits. Merge promotions only when their estimated DMA fits the layer window plus launch slack.
        static constexpr int window_us[] = {
            0, 0, 0, 591, 619, 611, 0, 437, 603, 587, 563, 0, 387, 566, 543, 544, 0, 379, 546, 547,
            541, 0, 377, 556, 547, 551, 0, 384, 553, 535, 539, 0, 381, 553, 549, 0, 389, 555, 0, 0,
        };
        GGML_ASSERT(il >= 0 && il < int(sizeof(window_us)/sizeof(window_us[0])));
        check(cudaStreamWaitEvent(stream, gate, 0));
        int issued = 0;
        auto launch = [&](int n, const int32_t * group) {
            if (!n) {
                return;
            }
            kernel(stream, p.banks[0], p.banks[1], issued ? nullptr : (const float *) input->data, (float *) out->data, scratch->data, n, group);
            issued += n;
        };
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
        // BasinKV callbacks may already have drained some CQEs on this same thread.
        int consumed = 0;
        while (consumed < n_disk) {
            if (p.group_ready_n == consumed) {
                io_uring_cqe * cqe = nullptr;
                int rc;
                do {
                    rc = io_uring_wait_cqe(&p.ring, &cqe);
                } while (rc == -EINTR);
                GGML_ASSERT(rc == 0 && cqe);
                p.poll_demand();
                if (p.group_ready_n == consumed) {
                    // Streaming UP half may complete before DOWN; keep waiting for a full pair.
                    continue;
                }
            }
            check(cudaEventRecord(copied, p.stream));
            check(cudaStreamWaitEvent(stream, copied, 0));
            launch(p.group_ready_n - consumed, p.group_ready + consumed);
            consumed = p.group_ready_n;
        }
        GGML_ASSERT(issued == 10 && !p.pending);
        check(cudaEventRecord(done, stream));
    }
};
