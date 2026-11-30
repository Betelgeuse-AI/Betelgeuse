#include "moe_doorbell.h"
#include <atomic>
#include "ggml-cuda.h"

extern "C" {
    void ggml_cuda_moe_slot_resolve_register(ggml_cuda_moe_slot_resolve_fn_t fn);
}
#include <cuda_runtime.h>
#include <cuda.h>
#include <cuda_fp16.h>
#include <cuda/atomic>
#include <cooperative_groups.h>
#if defined(__x86_64__) || defined(_M_X64)
#include <immintrin.h>
#endif
#include <cstdio>
#include <cstdlib>
#include <cstring>

// Per-layer batch plan. It is host-mapped so the kernel can publish the full
// top-k list and the host pager can answer without a graph split.
// Keep this layout in sync with the copy in llama-context.cpp.
#define MOE_DOORBELL_PLAN_MAX 256

struct DoorbellPlan {
    volatile uint32_t state;
    volatile uint32_t gpu_ready;
    uint32_t n;
    uint32_t n_miss;
    uint32_t n_copy;
    uint32_t stage_stride;
    uint32_t gate_bytes;
    uint32_t up_bytes;
    uint32_t down_bytes;
    uint32_t s_pl;
    uint32_t pad0;
    uint32_t pad1;
    int32_t  sel[MOE_DOORBELL_PLAN_MAX];
    int32_t  assigned[MOE_DOORBELL_PLAN_MAX];
    int32_t  evicted[MOE_DOORBELL_PLAN_MAX];
    int32_t  copy_slot[MOE_DOORBELL_PLAN_MAX];
    uint32_t copy_pre[MOE_DOORBELL_PLAN_MAX];
    volatile uint32_t copy_ready[MOE_DOORBELL_PLAN_MAX];
    uint64_t dst_gate;
    uint64_t dst_up;
    uint64_t dst_down;
    uint64_t stage;
};

static LayerDoorbell * g_doorbells_host = nullptr;
static LayerDoorbell * g_doorbells_dev  = nullptr;
static DoorbellPlan  * g_plans_host     = nullptr;
static DoorbellPlan  * g_plans_dev      = nullptr;
static DoorbellPrekick * g_prekick_host = nullptr;
static DoorbellPrekick * g_prekick_dev = nullptr;
static char * g_stage_host = nullptr;
static char * g_stage_dev  = nullptr;
static size_t g_stage_stride = 0;
static int g_stage_cap = 0;
static int g_n_layer = 0;
static bool g_active = false;

static bool destructor_env_trace() {
    static int v = -1;
    if (v < 0) { const char * e = getenv("MOE_DESTRUCTOR_TRACE"); v = (e && atoi(e) != 0) ? 1 : 0; }
    return v == 1;
}
static bool g_count_enabled = false;
static uint64_t g_logged_selected = 0;
static cudaStream_t g_stream_h2d = nullptr;
static uint32_t * g_dma_done = nullptr;
static uint32_t * g_dma_one = nullptr;
static int g_device = 0;
static int g_n_expert = 0;
static uint64_t * g_lru_host = nullptr;
static uint64_t * g_lru_dev = nullptr;
static uint64_t * g_lru_epoch = nullptr;

__device__ __forceinline__ uint32_t pci_ld_u32(const volatile uint32_t * addr) {
    uint32_t val;
    asm volatile("ld.sys.relaxed.u32 %0, [%1];" : "=r"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ uint64_t pci_ld_u64(const volatile uint64_t * addr) {
    uint64_t val;
    asm volatile("ld.sys.relaxed.u64 %0, [%1];" : "=l"(val) : "l"(addr));
    return val;
}

__device__ __forceinline__ void pci_st_u32(volatile uint32_t * addr, uint32_t val) {
    asm volatile("st.sys.relaxed.u32 [%0], %1;" :: "l"(addr), "r"(val));
}

__device__ __forceinline__ void doorbell_spin() {
#if defined(__CUDA_ARCH__) && __CUDA_ARCH__ >= 700
    asm volatile("nanosleep.u32 %0;" :: "r"(250));
#endif
}

// Copy one staged expert slice from pinned host memory to the pool. The worker
// already read the bytes; this only moves them, so it needs no CUDA API on the
// host and cannot deadlock against the launch queue.
__device__ __forceinline__ void doorbell_copy(char * dst, const char * src, size_t n, int tid, int nthr) {
    size_t i;
    if ((((uintptr_t) dst | (uintptr_t) src) & 15u) == 0) {
        const size_t step = (size_t) nthr * 16;
        i = (size_t) tid * 16;
        #pragma unroll 4
        for (; i + 16 <= n; i += step) {
            *(uint4 *) (dst + i) = *(const uint4 *) (src + i);
        }
    } else if ((((uintptr_t) dst | (uintptr_t) src) & 3u) == 0) {
        const size_t step = (size_t) nthr * 4;
        i = (size_t) tid * 4;
        for (; i + 4 <= n; i += step) {
            *(uint32_t *) (dst + i) = *(const uint32_t *) (src + i);
        }
    } else {
        i = (size_t) tid;
    }
    for (size_t j = i; j < n; j += (size_t) nthr) {
        dst[j] = src[j];
    }
}

// Mission 67 (MOE_ORACLE_TRACE): mapped trace capture buffer, written by the
// KICK kernel in-stream and read by the host dump after the stream syncs.
static MoeTraceStep * g_trace_step_host = nullptr;
static MoeTraceStep * g_trace_step_dev  = nullptr;

extern "C" void moe_doorbell_trace_init(bool enable) {
    if (g_trace_step_host || !enable) return;
    void * p = nullptr;
    cudaError_t err = cudaHostAlloc(&p, sizeof(MoeTraceStep), cudaHostAllocMapped);
    if (err != cudaSuccess) {
        fprintf(stderr, "[moe_doorbell] cudaHostAlloc for MoeTraceStep failed: %s\n", cudaGetErrorString(err));
        return;
    }
    memset(p, 0, sizeof(MoeTraceStep));
    g_trace_step_host = (MoeTraceStep *) p;
    void * dp = nullptr;
    if (cudaHostGetDevicePointer(&dp, p, 0) != cudaSuccess) {
        cudaFreeHost(p);
        g_trace_step_host = nullptr;
        fprintf(stderr, "[moe_doorbell] cudaHostGetDevicePointer for MoeTraceStep failed\n");
        return;
    }
    g_trace_step_dev = (MoeTraceStep *) dp;
    fprintf(stderr, "[moe_doorbell] oracle trace step enabled (%zu B mapped)\n", sizeof(MoeTraceStep));
}

extern "C" void * moe_doorbell_trace_step_host() { return (void *) g_trace_step_host; }
extern "C" void * moe_doorbell_trace_step_dev()  { return (void *) g_trace_step_dev; }

static __device__ __forceinline__ uint16_t moe_f2h_clamped(float v) {
    v = fminf(fmaxf(v, -65504.0f), 65504.0f);
    __half h = __float2half_rn(v);
    return *reinterpret_cast<uint16_t *>(&h);
}

static constexpr int CONVEYOR_NE = 2560;
static constexpr int CONVEYOR_R = 128;
static constexpr int CONVEYOR_V = 4 * CONVEYOR_NE;
static constexpr int CONVEYOR_EX = 512;
static constexpr size_t CONVEYOR_PARAMS = 2 * CONVEYOR_NE + CONVEYOR_R * CONVEYOR_V + CONVEYOR_NE * CONVEYOR_R + 5 * CONVEYOR_EX;
static __half * g_conveyor_weights = nullptr;
static __half * g_conveyor_history = nullptr;
static float * g_conveyor_scratch = nullptr;
static const float * g_conveyor_router[48] = {};
static const int32_t * g_conveyor_slots[48] = {};
static int g_conveyor_sentinel[48] = {};
static int g_conveyor_blocks = 0;

static __device__ __forceinline__ float conveyor_warp_sum(float value) {
    for (int offset = 16; offset > 0; offset >>= 1) value += __shfl_down_sync(0xffffffff, value, offset);
    return value;
}

__global__ void moe_conveyor_kernel(const float * cur, size_t stride, int layer,
                                    const __half * params, const float * router,
                                    const int32_t * slots, int sentinel,
                                    __half * history, float * scratch, LayerDoorbell * packets) {
    const auto grid = cooperative_groups::this_grid();
    const int tid = blockIdx.x * blockDim.x + threadIdx.x;
    const int threads = gridDim.x * blockDim.x;
    const int lane = threadIdx.x % 32;
    const int warp = tid / 32;
    const int warps = threads / 32;
    float * v = scratch;
    float * h = v + CONVEYOR_V;
    float * x = h + CONVEYOR_R;
    float * scores = x + CONVEYOR_NE;
    float * norm = scores + CONVEYOR_EX;
    for (int i = tid; i < CONVEYOR_NE; i += threads) {
        history[layer * CONVEYOR_NE + i] = __ushort_as_half(moe_f2h_clamped(*(const float *) ((const char *) cur + i * stride)));
    }
    if (layer == 47) return;
    if (tid == 0) *norm = 0.0f;
    grid.sync();
    for (int i = tid; i < CONVEYOR_V; i += threads) {
        const int source = layer - i / CONVEYOR_NE;
        v[i] = source >= 0 ? __half2float(history[source * CONVEYOR_NE + i % CONVEYOR_NE]) : 0.0f;
    }
    grid.sync();
    const __half * alpha = params;
    const __half * bias = alpha + CONVEYOR_NE;
    const __half * a = bias + CONVEYOR_NE;
    const __half * b = a + CONVEYOR_R * CONVEYOR_V;
    const __half * mix = b + CONVEYOR_NE * CONVEYOR_R;
    for (int row = warp; row < CONVEYOR_R; row += warps) {
        float sum = 0.0f;
        for (int i = lane; i < CONVEYOR_V; i += 32) sum = fmaf(__half2float(a[row * CONVEYOR_V + i]), v[i], sum);
        sum = conveyor_warp_sum(sum);
        if (lane == 0) h[row] = sum;
    }
    grid.sync();
    float squares = 0.0f;
    for (int row = warp; row < CONVEYOR_NE; row += warps) {
        float sum = 0.0f;
        for (int i = lane; i < CONVEYOR_R; i += 32) sum = fmaf(__half2float(b[row * CONVEYOR_R + i]), h[i], sum);
        sum = conveyor_warp_sum(sum);
        if (lane == 0) {
            sum += __half2float(alpha[row]) * v[row] + __half2float(bias[row]);
            x[row] = sum;
            squares = fmaf(sum, sum, squares);
        }
    }
    __shared__ float block_squares[8];
    if (lane == 0) block_squares[threadIdx.x / 32] = squares;
    __syncthreads();
    if (threadIdx.x == 0) {
        float sum = 0.0f;
        for (int i = 0; i < 8; i++) sum += block_squares[i];
        atomicAdd(norm, sum);
    }
    grid.sync();
    const float inv_norm = rsqrtf(*norm / CONVEYOR_NE + 1e-5f);
    for (int expert = warp; expert < CONVEYOR_EX; expert += warps) {
        float sums[6] = {};
        for (int i = lane; i < CONVEYOR_NE; i += 32) {
            const float w = router[expert * CONVEYOR_NE + i];
            sums[0] = fmaf(w, x[i] * inv_norm, sums[0]);
            for (int k = 0; k < 4; k++) sums[k + 1] = fmaf(w, v[k * CONVEYOR_NE + i], sums[k + 1]);
            sums[5] = fmaf(w, __half2float(history[(layer + 1) * CONVEYOR_NE + i]), sums[5]);
        }
        for (int k = 0; k < 6; k++) sums[k] = conveyor_warp_sum(sums[k]);
        if (lane == 0) {
            float score = sums[0];
            for (int k = 0; k < 5; k++) score += __half2float(mix[expert * 5 + k]) * sums[k + 1];
            scores[expert] = score;
        }
    }
    grid.sync();
    if (tid == 0) {
        int best = -1;
        float score = -INFINITY;
        for (int expert = 0; expert < CONVEYOR_EX; expert++) {
            if (slots[expert] >= 0 && slots[expert] < sentinel) continue;
            if (isfinite(scores[expert]) && scores[expert] > score) {
                score = scores[expert];
                best = expert;
            }
        }
        int rank = 0;
        for (int expert = 0; expert < CONVEYOR_EX; expert++) rank += scores[expert] > score;
        if (rank >= 10) best = -1;
        LayerDoorbell & packet = packets[layer];
        packet.pred_layer = layer + 1;
        packet.pred_count = best >= 0 ? 1 : 0;
        packet.pred_next[0] = best;
        packet.conveyor_score[0] = score;
        packet.pred_generation++;
        __threadfence_system();
        pci_st_u32(&packet.pred_state, 1);
    }
}

bool moe_conveyor_device_init() {
    if (g_conveyor_weights) return true;
    int device = 0;
    cudaDeviceProp props;
    if (cudaGetDevice(&device) != cudaSuccess || cudaGetDeviceProperties(&props, device) != cudaSuccess || !props.cooperativeLaunch) return false;
    int active = 0;
    if (cudaOccupancyMaxActiveBlocksPerMultiprocessor(&active, moe_conveyor_kernel, 256, 0) != cudaSuccess || active < 1) return false;
    g_conveyor_blocks = props.multiProcessorCount * active;
    if (g_conveyor_blocks > 64) g_conveyor_blocks = 64;
    cudaError_t error = cudaMalloc((void **) &g_conveyor_weights, 47 * CONVEYOR_PARAMS * sizeof(__half));
    if (error == cudaSuccess) error = cudaMalloc((void **) &g_conveyor_history, 48 * CONVEYOR_NE * sizeof(__half));
    if (error == cudaSuccess) error = cudaMalloc((void **) &g_conveyor_scratch, (CONVEYOR_V + CONVEYOR_R + CONVEYOR_NE + CONVEYOR_EX + 1) * sizeof(float));
    if (error == cudaSuccess) error = cudaMemset(g_conveyor_history, 0, 48 * CONVEYOR_NE * sizeof(__half));
    if (error != cudaSuccess) {
        cudaFree(g_conveyor_weights);
        cudaFree(g_conveyor_history);
        cudaFree(g_conveyor_scratch);
        g_conveyor_weights = g_conveyor_history = nullptr;
        g_conveyor_scratch = nullptr;
        return false;
    }
    fprintf(stderr, "[conveyor] device weights=%.6f MiB blocks=%d, one cooperative kernel per decode layer\n", 47.0 * CONVEYOR_PARAMS * sizeof(__half) / 1048576.0, g_conveyor_blocks);
    return true;
}

bool moe_conveyor_pair_upload(int target, const uint16_t * weights, size_t count,
                              const float * router, const int32_t * slots, int sentinel) {
    if (!g_conveyor_weights || target < 1 || target >= 48 || count != CONVEYOR_PARAMS || !weights || !router || !slots || sentinel <= 0) return false;
    if (cudaMemcpy(g_conveyor_weights + (target - 1) * CONVEYOR_PARAMS, weights, count * sizeof(__half), cudaMemcpyHostToDevice) != cudaSuccess) return false;
    g_conveyor_router[target] = router;
    g_conveyor_slots[target] = slots;
    g_conveyor_sentinel[target] = sentinel;
    return true;
}

void moe_conveyor_launch(void * stream, const float * cur, size_t stride, int layer) {
    if (!g_conveyor_weights || !cur || layer < 0 || layer >= 48) return;
    const int target = layer < 47 ? layer + 1 : 47;
    const __half * params = g_conveyor_weights + (target - 1) * CONVEYOR_PARAMS;
    const float * router = g_conveyor_router[target];
    const int32_t * slots = g_conveyor_slots[target];
    int sentinel = g_conveyor_sentinel[target];
    GGML_ASSERT(router && slots && g_doorbells_dev);
    void * args[] = {&cur, &stride, &layer, &params, &router, &slots, &sentinel,
                    &g_conveyor_history, &g_conveyor_scratch, &g_doorbells_dev};
    const cudaError_t error = cudaLaunchCooperativeKernel((void *) moe_conveyor_kernel, g_conveyor_blocks, 256, args, 0, (cudaStream_t) stream);
    if (error != cudaSuccess) GGML_ABORT("conveyor launch failed: %s", cudaGetErrorString(error));
}

void * moe_conveyor_history_dev() { return g_conveyor_history; }
void * moe_conveyor_scores_dev() { return g_conveyor_scratch ? g_conveyor_scratch + CONVEYOR_V + CONVEYOR_R + CONVEYOR_NE : nullptr; }

// Resolve top-k experts to pool slots on the compute stream. On a hit this is
// pure device work. On a cold miss the kernel publishes the whole batch plan,
// rings the host doorbell and spins until the pager filled the missing slots.
__global__ void moe_resolve_slots_kernel(
    int layer,
    int n_layer,
    const char * __restrict__ topk,
    char       * __restrict__ out,
    int32_t    * __restrict__ slot_map,
    LayerDoorbell * __restrict__ doorbells,
    DoorbellPlan  * __restrict__ plans,
    DoorbellPrekick * __restrict__ prekick_plans,
    int nk,
    int nt,
    size_t topk_nb0,
    size_t topk_nb1,
    size_t out_nb0,
    size_t out_nb1,
    int n_exp,
    int sentinel,
    int total,
    int op,
    bool count_enabled,
    uint32_t * dma_done,
    bool use_dma,
    uint64_t * lru_touch,
    uint64_t * lru_epoch,
    const float * __restrict__ weights,   // [n_used, nt] F32 normalized router weights
    size_t   weights_nb0, size_t weights_nb1,
    const float * __restrict__ cur,       // [n_embd, nt] F32 pre-router vector
    size_t   cur_nb0, size_t cur_nb1,
    MoeTraceStep * __restrict__ trace_step,
    bool conveyor_on
) {
    const int tid = (int) (blockIdx.x * blockDim.x + threadIdx.x);
    LayerDoorbell & db = doorbells[layer];
    DoorbellPlan  & pl = plans[layer];

    __shared__ int s_miss;
    __shared__ int s_ready;
    __shared__ int32_t s_cslot;
    __shared__ uint32_t s_cpre;
    __shared__ uint32_t s_ncopy, s_stride, s_gb, s_ub, s_db, s_spl;
    __shared__ uint64_t s_stage, s_dgate, s_dup, s_ddown;
    if (tid == 0) {
        s_miss = 0;
    }
    __syncthreads();

    int32_t exp  = -1;
    int32_t slot = sentinel;
    if (tid < total) {
        const int k = tid % nk;
        const int t = tid / nk;
        exp = *(const int32_t *) (topk + (size_t) t * topk_nb1 + (size_t) k * topk_nb0);
        if (exp >= 0 && exp < n_exp) {
            slot = slot_map[exp];
        }
        if (slot < 0 || slot >= sentinel) {
            slot = sentinel;
            atomicAdd(&s_miss, 1);
        }
    }
    __syncthreads();

    if (tid == 0 && lru_touch && op != GGML_OP_MOE_SLOT_RESOLVE_WAIT) {
        const uint64_t epoch = ++lru_epoch[layer];
        for (int selected = 0; selected < total; ++selected) {
            const int selected_rank = selected % nk;
            const int selected_token = selected / nk;
            const int32_t expert = *(const int32_t *) (topk + (size_t) selected_token * topk_nb1 + (size_t) selected_rank * topk_nb0);
            if (expert >= 0 && expert < n_exp) {
                uint64_t * address = lru_touch + (size_t) layer * n_exp + expert;
                asm volatile("st.sys.relaxed.u64 [%0], %1;" :: "l"(address), "l"(epoch));
            }
        }
        __threadfence_system();
    }

    if (tid == 0 && op != GGML_OP_MOE_SLOT_RESOLVE_WAIT) pl.pad0 = use_dma ? 1 : 0;
    if (tid == 0 && count_enabled && op != GGML_OP_MOE_SLOT_RESOLVE_WAIT) {
        db.selected += (uint64_t) total;
        db.misses += (uint64_t) s_miss;
        if (nt == 1) {
            db.decode_layers++;
            db.decode_selected += (uint64_t) total;
            db.decode_misses += (uint64_t) s_miss;
        }
    }

    if (tid == 0 && op == GGML_OP_MOE_SLOT_RESOLVE_KICK) {
        DoorbellPrekick & pre = prekick_plans[layer];
        if (pre.n > 0) {
            const uint64_t t_now = clock64();
            const uint64_t t_pk  = pre.t_pk_cycles;
            if (t_pk != 0) {
                const uint64_t dt = t_now - t_pk;
                pre.kick_dt_cycles = dt;
                pre.kick_dt_sum += dt;
                pre.kick_count += 1;
            }
            for (uint32_t pred = 0; pred < pre.n; ++pred) {
                for (int selected = 0; selected < total; ++selected) {
                    const int32_t actual = *(const int32_t *) (topk + (size_t) selected * topk_nb0);
                    if (pre.experts[pred] == actual) {
                        pre.overlap++;
                        break;
                    }
                }
            }
            pre.compared += pre.n;
            // keep host-claimed predictions (state == 2); only unclaimed
            // ones are cleared. System-scope CAS mirrors the host's 1 -> 2 claim.
            cuda::atomic_ref<uint32_t, cuda::thread_scope_system> pred_ref(
                *const_cast<uint32_t *>(&pre.state));
            uint32_t expected = 1u;
            const bool cleared = pred_ref.compare_exchange_strong(expected, 0u);
            if (cleared) pre.kick_cas_cleared += 1;
        }
    }

    if (tid == 0 && op == GGML_OP_MOE_SLOT_RESOLVE_KICK && layer + 1 < n_layer && !conveyor_on) {
        // piggyback il -> il+1 lookahead onto this demand doorbell
        const DoorbellPrekick & pre_next = prekick_plans[layer + 1];
        const uint32_t npred = pre_next.n > 0 ? (pre_next.n > 2u ? 2u : pre_next.n) : 0u;
        pci_st_u32(&db.pred_layer, (uint32_t) layer + 1);
        pci_st_u32(&db.pred_count, npred);
        pci_st_u32(&db.pred_generation, pre_next.generation);
        if (npred > 0) pci_st_u32(&db.pred_next[0], (uint32_t) pre_next.experts[0]);
        if (npred > 1) pci_st_u32(&db.pred_next[1], (uint32_t) pre_next.experts[1]);
        __threadfence_system();
    }

    // Mission 67 (MOE_ORACLE_TRACE): capture this layer's routing data
    // in-stream, before the graph continues. Runs on both the fast path and
    // the full resolve path; decode ubatches only. No host reads needed.
    if (op == GGML_OP_MOE_SLOT_RESOLVE_KICK && nt == 1 && trace_step != nullptr && cur != nullptr) {
        const int li = layer;
        if (tid < total) {
            const int k = tid % nk;
            const int t = tid / nk;
            const int32_t e = *(const int32_t *) (topk + (size_t) t * topk_nb1 + (size_t) k * topk_nb0);
            const uint16_t v = (e >= 0 && e < n_exp) ? (uint16_t) e : (uint16_t) 0xffff;
            if (li >= 0 && li < 48 && k < 10) trace_step->topk_ids[li][k] = v;
            uint16_t hbits = 0;
            if (weights != nullptr && weights_nb0 != 0 && k < 10) {
                const float w = *(const float *) ((const char *) weights + (size_t) t * weights_nb1 + (size_t) k * weights_nb0);
                if (w == w) hbits = moe_f2h_clamped(w); // NaN guard; 0 otherwise
            }
            if (li >= 0 && li < 48 && k < 10) trace_step->topk_scores[li][k] = hbits;
        }
        for (int i = tid; i < 2560; i += 1024) {
            const float v = *(const float *) ((const char *) cur + (size_t) i * cur_nb0);
            if (li >= 0 && li < 48 && i < 2560) trace_step->u[li][i] = moe_f2h_clamped(v);
        }
    }

    if (s_miss == 0) {
        if (tid < total) {
            const int k = tid % nk;
            const int t = tid / nk;
            *(int32_t *) (out + (size_t) t * out_nb1 + (size_t) k * out_nb0) = slot;
        }
        return;
    }

    if (tid == 0 && op != GGML_OP_MOE_SLOT_RESOLVE_WAIT) {
        pci_st_u32(&db.gpu_ready, 0);
        db.miss_count = (uint32_t) s_miss;
        pl.n      = (uint32_t) total;
        pl.n_miss = (uint32_t) s_miss;
        pl.n_copy = 0;
        for (int i = 0; i < total; ++i) {
            const int k = i % nk;
            const int t = i / nk;
            pl.sel[i] = *(const int32_t *) (topk + (size_t) t * topk_nb1 + (size_t) k * topk_nb0);
            pci_st_u32(&pl.copy_ready[i], 0);
            if (dma_done) dma_done[layer * MOE_DOORBELL_PLAN_MAX + i] = 0;
        }
        __threadfence_system();
        pci_st_u32(&db.state, 1);
        __threadfence_system();
    }

    if (op == GGML_OP_MOE_SLOT_RESOLVE_KICK) {
        if (tid < total) {
            const int selected = tid % nk;
            const int token = tid / nk;
            *(int32_t *) (out + (size_t) token * out_nb1 + (size_t) selected * out_nb0) = slot;
        }
        return;
    }

    // Every thread spins so the block stays together. The host stages the
    // missing expert bytes in pinned memory and sets gpu_ready. Each expert is
    // copied as soon as its read lands, so the copy overlaps the remaining I/O.
    while (pci_ld_u32(&db.gpu_ready) == 0) {
        doorbell_spin();
    }
    __threadfence_system();
    __syncthreads();

    if (tid == 0) {
        s_ncopy  = pci_ld_u32(&pl.n_copy);
        s_stride = pci_ld_u32(&pl.stage_stride);
        s_gb     = pci_ld_u32(&pl.gate_bytes);
        s_ub     = pci_ld_u32(&pl.up_bytes);
        s_db     = pci_ld_u32(&pl.down_bytes);
        s_spl    = pci_ld_u32(&pl.s_pl);
        s_stage  = pci_ld_u64(&pl.stage);
        s_dgate  = pci_ld_u64(&pl.dst_gate);
        s_dup    = pci_ld_u64(&pl.dst_up);
        s_ddown  = pci_ld_u64(&pl.dst_down);
    }
    __syncthreads();

    const int nthr = (int) blockDim.x;
    for (uint32_t ci = 0; ci < s_ncopy; ++ci) {
        if (tid == 0) {
            uint32_t r;
            do {
                r = pci_ld_u32(&pl.copy_ready[ci]);
            } while (r == 0);
            s_ready = (int) r;
            if (r == 1) {
                s_cslot = (int32_t) pci_ld_u32((const volatile uint32_t *) &pl.copy_slot[ci]);
                s_cpre  = pci_ld_u32(&pl.copy_pre[ci]);
            }
        }
        __syncthreads();
        const int32_t cslot = s_cslot;
        if (s_ready == 1 && cslot >= 0 && (uint32_t) cslot < s_spl) {
            if (use_dma) {
                while (pci_ld_u32(&dma_done[layer * MOE_DOORBELL_PLAN_MAX + ci]) == 0) doorbell_spin();
                __threadfence_system();
            } else {
                const char * src = (const char *) (uintptr_t) s_stage + (size_t) ci * s_stride + s_cpre;
                char * g = (char *) (uintptr_t) s_dgate + (size_t) cslot * s_gb;
                char * u = (char *) (uintptr_t) s_dup   + (size_t) cslot * s_ub;
                char * d = (char *) (uintptr_t) s_ddown + (size_t) cslot * s_db;
                doorbell_copy(g, src,             s_gb, tid, nthr);
                doorbell_copy(u, src + s_gb,      s_ub, tid, nthr);
                doorbell_copy(d, src + s_gb + s_ub, s_db, tid, nthr);
            }
        }
        __syncthreads();
    }

    if (tid < total) {
        const int32_t new_slot = (int32_t) pci_ld_u32((const volatile uint32_t *) &pl.assigned[tid]);
        const int32_t old_exp  = (int32_t) pci_ld_u32((const volatile uint32_t *) &pl.evicted[tid]);
        if (old_exp >= 0 && old_exp < n_exp && old_exp != exp) {
            slot_map[old_exp] = sentinel;
        }
        const int32_t res = (new_slot >= 0 && new_slot < sentinel) ? new_slot : sentinel;
        if (exp >= 0 && exp < n_exp) {
            slot_map[exp] = res;
        }
        const int k = tid % nk;
        const int t = tid / nk;
        *(int32_t *) (out + (size_t) t * out_nb1 + (size_t) k * out_nb0) = res;
    }
    __syncthreads();

    if (tid == 0) {
        pci_st_u32(&db.gpu_ready, 0);
        pci_st_u32(&db.state, 0);
        __threadfence_system();
    }
}

// PREKICK (Rule A + Rule B): one lane per expert. VRAM-resident experts (slot
// assigned in the slot map) are masked to -1e9f before the top-K selection, so
// the plan holds only cold misses, ranked by the pre-attention logits. One
// block, 512 lanes (16 warps); 512 candidates fit in shared memory, and a
// 64-block split would need a global merge for nothing at this size.
// (Rule B removed the single-warp <<<1, 32>>> kernel.)
static __global__ void moe_prekick_kernel(
        const float * __restrict__ logits,
        const int32_t * __restrict__ table,
        int32_t * __restrict__ out,
        DoorbellPrekick * __restrict__ plans,
        LayerDoorbell * __restrict__ doorbells,
        int layer, int count, int n_exp, int sentinel,
        size_t logits_nb0, size_t table_nb0, size_t out_nb0) {
    const int tid = threadIdx.x;
    const int e = tid;
    const int lane = tid & 31, warp = tid >> 5;
    const unsigned full = 0xffffffffu;
    __shared__ float s_val[512];
    __shared__ float r_val[16];
    __shared__ int32_t r_idx[16];

    if (e < n_exp) {
        const int32_t slot = table[(size_t) e * table_nb0];
        const bool resident = slot >= 0 && slot < sentinel; // assigned pool slot: never prefetch
        s_val[e] = resident ? -1e9f : logits[(size_t) e * logits_nb0];
    } else {
        s_val[e] = -1e9f;
    }
    if (tid == 0) {
        DoorbellPrekick & plan = plans[layer];
        plan.generation++;
        plan.n = (uint32_t) count;
    }
    const int n_warp = (n_exp + 31) >> 5;
    __syncthreads();

    for (int selected = 0; selected < count; selected++) {
        float v = e < n_exp ? s_val[e] : -1e9f;
        int32_t idx = e;
        // ballot-free max reduction: highest value wins, smallest index wins ties
        for (int off = 16; off > 0; off >>= 1) {
            const float ov = __shfl_down_sync(full, v, off);
            const int32_t oi = __shfl_down_sync(full, idx, off);
            if (ov > v || (ov == v && oi < idx)) { v = ov; idx = oi; }
        }
        if (lane == 0) { r_val[warp] = v; r_idx[warp] = idx; }
        __syncthreads();
        if (warp == 0) {
            float vv = tid < n_warp ? r_val[tid] : -1e9f;
            int32_t ii = tid < n_warp ? r_idx[tid] : 0x7fffffff;
            for (int off = 8; off > 0; off >>= 1) {
                const float ov = __shfl_down_sync(full, vv, off);
                const int32_t oi = __shfl_down_sync(full, ii, off);
                if (ov > vv || (ov == vv && oi < ii)) { vv = ov; ii = oi; }
            }
            if (tid == 0) {
                int32_t picked = -1;
                if (vv > -1e9f + 1e-3f) picked = ii;
                out[(size_t) selected * out_nb0] = picked;
                plans[layer].experts[selected] = picked;
                if (picked >= 0) s_val[picked] = -1e9f; // consume winner
            }
        }
        __syncthreads();
    }

    if (tid == 0) {
        __threadfence_system();
        plans[layer].t_pk_cycles = clock64();
        __threadfence_system();
        pci_st_u32(&plans[layer].state, 1);
        // Mission 60: also publish through the doorbell the demand path uses;
        // the host scans dbs[layer] instead of reasoning about a separate
        // prediction structure that never produced a visible state==1
        if (layer >= 0 && doorbells != nullptr) {
            LayerDoorbell & db = doorbells[layer];
            pci_st_u32(&db.pred_layer, (uint32_t) layer);
            pci_st_u32(&db.pred_count, (uint32_t) plans[layer].n);
            pci_st_u32(&db.pred_generation, plans[layer].generation);
            pci_st_u32(&db.pred_next[0], (uint32_t) plans[layer].experts[0]);
            pci_st_u32(&db.pred_next[1], (uint32_t) plans[layer].experts[1]);
            __threadfence_system();
            pci_st_u32(&db.pred_state, 1);
        }
        __threadfence_system();
    }
}

DoorbellPrekick * moe_doorbell_prekick_host(int il) {
    return g_prekick_host && il >= 0 && il < g_n_layer ? &g_prekick_host[il] : nullptr;
}

// Fallback for batches wider than the doorbell plan. It only reads the table;
// the caller must have published every mapping before the node runs.
static __global__ void moe_prefill_resolve_kernel(
    const int32_t * __restrict__ topk,
    int32_t       * __restrict__ out,
    const int32_t * __restrict__ slot_map,
    int total,
    int n_exp,
    int sentinel
) {
    const int tid = (int) (threadIdx.x + blockDim.x * blockIdx.x);
    if (tid >= total) return;
    const int32_t exp_id = topk[tid];
    int32_t slot = sentinel;
    if (exp_id >= 0 && exp_id < n_exp) {
        slot = slot_map[exp_id];
    }
    out[tid] = (slot >= 0 && slot < sentinel) ? slot : sentinel;
}

extern "C" void * moe_doorbell_plan_host(int il) {
    if (!g_plans_host || il < 0 || il >= g_n_layer) return nullptr;
    return &g_plans_host[il];
}

extern "C" void * moe_doorbell_plan_dev(int il) {
    if (!g_plans_dev || il < 0 || il >= g_n_layer) return nullptr;
    return &g_plans_dev[il];
}

extern "C" int moe_doorbell_plan_cap() {
    return MOE_DOORBELL_PLAN_MAX;
}

void moe_doorbell_resolve_launch(
    void * stream,
    const int32_t * topk,
    const int32_t * table,
    int32_t * out,
    int64_t nk,
    int64_t nt,
    size_t topk_nb0,
    size_t topk_nb1,
    size_t table_nb0,
    size_t out_nb0,
    size_t out_nb1,
    const int32_t * full,
    int64_t fnk,
    int64_t fnt,
    size_t full_nb1,
    const int32_t * look,
    int64_t lnk,
    const float * weights,
    size_t weights_nb0,
    size_t weights_nb1,
    const float * cur,
    size_t cur_nb0,
    size_t cur_nb1,
    int32_t il,
    int32_t n_exp,
    int32_t sentinel,
    int32_t op,
    int32_t count
) {
    (void) full; (void) fnk; (void) fnt; (void) full_nb1; (void) look; (void) lnk;

    if (!g_active || !g_doorbells_dev || !g_plans_dev) return;
    if (g_lru_dev) GGML_ASSERT(n_exp == g_n_expert);
    const int64_t total64 = nk * nt;
    if (total64 <= 0) return;

    cudaStream_t s = (cudaStream_t) stream;
    cudaStreamCaptureStatus capture_status = cudaStreamCaptureStatusNone;
    if (g_dma_done) GGML_ASSERT(cudaStreamIsCapturing(s, &capture_status) == cudaSuccess);
    const bool use_dma = g_dma_done && capture_status == cudaStreamCaptureStatusActive;
    if (op == GGML_OP_MOE_SLOT_PREKICK) {
        // src[0] is F32 logits (passed as topk for the shared signature), src[1]
        // is the slot map; both tensors are dense I32/F32 rows, strides 1 element
        moe_prekick_kernel<<<1, 512, 0, s>>>(
            (const float *) topk, (const int32_t *) table, out, g_prekick_dev,
            g_doorbells_dev, il, count, n_exp, sentinel,
            topk_nb0 / sizeof(float), table_nb0 / sizeof(int32_t), out_nb0 / sizeof(int32_t));
        return;
    }
    if (!g_stage_dev) {
        // no pinned stage: resolve from the table only, never spin
        const int total = (int) total64;
        const int block = 256;
        const int grid = (total + block - 1) / block;
        moe_prefill_resolve_kernel<<<grid, block, 0, s>>>(
            topk, out, table, total, n_exp, sentinel
        );
        return;
    }
    if (total64 <= MOE_DOORBELL_PLAN_MAX) {
        const int total = (int) total64;
        if (op == GGML_OP_MOE_SLOT_RESOLVE_KICK && nt == 1) moe_conveyor_launch(stream, cur, cur_nb0, il);
        moe_resolve_slots_kernel<<<1, 1024, 0, s>>>(
            il, g_n_layer, (const char *) topk, (char *) out, const_cast<int32_t *>(table),
            g_doorbells_dev, g_plans_dev, g_prekick_dev,
            (int) nk, (int) nt, topk_nb0, topk_nb1, out_nb0, out_nb1,
            n_exp, sentinel, total, op, g_count_enabled, g_dma_done, use_dma, g_lru_dev, g_lru_epoch,
            weights, weights_nb0, weights_nb1, cur, cur_nb0, cur_nb1,
            (op == GGML_OP_MOE_SLOT_RESOLVE_KICK) ? (MoeTraceStep *) g_trace_step_dev : nullptr,
            g_conveyor_weights != nullptr
        );
    } else {
        const int total = (int) total64;
        const int block = 256;
        const int grid = (total + block - 1) / block;
        moe_prefill_resolve_kernel<<<grid, block, 0, s>>>(
            topk, out, table, total, n_exp, sentinel
        );
    }
}

void moe_doorbell_signal_unblock(int il, void * stream) {
    (void) stream;
    if (!g_active || il < 0 || il >= g_n_layer) return;
    if (!g_doorbells_host) return;

    if (g_plans_host) {
        DoorbellPlan * p = &g_plans_host[il];
#if defined(__x86_64__) || defined(_M_X64)
        const uintptr_t begin = ((uintptr_t) p + offsetof(DoorbellPlan, n)) & ~(uintptr_t) 63;
        const uintptr_t end   = (uintptr_t) p + sizeof(DoorbellPlan);
        for (uintptr_t a = begin; a < end; a += 64) {
            _mm_clflush((const void *) a);
        }
        _mm_sfence();
#endif
    }

    g_doorbells_host[il].gpu_ready = 1;
#if defined(__x86_64__) || defined(_M_X64)
    _mm_clflush((void *) &g_doorbells_host[il].gpu_ready);
    _mm_sfence();
#endif
}

static bool moe_doorbell_dma_init() {
    const char * dma_env = getenv("MOE_DMA");
    if ((dma_env && atoi(dma_env) == 0) || g_dma_done || !g_stage_host || g_n_layer <= 0) return true;
    cudaError_t error = cudaGetDevice(&g_device);
    if (error == cudaSuccess) error = cudaStreamCreateWithFlags(&g_stream_h2d, cudaStreamNonBlocking);
    if (error == cudaSuccess) error = cudaMalloc((void **) &g_dma_done, (size_t) g_n_layer * MOE_DOORBELL_PLAN_MAX * sizeof(uint32_t));
    if (error == cudaSuccess) error = cudaMemset(g_dma_done, 0, (size_t) g_n_layer * MOE_DOORBELL_PLAN_MAX * sizeof(uint32_t));
    if (error == cudaSuccess) error = cudaHostAlloc((void **) &g_dma_one, sizeof(uint32_t), cudaHostAllocPortable);
    if (error != cudaSuccess) GGML_ABORT("moe_doorbell_dma_init failed: %s", cudaGetErrorString(error));
    *g_dma_one = 1;
    fprintf(stderr, "[moe_dma] enabled, dedicated nonblocking H2D stream\n");
    return true;
}

extern "C" bool moe_doorbell_stage_init(size_t stride, int n_slots) {
    if (g_stage_host) return true;
    if (stride == 0 || n_slots <= 0 || (size_t) n_slots > SIZE_MAX / stride) return false;
    const size_t bytes = stride * (size_t) n_slots;
    const char * wc_env = getenv("MOE_STAGE_WC");
    // WC hurts CPU reads of the stage buffer (the stage-to-arena fill memcpys
    // from it). Default off; MOE_STAGE_WC=1 opts into WC explicitly.
    const bool write_combined = wc_env && atoi(wc_env) != 0;
    if (write_combined) {
        fprintf(stderr, "moe_doorbell_stage_init: WARNING MOE_STAGE_WC=1 with stage-to-arena fill; "
                        "CPU reads of the stage run at ~0.85 GB/s\n");
    }
    const unsigned int flags = cudaHostAllocMapped | cudaHostAllocPortable | (write_combined ? cudaHostAllocWriteCombined : 0);
    cudaError_t err = cudaHostAlloc((void **) &g_stage_host, bytes, flags);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_stage_init: cudaHostAlloc(%zu) failed: %s (%d)\n",
                bytes, cudaGetErrorString(err), (int) err);
        return false;
    }
    err = cudaHostGetDevicePointer((void **) &g_stage_dev, g_stage_host, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_stage_init: cudaHostGetDevicePointer failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        cudaFreeHost(g_stage_host);
        g_stage_host = nullptr;
        return false;
    }
    g_stage_stride = stride;
    g_stage_cap = n_slots;
    moe_doorbell_dma_init();
    fprintf(stderr, "moe_doorbell_stage_init: %zu bytes (%d x %zu), dev=%p, WC=%d\n",
            bytes, n_slots, stride, (void *) g_stage_dev, write_combined ? 1 : 0);
    return true;
}

extern "C" void * moe_doorbell_stage_host() { return g_stage_host; }
extern "C" void * moe_doorbell_stage_dev()  { return g_stage_dev; }
extern "C" size_t moe_doorbell_stage_stride() { return g_stage_stride; }
extern "C" int moe_doorbell_stage_cap() { return g_stage_cap; }

bool moe_doorbell_dma_enabled() { return g_dma_done != nullptr; }

extern "C" void * moe_doorbell_dma_h2d_stream() { return (void *) g_stream_h2d; }

const uint64_t * moe_doorbell_lru_host(int il) {
    return g_lru_host && il >= 0 && il < g_n_layer ? g_lru_host + (size_t) il * g_n_expert : nullptr;
}

bool moe_doorbell_dma_submit_from(int il, int copy_index, const char * source) {
    std::atomic_thread_fence(std::memory_order_seq_cst);
    if (!g_dma_done || il < 0 || il >= g_n_layer || copy_index < 0 ||
        copy_index >= g_stage_cap || copy_index >= MOE_DOORBELL_PLAN_MAX) return false;
    DoorbellPlan & plan = g_plans_host[il];
    if (!plan.pad0) return true;
    const int slot = plan.copy_slot[copy_index];
    if (slot < 0 || (uint32_t) slot >= plan.s_pl) return false;
    if (cudaSetDevice(g_device) != cudaSuccess) return false;
    if (!source) return false;
    const uint64_t destinations[3] = {plan.dst_gate, plan.dst_up, plan.dst_down};
    const size_t lengths[3] = {plan.gate_bytes, plan.up_bytes, plan.down_bytes};
    size_t offset = 0;
    cudaError_t error = cudaSuccess;
    for (int role = 0; role < 3 && error == cudaSuccess; ++role) {
        char * destination = (char *) (uintptr_t) destinations[role] + (size_t) slot * lengths[role];
        error = cudaMemcpyAsync(destination, source + offset, lengths[role], cudaMemcpyHostToDevice, g_stream_h2d);
        offset += lengths[role];
    }
    if (error == cudaSuccess) error = cudaMemcpyAsync(g_dma_done + il * MOE_DOORBELL_PLAN_MAX + copy_index,
        g_dma_one, sizeof(uint32_t), cudaMemcpyHostToDevice, g_stream_h2d);
    if (error != cudaSuccess) fprintf(stderr, "[moe_dma] submission failed: %s\n", cudaGetErrorString(error));
    return error == cudaSuccess;
}

bool moe_doorbell_dma_submit(int il, int copy_index) {
    if (il < 0 || il >= g_n_layer || copy_index < 0 || copy_index >= g_stage_cap || copy_index >= MOE_DOORBELL_PLAN_MAX) return false;
    const char * source = g_stage_host + (size_t) copy_index * g_stage_stride + g_plans_host[il].copy_pre[copy_index];
    return moe_doorbell_dma_submit_from(il, copy_index, source);
}



bool moe_doorbell_dma_store(int il, int slot, char * destination) {
    if (!g_dma_done || !g_stream_h2d || il < 0 || il >= g_n_layer || slot < 0 || !destination) return false;
    const DoorbellPlan & plan = g_plans_host[il];
    if (!plan.pad0 || (uint32_t) slot >= plan.s_pl) return false;
    if (cudaSetDevice(g_device) != cudaSuccess) return false;
    const uint64_t sources[3] = {plan.dst_gate, plan.dst_up, plan.dst_down};
    const size_t lengths[3] = {plan.gate_bytes, plan.up_bytes, plan.down_bytes};
    size_t offset = 0;
    cudaError_t error = cudaSuccess;
    for (int role = 0; role < 3 && error == cudaSuccess; ++role) {
        const char * source = (const char *) (uintptr_t) sources[role] + (size_t) slot * lengths[role];
        error = cudaMemcpyAsync(destination + offset, source, lengths[role], cudaMemcpyDeviceToHost, g_stream_h2d);
        offset += lengths[role];
    }
    // the arena slot is visible to CPU readers and to later DMA submissions as soon as
    // cache_reserve marks it used; without a stream sync a cache hit can read it mid-copy
    if (error == cudaSuccess) error = cudaStreamSynchronize(g_stream_h2d);
    if (error != cudaSuccess) fprintf(stderr, "[moe_dma] cache store failed: %s\n", cudaGetErrorString(error));
    return error == cudaSuccess;
}

bool moe_doorbell_init(int n_layer, int n_expert, int s_per_layer) {
    (void) s_per_layer;
    if (g_active) return true;
    if (n_layer <= 0 || n_expert <= 0 || (size_t) n_layer > SIZE_MAX / sizeof(uint64_t) / (size_t) n_expert) return false;
    g_n_layer = n_layer;
    g_n_expert = n_expert;
    const char * count_env = getenv("MOE_IO_DIAG");
    g_count_enabled = count_env && atoi(count_env) != 0;
    g_logged_selected = 0;

    const size_t db_bytes    = sizeof(LayerDoorbell) * (size_t) n_layer;
    const size_t plan_bytes  = sizeof(DoorbellPlan)  * (size_t) n_layer;

    cudaError_t err = cudaHostAlloc((void **) &g_doorbells_host, db_bytes,
            cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_init: cudaHostAlloc failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        return false;
    }
    err = cudaHostGetDevicePointer((void **) &g_doorbells_dev, g_doorbells_host, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_init: cudaHostGetDevicePointer failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        cudaFreeHost(g_doorbells_host);
        g_doorbells_host = nullptr;
        return false;
    }

    err = cudaHostAlloc((void **) &g_plans_host, plan_bytes,
            cudaHostAllocMapped | cudaHostAllocPortable);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_init: plan cudaHostAlloc failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        cudaFreeHost(g_doorbells_host);
        g_doorbells_host = nullptr;
        g_doorbells_dev = nullptr;
        return false;
    }
    err = cudaHostGetDevicePointer((void **) &g_plans_dev, g_plans_host, 0);
    if (err != cudaSuccess) {
        fprintf(stderr, "moe_doorbell_init: plan cudaHostGetDevicePointer failed: %s (%d)\n",
                cudaGetErrorString(err), (int) err);
        cudaFreeHost(g_plans_host);
        cudaFreeHost(g_doorbells_host);
        g_plans_host = nullptr;
        g_doorbells_host = nullptr;
        g_doorbells_dev = nullptr;
        return false;
    }

    memset(g_doorbells_host, 0, db_bytes);
    memset(g_plans_host, 0, plan_bytes);

    err = cudaHostAlloc((void **) &g_prekick_host, sizeof(DoorbellPrekick) * (size_t) n_layer,
            cudaHostAllocMapped | cudaHostAllocPortable);
    if (err == cudaSuccess) {
        err = cudaHostGetDevicePointer((void **) &g_prekick_dev, g_prekick_host, 0);
    }
    if (err != cudaSuccess) {
        if (g_prekick_host) cudaFreeHost(g_prekick_host);
        cudaFreeHost(g_plans_host);
        cudaFreeHost(g_doorbells_host);
        g_prekick_host = g_prekick_dev = nullptr;
        g_plans_host = g_plans_dev = nullptr;
        g_doorbells_host = g_doorbells_dev = nullptr;
        return false;
    }
    memset(g_prekick_host, 0, sizeof(DoorbellPrekick) * (size_t) n_layer);
    fprintf(stderr, "[doorbell_init] dbs host=%p device=%p | plans host=%p device=%p | prekick host=%p device=%p sizeof(pred)=%zu\n",
            (void *) g_doorbells_host, (void *) g_doorbells_dev,
            (void *) g_plans_host, (void *) g_plans_dev,
            (void *) g_prekick_host, (void *) g_prekick_dev, sizeof(DoorbellPrekick));

    const char * lru_env = getenv("MOE_GPU_LRU");
    if (!lru_env || atoi(lru_env) != 0) {
        const size_t touch_bytes = (size_t) n_layer * n_expert * sizeof(uint64_t);
        err = cudaHostAlloc((void **) &g_lru_host, touch_bytes, cudaHostAllocMapped | cudaHostAllocPortable);
        if (err == cudaSuccess) err = cudaHostGetDevicePointer((void **) &g_lru_dev, g_lru_host, 0);
        if (err == cudaSuccess) err = cudaMalloc((void **) &g_lru_epoch, (size_t) n_layer * sizeof(uint64_t));
        if (err == cudaSuccess) err = cudaMemset(g_lru_epoch, 0, (size_t) n_layer * sizeof(uint64_t));
        if (err != cudaSuccess) GGML_ABORT("doorbell LRU allocation failed: %s", cudaGetErrorString(err));
        memset(g_lru_host, 0, touch_bytes);
        fprintf(stderr, "[moe_gpu_lru] tracking all expert selections, %zu bytes\n", touch_bytes);
    }

    ggml_cuda_moe_slot_resolve_register(moe_doorbell_resolve_launch);
    g_active = true;
    moe_doorbell_dma_init();
    fprintf(stderr, "moe_doorbell_init: SUCCESS, %zu + %zu bytes for %d layers (plan cap %d)\n",
            db_bytes, plan_bytes, n_layer, MOE_DOORBELL_PLAN_MAX);
    return true;
}

void moe_doorbell_free() {
    cudaFree(g_conveyor_weights);
    cudaFree(g_conveyor_history);
    cudaFree(g_conveyor_scratch);
    g_conveyor_weights = g_conveyor_history = nullptr;
    g_conveyor_scratch = nullptr;
    memset(g_conveyor_router, 0, sizeof(g_conveyor_router));
    memset(g_conveyor_slots, 0, sizeof(g_conveyor_slots));
    if (destructor_env_trace()) fprintf(stderr, "[~llama_context] moe_doorbell_free: stream sync begin\n");
    if (g_stream_h2d) {
        cudaStreamSynchronize(g_stream_h2d);
        cudaStreamDestroy(g_stream_h2d);
        g_stream_h2d = nullptr;
    }
    if (destructor_env_trace()) fprintf(stderr, "[~llama_context] moe_doorbell_free: H2D stream dealt, freeing dma/lru buffers\n");
    if (g_dma_done) cudaFree(g_dma_done);
    if (g_dma_one) cudaFreeHost(g_dma_one);
    g_dma_done = g_dma_one = nullptr;
    if (g_lru_epoch) cudaFree(g_lru_epoch);
    if (g_lru_host) cudaFreeHost(g_lru_host);
    g_lru_host = g_lru_dev = g_lru_epoch = nullptr;
    g_n_expert = 0;
    if (g_stage_host) {
        cudaFreeHost(g_stage_host);
        g_stage_host = nullptr;
        g_stage_dev = nullptr;
        g_stage_stride = 0;
        g_stage_cap = 0;
    }
    if (!g_active) {
        g_n_layer = 0;
        return;
    }
    if (g_prekick_host) {
        cudaFreeHost(g_prekick_host);
        g_prekick_host = g_prekick_dev = nullptr;
    }
    if (g_plans_host) {
        cudaFreeHost(g_plans_host);
        g_plans_host = nullptr;
        g_plans_dev = nullptr;
    }
    if (g_doorbells_host) {
        cudaFreeHost(g_doorbells_host);
        g_doorbells_host = nullptr;
        g_doorbells_dev = nullptr;
    }
    g_active = false;
    g_n_layer = 0;
}

bool moe_doorbell_is_active() { return g_active; }
LayerDoorbell * moe_doorbell_get_host_ptr() { return g_doorbells_host; }
LayerDoorbell * moe_doorbell_get_dev_ptr() { return g_doorbells_dev; }

void moe_doorbell_log_stats() {
    if (!g_active || !g_count_enabled) return;
    uint64_t selected = 0, misses = 0, decode_layers = 0, decode_selected = 0, decode_misses = 0;
    for (int layer = 0; layer < g_n_layer; ++layer) {
        const LayerDoorbell & db = g_doorbells_host[layer];
        selected += db.selected;
        misses += db.misses;
        decode_layers += db.decode_layers;
        decode_selected += db.decode_selected;
        decode_misses += db.decode_misses;
    }
    if (selected == g_logged_selected) return;
    g_logged_selected = selected;
    fprintf(stderr, "[moe_slots] selected=%llu misses=%llu decode_layers=%llu decode_selected=%llu decode_misses=%llu hit=%.3f%%\n",
            (unsigned long long) selected, (unsigned long long) misses, (unsigned long long) decode_layers,
            (unsigned long long) decode_selected, (unsigned long long) decode_misses,
            selected ? 100.0 * (double) (selected - misses) / selected : 0.0);
}
