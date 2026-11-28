// Included by ink2_engine.cu after the packed decode primitives.
struct VerifyExpertJob {
    uint8_t expert;
    uint8_t first;
    uint8_t rows;
};

constexpr int VERIFY_VISIT_COUNTS = 5 + SMALL_T;
static_assert(SMALL_T * TOPK == 64);

struct VerifyExpertPlan {
    VerifyExpertJob* jobs;
    int* count;
    int max_rows;
    bool split;
    unsigned long long* stats;
};

__device__ void verify_emit_jobs(int expert, unsigned long long mask, int nr, const uint8_t* hit, int* rows, int* slot,
                                 VerifyExpertPlan plan, int* next_row, int* next_job, int* histogram) {
    const int multiplicity = __popcll(mask);
    if (!multiplicity) return;
    atomicAdd(histogram + min(multiplicity, SMALL_T) - 1, 1);
    const int first = atomicAdd(next_row, multiplicity);
    for (int i = 0; i < multiplicity; ++i) {
        const int route = __ffsll(mask) - 1;
        rows[first + i] = route / TOPK;
        slot[route] = first + i;
        mask &= mask - 1;
    }
    const int side = plan.split && !hit[expert] ? 1 : 0;
    // Balance larger groups to avoid singleton tails.
    const int chunks = (multiplicity + plan.max_rows - 1) / plan.max_rows;
    const int start = atomicAdd(&next_job[side], chunks);
    int offset = first;
    for (int i = 0; i < chunks; ++i) {
        const int size = (multiplicity + chunks - i - 1) / chunks;
        plan.jobs[side * nr + start + i] = {(uint8_t) expert, (uint8_t) offset, (uint8_t) size};
        offset += size;
    }
}

__device__ void verify_plan_stats(VerifyExpertPlan plan, int nr, bool core, const int* next_job, const int* histogram) {
    if (threadIdx.x == 0) {
        plan.count[0] = next_job[0];
        plan.count[1] = next_job[1];
        plan.stats[4] += next_job[0] + next_job[1];
        if (core) {
            int unique = 0;
            for (int m = 0; m < SMALL_T; ++m) unique += histogram[m];
            plan.stats[0] += nr;
            plan.stats[1] += unique;
            plan.stats[2] += nr;
        }
    }
    if (threadIdx.x < SMALL_T) plan.stats[5 + threadIdx.x] += histogram[threadIdx.x];
}

// Each bit represents a router assignment in token-major order.
__global__ void k_verify_expert_jobs(const int* ids, int nr, int* rows, int* slot, VerifyExpertPlan plan) {
    __shared__ unsigned long long masks[NE];
    __shared__ int next_row, next_job[2], histogram[SMALL_T];
    const int expert = threadIdx.x;
    masks[expert] = 0;
    if (expert == 0) {
        next_row = 0;
        next_job[0] = next_job[1] = 0;
    }
    if (expert < SMALL_T) histogram[expert] = 0;
    __syncthreads();
    if (expert < nr) atomicOr(&masks[ids[expert]], 1ull << expert);
    __syncthreads();
    verify_emit_jobs(expert, masks[expert], nr, nullptr, rows, slot, plan, &next_row, next_job, histogram);
    __syncthreads();
    verify_plan_stats(plan, nr, true, next_job, histogram);
}

// Keep each input's accumulation and shuffle sequence identical to decode.
template <bool NV, bool UP, int M, int R>
__device__ __forceinline__ void verify_expert_product(VerifyExpertJob job, const float* input, const int* rows,
                                                      const uint8_t* packed, float factor, int column, float* output) {
    constexpr int N = UP ? 2 * FF : H, K = UP ? H : FF;
    constexpr int WL = NV ? (UP ? 16 : 8) : 32;
    constexpr int COLS = NV ? 16 : 4, words = K / COLS;
    static_assert(N % ((128 / WL) * R) == 0);
    const int lane = threadIdx.x & (WL - 1);
    const int row0 = (column * (blockDim.x / WL) + threadIdx.x / WL) * R;
    const uint8_t* scales = packed + (size_t) N * words * (NV ? sizeof(uint2) : sizeof(uint32_t));
    const float4* inputs[M];
    float accum[R][M] = {};
#pragma unroll
    for (int t = 0; t < M; ++t) {
        const int row = UP ? rows[job.first + t] : job.first + t;
        inputs[t] = reinterpret_cast<const float4*>(input + (size_t) row * K);
    }
#pragma unroll 1
    for (int i = lane; i < words; i += WL) {
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = row0 + r;
            if constexpr (NV) {
                const uint2 code = __ldg(reinterpret_cast<const uint2*>(packed) + row * words + i);
                const float scale = e4m3_x16384_alu(__ldg(scales + row * words + i));
                const uint2 lo = e2m1_half_bytes(code.x), hi = e2m1_half_bytes(code.y);
                const float2 p0 = __half22float2(e2m1_half2<0>(lo)), p1 = __half22float2(e2m1_half2<1>(lo));
                const float2 p2 = __half22float2(e2m1_half2<2>(lo)), p3 = __half22float2(e2m1_half2<3>(lo));
                const float2 q0 = __half22float2(e2m1_half2<0>(hi)), q1 = __half22float2(e2m1_half2<1>(hi));
                const float2 q2 = __half22float2(e2m1_half2<2>(hi)), q3 = __half22float2(e2m1_half2<3>(hi));
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float4 x0 = __ldg(inputs[t] + 4 * i), x1 = __ldg(inputs[t] + 4 * i + 1);
                    const float4 x2 = __ldg(inputs[t] + 4 * i + 2), x3 = __ldg(inputs[t] + 4 * i + 3);
                    const float part = p0.x * x0.x + p0.y * x0.y + p1.x * x0.z + p1.y * x0.w +
                                       p2.x * x1.x + p2.y * x1.y + p3.x * x1.z + p3.y * x1.w +
                                       q0.x * x2.x + q0.y * x2.y + q1.x * x2.z + q1.y * x2.w +
                                       q2.x * x3.x + q2.y * x3.y + q3.x * x3.z + q3.y * x3.w;
                    accum[r][t] += part * scale;
                }
            } else {
                const uint32_t code = __ldg(reinterpret_cast<const uint32_t*>(packed) + row * words + i);
                const float scale = exp2f((float) __ldg(scales + row * (K / 32) + (i >> 3)) - 119.0f);
                const float2 p01 = e4m3x2((code & 0xffu) | ((code & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((code >> 16) & 0xffu) | ((code & 0xff000000u) >> 8));
#pragma unroll
                for (int t = 0; t < M; ++t) {
                    const float4 a = __ldg(inputs[t] + i);
                    const float part = p01.x * a.x + p01.y * a.y + p23.x * a.z + p23.y * a.w;
                    accum[r][t] += part * scale;
                }
            }
        }
    }
#pragma unroll
    for (int t = 0; t < M; ++t) {
        float value[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            float sum = accum[r][t];
            for (int offset = WL / 2; offset; offset >>= 1)
                sum += __shfl_xor_sync(0xffffffffu, sum, offset);
            value[r] = NV ? sum * factor : sum;
        }
        if (lane == 0) {
            if constexpr (UP) output[(size_t) (job.first + t) * FF + row0 / 2] = swiglu1(value[0], value[1]);
            else for (int r = 0; r < R; ++r) output[(size_t) (job.first + t) * H + row0 + r] = value[r];
        }
    }
}

template <bool NV, bool UP, int MAX_ROWS, int R>
__device__ __forceinline__ void verify_expert_dispatch(const uint8_t* const* tab, const float* factors,
                                                       const float* input, const int* rows,
                                                       VerifyExpertJob job, int column, float* output) {
    const uint8_t* packed = tab[job.expert];
    const float factor = NV ? factors[job.expert] : 1.0f;
    switch (job.rows) {
        case 4:
            if constexpr (MAX_ROWS >= 4) verify_expert_product<NV, UP, 4, R>(job, input, rows, packed, factor, column, output);
            break;
        case 3:
            if constexpr (MAX_ROWS >= 3) verify_expert_product<NV, UP, 3, R>(job, input, rows, packed, factor, column, output);
            break;
        case 2:
            if constexpr (MAX_ROWS >= 2) verify_expert_product<NV, UP, 2, R>(job, input, rows, packed, factor, column, output);
            break;
        case 1:
            verify_expert_product<NV, UP, 1, R>(job, input, rows, packed, factor, column, output);
            break;
    }
}

template <bool NV, bool UP, int MAX_ROWS>
__global__ void __launch_bounds__(128, 6) k_verify_expert_u2(const uint8_t* const* tab, const float* factors,
                                                             const float* input, const int* rows,
                                                             const VerifyExpertJob* jobs, const int* njobs, float* output) {
    constexpr int R = NV && !UP ? 3 : 2;
    if ((int) blockIdx.y < *njobs) {
        verify_expert_dispatch<NV, UP, MAX_ROWS, R>(tab, factors, input, rows, jobs[blockIdx.y], blockIdx.x, output);
    }
}
