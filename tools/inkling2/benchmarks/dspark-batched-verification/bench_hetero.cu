#include "ink2_cpu.hpp"
#include "ink2_native_lowbit.cuh"
#include <cuda_runtime.h>
#include <atomic>
#include <chrono>
#include <cstdio>
#include <cstdint>
#include <cstdlib>
#include <cstring>
#include <thread>
#include <vector>

constexpr int H = 2304, FF = 1152, TOPK = 8, NE = 128, NL = 24, MXFP8_FIRST = 20;
constexpr float GATE_CAP = 4.0f, UP_CAP = 25.0f;
constexpr int FETCH_BLOCKS = 96, SMALL_T = 8;
constexpr size_t NV_A = (size_t) 2 * FF * H / 2 + (size_t) 2 * FF * H / 16;
constexpr size_t NV_B = (size_t) H * FF / 2 + (size_t) H * FF / 16;
constexpr size_t MX_A = (size_t) 2 * FF * H + (size_t) 2 * FF * H / 32;
constexpr size_t MX_B = (size_t) H * FF + (size_t) H * FF / 32;
constexpr size_t NV_BYTES = NV_A + NV_B;
constexpr size_t MX_BYTES = MX_A + MX_B;

#define CK(x) do { cudaError_t e_ = (x); if (e_ != cudaSuccess) { \
    std::fprintf(stderr, "CUDA %s at %s:%d\n", cudaGetErrorString(e_), __FILE__, __LINE__); std::exit(1); } } while (0)

__global__ void k_fetch(const uint8_t* const* __restrict__ fsrc, uint8_t* const* __restrict__ fdst,
                        const int* __restrict__ nfetch, size_t bytes, size_t off = 0) {
    if ((int) blockIdx.y >= *nfetch) return;
    const uint4* src = reinterpret_cast<const uint4*>(fsrc[blockIdx.y] + off);
    uint4* dst = reinterpret_cast<uint4*>(fdst[blockIdx.y] + off);
    const size_t n = bytes / 16, st = (size_t) gridDim.x * blockDim.x;
    size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    for (; i + 3 * st < n; i += 4 * st) {
        const uint4 a = src[i], b = src[i + st], cc = src[i + 2 * st], d = src[i + 3 * st];
        __stwt(dst + i, a); __stwt(dst + i + st, b); __stwt(dst + i + 2 * st, cc); __stwt(dst + i + 3 * st, d);
    }
    for (; i < n; i += st) __stwt(dst + i, src[i]);
}

__device__ __forceinline__ float e4m3_decode(uint32_t v) {
    const int e = (v >> 3) & 15, m = v & 7;
    float r = e == 0 ? (float) m * 0.001953125f : ldexpf(1.0f + (float) m * 0.125f, e - 7);
    if (e == 15 && m == 7) r = __int_as_float(0x7fc00000);
    return (v & 0x80) ? -r : r;
}
__device__ __forceinline__ float2 e2m1x2(uint32_t byte) {
    const uint32_t a = (byte & 0xFu) | ((byte & 0xF0u) << 12);
    const uint32_t h = ((a & 0x00080008u) << 12) | ((a & 0x00070007u) << 9);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ float2 e4m3x2(uint32_t a) {
    const uint32_t h = ((a & 0x00800080u) << 8) | ((a & 0x007F007Fu) << 7);
    return __half22float2(*reinterpret_cast<const __half2*>(&h));
}
__device__ __forceinline__ float warp_sum(float a) {
    for (int o = 16; o; o >>= 1) a += __shfl_xor_sync(0xffffffffu, a, o);
    return a;
}
__device__ __forceinline__ float swiglu1(float g, float u) {
    return (tanhf(g / GATE_CAP) * GATE_CAP) * (1.0f / (1.0f + expf(-g))) * (tanhf(u / UP_CAP) * UP_CAP);
}

__global__ void kb_swiglu(const float* gu, float* act, int nr) {
    const size_t i = (size_t) blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= (size_t) nr * FF) return;
    const size_t k = i / FF, j = i % FF;
    act[i] = swiglu1(gu[k * 2 * FF + 2 * j], gu[k * 2 * FF + 2 * j + 1]);
}

template <bool NV, int R>
__global__ void __launch_bounds__(256, 2) k_moe_gemv_grp(
    const float* __restrict__ A, int lda, const int* __restrict__ rows,
    const uint8_t* const* __restrict__ tab, const float* __restrict__ factors,
    const int* __restrict__ tile_e, const int* __restrict__ tile_r0, const int* __restrict__ ntiles,
    const int* __restrict__ eoff, const int* __restrict__ ecnt,
    float* __restrict__ C, int N, int K) {
    constexpr int TV = SMALL_T, CPW = NV ? 8 : 4;
    __shared__ float e4[256];
    if ((int) blockIdx.y >= *ntiles) return;
    const int e = tile_e[blockIdx.y], r0 = tile_r0[blockIdx.y], nr = min(eoff[e] + ecnt[e] - r0, TV);
    const uint8_t* W = tab[e];
    if (!W) return;
    const uint8_t* S = W + (size_t) N * (NV ? K / 2 : K);
    if (NV) {
        for (int i = threadIdx.x; i < 256; i += blockDim.x) e4[i] = e4m3_decode(i) * 16384.0f;
        __syncthreads();
    }
    const int lane = threadIdx.x & 31, row0 = (blockIdx.x * (blockDim.x / 32) + threadIdx.x / 32) * R;
    if (row0 >= N) return;
    const float* xr[TV];
#pragma unroll
    for (int t = 0; t < TV; ++t) xr[t] = A + (size_t) (t < nr ? (rows ? rows[r0 + t] : r0 + t) : 0) * lda;
    const int kw = K / CPW;
    float acc[R][TV] = {};
#pragma unroll 2
    for (int i = lane; i < kw; i += 32) {
        uint32_t v[R]; uint8_t sc[R];
#pragma unroll
        for (int r = 0; r < R; ++r) {
            const size_t row = row0 + r;
            v[r] = __ldg(reinterpret_cast<const uint32_t*>(W + row * kw * 4) + i);
            sc[r] = NV ? __ldg(S + row * (K / 16) + (i >> 1)) : __ldg(S + row * (K / 32) + (i >> 3));
        }
        if (NV) {
            float wd[R][8], ws[R];
#pragma unroll
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p0 = e2m1x2(vv & 0xff), p1 = e2m1x2((vv >> 8) & 0xff), p2 = e2m1x2((vv >> 16) & 0xff), p3 = e2m1x2(vv >> 24);
                wd[r][0] = p0.x; wd[r][1] = p0.y; wd[r][2] = p1.x; wd[r][3] = p1.y;
                wd[r][4] = p2.x; wd[r][5] = p2.y; wd[r][6] = p3.x; wd[r][7] = p3.y;
                ws[r] = e4[sc[r]];
            }
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i),
                             b = __ldg(reinterpret_cast<const float4*>(xr[t]) + 2 * i + 1);
                for (int r = 0; r < R; ++r)
                    acc[r][t] += (wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w +
                                  wd[r][4] * b.x + wd[r][5] * b.y + wd[r][6] * b.z + wd[r][7] * b.w) * ws[r];
            }
        } else {
            float wd[R][4], ws[R];
            for (int r = 0; r < R; ++r) {
                const uint32_t vv = v[r];
                const float2 p01 = e4m3x2((vv & 0xffu) | ((vv & 0xff00u) << 8));
                const float2 p23 = e4m3x2(((vv >> 16) & 0xffu) | ((vv & 0xff000000u) >> 8));
                wd[r][0] = p01.x; wd[r][1] = p01.y; wd[r][2] = p23.x; wd[r][3] = p23.y;
                ws[r] = exp2f((float) sc[r] - 119.0f);
            }
            for (int t = 0; t < TV; ++t) {
                if (t >= nr) break;
                const float4 a = __ldg(reinterpret_cast<const float4*>(xr[t]) + i);
                for (int r = 0; r < R; ++r)
                    acc[r][t] += (wd[r][0] * a.x + wd[r][1] * a.y + wd[r][2] * a.z + wd[r][3] * a.w) * ws[r];
            }
        }
    }
    const float f = NV ? factors[e] : 1.0f;
    for (int t = 0; t < TV; ++t) {
        if (t >= nr) break;
        for (int r = 0; r < R; ++r) {
            const float x = warp_sum(acc[r][t]);
            if (!lane) C[(size_t) (r0 + t) * N + row0 + r] = NV ? x * f : x;
        }
    }
}

static double now_us() {
    using namespace std::chrono;
    return duration_cast<nanoseconds>(steady_clock::now().time_since_epoch()).count() / 1e3;
}

int main() {
    setenv("INK2_CPU_ACT", "int8", 1);
    setenv("INK2_CPU_OPT", "29", 1);
    setenv("INK2_NUMA_POOL", "0", 1);

    // Pinned host expert arena matching bel-server (~128 MB subset across 24 experts: 12 NV, 12 MX, rotating to defeat L3!)
    constexpr int HOST_EX = 32;
    uint8_t* h_arena;
    CK(cudaHostAlloc(&h_arena, (size_t) HOST_EX * MX_BYTES, cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(h_arena, 0x33, (size_t) HOST_EX * MX_BYTES);

    // Setup ink2cpu pool
    std::vector<const uint8_t*> ex_ptrs((size_t) NL * NE, nullptr);
    std::vector<uint8_t> home((size_t) NL * NE, 0);
    std::vector<float> f13((size_t) NL * NE, 1.0f), f2((size_t) NL * NE, 1.0f);
    for (int e = 0; e < NE; ++e) {
        ex_ptrs[0 * NE + e] = h_arena + (size_t) (e % HOST_EX) * MX_BYTES;   // layer 0 NVFP4
        ex_ptrs[23 * NE + e] = h_arena + (size_t) (e % HOST_EX) * MX_BYTES;  // layer 23 MXFP8
    }
    ink2cpu::InkBell* bell = nullptr;
    CK(cudaHostAlloc(&bell, sizeof(ink2cpu::InkBell), cudaHostAllocMapped | cudaHostAllocPortable));
    std::memset(bell, 0, sizeof(ink2cpu::InkBell));
    ink2cpu::Setup s;
    s.nl = NL; s.ne = NE; s.mx_first = MXFP8_FIRST; s.h = H; s.ff = FF;
    s.ex = ex_ptrs.data(); s.home = home.data();
    s.f13 = f13.data(); s.f2 = f2.data();
    s.nv_partA = NV_A; s.mx_partA = MX_A;
    s.gate_cap = GATE_CAP; s.up_cap = UP_CAP;
    s.bell[0] = bell; s.bell[1] = bell; s.threads = 5;
    ink2cpu::start(s);

    // Setup GPU buffers
    uint8_t *d_dst, *d_bg_dst;
    CK(cudaMalloc(&d_dst, 8 * MX_BYTES));
    CK(cudaMalloc(&d_bg_dst, 8 * MX_BYTES));
    const uint8_t **d_fsrc, **d_bg_fsrc, **d_tA, **d_tB;
    uint8_t **d_fdst, **d_bg_fdst;
    int *d_nfetch, *d_bg_nfetch;
    CK(cudaMalloc(&d_fsrc, 8 * sizeof(void*))); CK(cudaMalloc(&d_fdst, 8 * sizeof(void*)));
    CK(cudaMalloc(&d_bg_fsrc, 8 * sizeof(void*))); CK(cudaMalloc(&d_bg_fdst, 8 * sizeof(void*)));
    CK(cudaMalloc(&d_nfetch, 4)); CK(cudaMalloc(&d_bg_nfetch, 4));
    CK(cudaMalloc(&d_tA, NE * sizeof(void*))); CK(cudaMalloc(&d_tB, NE * sizeof(void*)));

    std::vector<const uint8_t*> h_fsrc(8), h_tA(NE), h_tB(NE), h_bg_src(8);
    std::vector<uint8_t*> h_fdst(8), h_bg_dst(8);
    for (int i = 0; i < 8; ++i) {
        h_fsrc[i] = h_arena + (size_t) i * MX_BYTES;
        h_bg_src[i] = h_arena + (size_t) (8 + i) * MX_BYTES;
        h_fdst[i] = d_dst + (size_t) i * MX_BYTES;
        h_bg_dst[i] = d_bg_dst + (size_t) i * MX_BYTES;
    }
    for (int e = 0; e < NE; ++e) {
        h_tA[e] = d_dst + (size_t) (e % 8) * MX_BYTES;
        h_tB[e] = h_tA[e] + NV_A;
    }
    CK(cudaMemcpy(d_fsrc, h_fsrc.data(), 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_fdst, h_fdst.data(), 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bg_fsrc, h_bg_src.data(), 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_bg_fdst, h_bg_dst.data(), 8 * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tA, h_tA.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(d_tB, h_tB.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
    int four = 4;
    CK(cudaMemcpy(d_bg_nfetch, &four, 4, cudaMemcpyHostToDevice));

    float *x, *gu, *act, *ey, *factors;
    int *tile_e, *tile_r0, *ntiles, *eoff, *ecnt;
    CK(cudaMalloc(&x, 8 * H * 4)); CK(cudaMalloc(&gu, 64 * 2 * FF * 4));
    CK(cudaMalloc(&act, 64 * FF * 4)); CK(cudaMalloc(&ey, 64 * H * 4));
    CK(cudaMalloc(&factors, NE * 4)); CK(cudaMemset(factors, 0x3f, NE * 4));
    CK(cudaMalloc(&tile_e, 64 * 4)); CK(cudaMalloc(&tile_r0, 64 * 4));
    CK(cudaMalloc(&ntiles, 4)); CK(cudaMalloc(&eoff, NE * 4)); CK(cudaMalloc(&ecnt, NE * 4));

    // Also create a secondary resident expert table & stream
    cudaStream_t fetch_stream, gpu_stream;
    CK(cudaStreamCreateWithFlags(&fetch_stream, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&gpu_stream, cudaStreamNonBlocking));

    unsigned seq = 0;
    auto run_cpu_jobs = [&](int layer, int njobs, int mult, int rot) {
        bell->layer = layer;
        bell->n = njobs;
        bell->t = mult;
        for (int j = 0; j < njobs; ++j) {
            bell->e[j] = (j + rot * njobs) % HOST_EX;
            bell->count[j] = mult;
            for (int r = 0; r < mult; ++r) { bell->row[j][r] = r; bell->slot[j][r] = j * mult + r; }
        }
        std::atomic_thread_fence(std::memory_order_release);
        bell->ring = ++seq;
        while (bell->ack[0] < seq) { }
        std::atomic_thread_fence(std::memory_order_acquire);
    };

    auto setup_gpu_plan = [&](int njobs, int mult, bool nv) {
        std::vector<int> h_eoff(NE, 0), h_ecnt(NE, 0), h_te(64, 0), h_tr0(64, 0);
        int nt = 0;
        for (int j = 0; j < njobs; ++j) {
            h_eoff[j] = j * mult;
            h_ecnt[j] = mult;
            h_te[nt] = j;
            h_tr0[nt] = j * mult;
            ++nt;
        }
        for (int e = 0; e < NE; ++e) {
            h_tA[e] = d_dst + (size_t) (e % 8) * MX_BYTES;
            h_tB[e] = h_tA[e] + (nv ? NV_A : MX_A);
        }
        CK(cudaMemcpy(d_tA, h_tA.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(d_tB, h_tB.data(), NE * sizeof(void*), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tile_e, h_te.data(), 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(tile_r0, h_tr0.data(), 64 * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ntiles, &nt, 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(eoff, h_eoff.data(), NE * 4, cudaMemcpyHostToDevice));
        CK(cudaMemcpy(ecnt, h_ecnt.data(), NE * 4, cudaMemcpyHostToDevice));
    };

    std::printf("=== Section 4: Nonresident Expert Execution Feasibility (i5-12400 5T VNNI + RTX 3060) ===\n");
    struct GroupCfg { const char* name; int layer; int njobs; size_t bytes; bool nv; };
    std::vector<GroupCfg> cfgs = {
        {"NVFP4 E=1 (4.48MB)", 0, 1, NV_BYTES, true},
        {"NVFP4 E=3 (13.44MB, typ outer hit-miss)", 0, 3, NV_BYTES, true},
        {"MXFP8 E=2 (16.42MB, typ outer miss)", 23, 2, MX_BYTES, false},
    };
    for (auto& cfg : cfgs) {
        std::printf("\n--- %s ---\n", cfg.name);
        CK(cudaMemcpy(d_nfetch, &cfg.njobs, 4, cudaMemcpyHostToDevice));
        for (int M : {1, 2, 3, 4, 8}) {
            const int nr = cfg.njobs * M;
            setup_gpu_plan(cfg.njobs, M, cfg.nv);

            // Warmup CPU
            for (int w = 0; w < 5; ++w) run_cpu_jobs(cfg.layer, cfg.njobs, M, w);

            // 1. CPU isolated (native ink2_cpu packed execution, rotating host slots)
            double t0 = now_us();
            for (int it = 0; it < 30; ++it) run_cpu_jobs(cfg.layer, cfg.njobs, M, it);
            double t_cpu_iso = (now_us() - t0) / 30.0;

            // 2. H2D k_fetch + GPU grouped execution (isolated)
            auto run_gpu_fetch = [&]() {
                k_fetch<<<dim3(FETCH_BLOCKS, cfg.njobs), 256, 0, fetch_stream>>>(d_fsrc, d_fdst, d_nfetch, cfg.bytes);
                CK(cudaStreamSynchronize(fetch_stream));
                if (cfg.nv) {
                    k_moe_gemv_grp<true, 4><<<dim3(2 * FF / 32, nr), 256, 0, gpu_stream>>>(x, H, nullptr, d_tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu<<<(nr * FF + 255) / 256, 256, 0, gpu_stream>>>(gu, act, nr);
                    k_moe_gemv_grp<true, 4><<<dim3(H / 32, nr), 256, 0, gpu_stream>>>(act, FF, nullptr, d_tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                } else {
                    k_moe_gemv_grp<false, 4><<<dim3(2 * FF / 32, nr), 256, 0, gpu_stream>>>(x, H, nullptr, d_tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    kb_swiglu<<<(nr * FF + 255) / 256, 256, 0, gpu_stream>>>(gu, act, nr);
                    k_moe_gemv_grp<false, 4><<<dim3(H / 32, nr), 256, 0, gpu_stream>>>(act, FF, nullptr, d_tB, factors, tile_e, tile_r0, ntiles, eoff, ecnt, ey, H, FF);
                }
                CK(cudaStreamSynchronize(gpu_stream));
            };
            for (int w = 0; w < 5; ++w) run_gpu_fetch();
            t0 = now_us();
            for (int it = 0; it < 30; ++it) run_gpu_fetch();
            double t_h2d_gpu = (now_us() - t0) / 30.0;

            // Measure H2D alone vs GPU compute alone
            t0 = now_us();
            for (int it = 0; it < 30; ++it) {
                k_fetch<<<dim3(FETCH_BLOCKS, cfg.njobs), 256, 0, fetch_stream>>>(d_fsrc, d_fdst, d_nfetch, cfg.bytes);
                CK(cudaStreamSynchronize(fetch_stream));
            }
            double t_h2d_only = (now_us() - t0) / 30.0;

            // 3. CPU concurrent with resident GPU experts (loop on gpu_stream during CPU jobs)
            std::atomic<bool> keep_gpu{true};
            std::thread gpu_thr([&]() {
                while (keep_gpu.load(std::memory_order_relaxed)) {
                    if (cfg.nv)
                        k_moe_gemv_grp<true, 4><<<dim3(2 * FF / 32, nr), 256, 0, gpu_stream>>>(x, H, nullptr, d_tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                    else
                        k_moe_gemv_grp<false, 4><<<dim3(2 * FF / 32, nr), 256, 0, gpu_stream>>>(x, H, nullptr, d_tA, factors, tile_e, tile_r0, ntiles, eoff, ecnt, gu, 2 * FF, H);
                }
                CK(cudaStreamSynchronize(gpu_stream));
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(2));
            t0 = now_us();
            for (int it = 0; it < 30; ++it) run_cpu_jobs(cfg.layer, cfg.njobs, M, it);
            double t_cpu_gpu = (now_us() - t0) / 30.0;
            keep_gpu.store(false);
            gpu_thr.join();

            // 4. CPU concurrent with background PCIe H2D k_fetch (DDR4 DMA contention!)
            std::atomic<bool> keep_pcie{true};
            double pcie_bw_sum = 0.0; int pcie_iters = 0;
            std::thread pcie_thr([&]() {
                while (keep_pcie.load(std::memory_order_relaxed)) {
                    double p0 = now_us();
                    k_fetch<<<dim3(FETCH_BLOCKS, 4), 256, 0, fetch_stream>>>(d_bg_fsrc, d_bg_fdst, d_bg_nfetch, NV_BYTES);
                    CK(cudaStreamSynchronize(fetch_stream));
                    double p1 = now_us();
                    pcie_bw_sum += 4.0 * NV_BYTES / ((p1 - p0) * 1e3);
                    ++pcie_iters;
                }
            });
            std::this_thread::sleep_for(std::chrono::milliseconds(5));
            t0 = now_us();
            for (int it = 0; it < 30; ++it) run_cpu_jobs(cfg.layer, cfg.njobs, M, it);
            double t_cpu_pcie = (now_us() - t0) / 30.0;
            keep_pcie.store(false);
            pcie_thr.join();

            std::printf("  M=%d (rows=%2d): CPU_iso=%7.1fus | H2D(%6.1fus)+GPU=%7.1fus | CPU+GPUres=%7.1fus | CPU+PCIe=%7.1fus (PCIe=%.2fGB/s during CPU, cont=%.2fx)\n",
                        M, nr, t_cpu_iso, t_h2d_only, t_h2d_gpu, t_cpu_gpu, t_cpu_pcie,
                        pcie_iters ? pcie_bw_sum / pcie_iters : 0.0, t_cpu_pcie / t_cpu_iso);
        }
    }

    ink2cpu::stop();
    return 0;
}
