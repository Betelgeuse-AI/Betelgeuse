// Standalone diagnostic. Use the production checkpoint reader and GPU kernels.
#include "../../ink2_engine.cu"

#include <array>
#include <barrier>
#include <immintrin.h>
#include <sched.h>

namespace {

constexpr int EXPERTS = 48, RESIDENT_MAX = 22, FETCH_MAX_TEST = 12;
using Clock = std::chrono::steady_clock;

double us(Clock::time_point start) {
    return std::chrono::duration<double, std::micro>(Clock::now() - start).count();
}

template <class T>
T * pinned(size_t n, unsigned flags = cudaHostAllocDefault) {
    T * ptr = nullptr;
    CK(cudaHostAlloc(&ptr, n * sizeof(T), flags));
    return ptr;
}

template <class T>
T * device(size_t n) {
    T * ptr = nullptr;
    CK(cudaMalloc(&ptr, n * sizeof(T)));
    return ptr;
}

// Each SIMD lane follows one CUDA lane. Shuffle offsets 16, 8, 4, 2, 1 reduce in that order.
float reduce_lanes(const __m256 * partial, int groups) {
    __m256 sum = partial[0];
    if (groups == 2) sum = _mm256_add_ps(sum, partial[1]);
    if (groups == 4) sum = _mm256_add_ps(_mm256_add_ps(sum, partial[2]), _mm256_add_ps(partial[1], partial[3]));
    const __m128 half_sum = _mm_add_ps(_mm256_castps256_ps128(sum), _mm256_extractf128_ps(sum, 1));
    const __m128 pair_sum = _mm_add_ps(half_sum, _mm_movehl_ps(half_sum, half_sum));
    return _mm_cvtss_f32(_mm_add_ss(pair_sum, _mm_movehdup_ps(pair_sum)));
}

__m256 e4m3_eight(__m128i bytes) {
    const __m128i code = _mm_cvtepu8_epi16(bytes);
    const __m128i sign = _mm_slli_epi16(_mm_and_si128(code, _mm_set1_epi16(128)), 8);
    const __m128i magnitude = _mm_slli_epi16(_mm_and_si128(code, _mm_set1_epi16(127)), 7);
    return _mm256_cvtph_ps(_mm_or_si128(sign, magnitude));
}

__m256 nv_column(__m256i packed, int offset) {
    const __m256 lut = _mm256_setr_ps(0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f);
    const __m256i code = _mm256_srlv_epi32(packed, _mm256_set1_epi32(offset * 4));
    const __m256 magnitude = _mm256_permutevar8x32_ps(lut, code);
    const __m256 sign = _mm256_castsi256_ps(_mm256_slli_epi32(_mm256_and_si256(code, _mm256_set1_epi32(8)), 28));
    return _mm256_xor_ps(magnitude, sign);
}

__m256 mx_column(__m256i packed, int offset) {
    const __m256i code = _mm256_and_si256(_mm256_srlv_epi32(packed, _mm256_set1_epi32(offset * 8)), _mm256_set1_epi32(255));
    const __m128i halves = _mm_packus_epi32(_mm256_castsi256_si128(code), _mm256_extracti128_si256(code, 1));
    return e4m3_eight(_mm_packus_epi16(halves, halves));
}

template <bool NV, bool UP>
void exact_rows(const uint8_t * w, const uint8_t * scales, const float * input, float factor, float * output, int thread, int threads) {
    constexpr int K = UP ? H : FF, N = UP ? 2 * FF : H;
    constexpr int COLS = NV ? 16 : 4, GROUPS = NV ? (UP ? 2 : 1) : 4;
    constexpr int BLOCKS = K / COLS, ITERATIONS = BLOCKS / 8;
    alignas(32) float x[ITERATIONS][COLS][8];
    for (int i = 0; i < ITERATIONS; ++i) {
        for (int column = 0; column < COLS; ++column) {
            for (int lane = 0; lane < 8; ++lane) x[i][column][lane] = input[(8 * i + lane) * COLS + column];
        }
    }
    const __m256i even = _mm256_setr_epi32(0, 2, 4, 6, 0, 2, 4, 6);
    const __m256i odd = _mm256_setr_epi32(1, 3, 5, 7, 1, 3, 5, 7);
    const float * mx_scale = nullptr;
    if constexpr (!NV) {
        static const auto table = [] {
            std::array<float, 256> result{};
            for (int i = 0; i < 256; ++i) result[i] = std::exp2(float(i) - 119.0f);
            return result;
        }();
        mx_scale = table.data();
    }
    for (int row = N * thread / threads; row < N * (thread + 1) / threads; ++row) {
        constexpr int weight_stride = NV ? K / 2 : K;
        constexpr int scale_stride = K / (NV ? 16 : 32);
        const uint8_t * weight = w + size_t(row) * weight_stride;
        const uint8_t * scale = scales + size_t(row) * scale_stride;
        __m256 sum[GROUPS] = {};
        for (int i = 0; i < ITERATIONS; i += GROUPS) {
            for (int group = 0; group < GROUPS; ++group) {
                const int block = i + group;
                const uint8_t * p = weight + block * (NV ? 64 : 32);
                __m256 partial, multiplier;
                if constexpr (NV) {
                    const __m256i a = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                    const __m256i b = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p + 32));
                    const __m256i low = _mm256_permute2x128_si256(_mm256_permutevar8x32_epi32(a, even), _mm256_permutevar8x32_epi32(b, even), 0x20);
                    const __m256i high = _mm256_permute2x128_si256(_mm256_permutevar8x32_epi32(a, odd), _mm256_permutevar8x32_epi32(b, odd), 0x20);
                    // NVCC rounds the second product before fusing the first one.
                    partial = _mm256_mul_ps(nv_column(low, 1), _mm256_load_ps(x[block][1]));
                    partial = _mm256_fmadd_ps(nv_column(low, 0), _mm256_load_ps(x[block][0]), partial);
                    for (int col = 2; col < 8; ++col) partial = _mm256_fmadd_ps(nv_column(low, col), _mm256_load_ps(x[block][col]), partial);
                    for (int col = 0; col < 8; ++col) partial = _mm256_fmadd_ps(nv_column(high, col), _mm256_load_ps(x[block][col + 8]), partial);
                    multiplier = _mm256_mul_ps(e4m3_eight(_mm_loadl_epi64(reinterpret_cast<const __m128i *>(scale + 8 * block))), _mm256_set1_ps(256.0f));
                } else {
                    const __m256i code = _mm256_loadu_si256(reinterpret_cast<const __m256i *>(p));
                    partial = _mm256_mul_ps(mx_column(code, 1), _mm256_load_ps(x[block][1]));
                    partial = _mm256_fmadd_ps(mx_column(code, 0), _mm256_load_ps(x[block][0]), partial);
                    for (int col = 2; col < 4; ++col) partial = _mm256_fmadd_ps(mx_column(code, col), _mm256_load_ps(x[block][col]), partial);
                    multiplier = _mm256_set1_ps(mx_scale[scale[block]]);
                }
                sum[group] = _mm256_fmadd_ps(partial, multiplier, sum[group]);
            }
        }
        output[row] = reduce_lanes(sum, GROUPS) * factor;
    }
}

struct Workers {
    const int count;
    std::barrier<> start;
    std::barrier<> done;
    std::vector<std::thread> threads;
    bool stop = false;
    std::function<void(int)> job;
    explicit Workers(int count) : count(count), start(count + 1), done(count + 1) {
        for (int t = 0; t < count; ++t) {
            threads.emplace_back([this, t] {
                cpu_set_t cpus;
                CPU_ZERO(&cpus);
                // Leave CPU 0 for the caller and the first three worker cores free in the two-worker run.
                CPU_SET(2 * (6 - this->count + t), &cpus);
                if (pthread_setaffinity_np(pthread_self(), sizeof(cpus), &cpus)) std::abort();
                for (;;) {
                    start.arrive_and_wait();
                    if (stop) return;
                    job(t);
                    done.arrive_and_wait();
                }
            });
        }
    }
    void run(const std::function<void(int)> & fn) {
        job = fn;
        start.arrive_and_wait();
        done.arrive_and_wait();
    }
    ~Workers() {
        stop = true;
        start.arrive_and_wait();
        for (auto & thread : threads) thread.join();
    }
};

struct Weights {
    const bool nv;
    const size_t bytes, part_a;
    uint8_t * arena;
    ink2cpu::ExpertParts parts[2 * NE];
    float up_factor[2 * NE] = {}, down_factor[2 * NE] = {};

    Weights(const Ckpt & ck, int layer) : nv(layer < MXFP8_FIRST), bytes(ex_bytes(layer)), part_a(ex_partA(layer)),
        arena(pinned<uint8_t>(EXPERTS * bytes, cudaHostAllocMapped)) {
        const std::string prefix = "model.llm.layers." + std::to_string(layer) + ".mlp.experts.";
        const std::string names[] = {"w13_weight", "w13_weight_scale", "w2_weight", "w2_weight_scale"};
        size_t sizes[4];
        const uint8_t * sources[4];
        for (int p = 0; p < 4; ++p) {
            const auto & tensor = ck.t(prefix + names[p]);
            sizes[p] = (tensor.end - tensor.begin) / NE;
            sources[p] = ck.data(prefix + names[p]);
        }
        if (sizes[0] + sizes[1] != part_a || part_a + sizes[2] + sizes[3] != bytes) std::abort();
        vec u, d;
        float uf = 1.0f, df = 1.0f;
        if (nv) {
            u = ck.f32(prefix + "w13_weight_amax");
            d = ck.f32(prefix + "w2_weight_amax");
            uf = ck.f32(prefix + "w13_weight_outer_scale_denominator").at(0);
            df = ck.f32(prefix + "w2_weight_outer_scale_denominator").at(0);
        }
        for (int e = 0; e < EXPERTS; ++e) {
            uint8_t * base = arena + e * bytes;
            uint8_t * cursor = base;
            for (int p = 0; p < 4; ++p) {
                std::memcpy(cursor, sources[p] + e * sizes[p], sizes[p]);
                cursor += sizes[p];
            }
            const int key = (nv ? 0 : NE) + e;
            parts[key] = {base, base + sizes[0], base + part_a, base + part_a + sizes[2], sizes[0], sizes[1], sizes[2], sizes[3]};
            up_factor[key] = nv ? u.at(e) / uf : 1.0f;
            down_factor[key] = nv ? d.at(e) / df : 1.0f;
        }
    }
    ~Weights() { CK(cudaFreeHost(arena)); }
};

struct Diff {
    size_t bits = 0, count = 0;
    double sq = 0;
    float max = 0;
    void compare(const float * got, const float * ref, int n) {
        for (int i = 0; i < n; ++i) {
            const float d = std::abs(got[i] - ref[i]);
            if (!std::isfinite(d)) std::abort();
            bits += std::memcmp(got + i, ref + i, sizeof(float)) != 0;
            sq += double(d) * d;
            max = std::max(max, d);
        }
        count += n;
    }
    void print(const char * name) const {
        std::printf("%s %zu/%zu rms=%.8g max=%.8g\n", name, bits, count, std::sqrt(sq / count), max);
    }
};

template <bool NV>
void run_probe(const Weights & weights, int threads) {
    const int layer = NV ? 0 : 1;
    const char * format = NV ? "nvfp4" : "mxfp8";
    std::printf("\n%s threads=%d\n", format, threads);
    auto * bell = pinned<ink2cpu::InkBell>(1);
    std::memset(bell, 0, sizeof(*bell));
    const uint8_t home[2 * NE] = {};
    ink2cpu::Setup setup{};
    setup.nl = 2;
    setup.ne = NE;
    setup.mx_first = 1;
    setup.h = H;
    setup.ff = FF;
    setup.ex_parts = weights.parts;
    setup.home = home;
    setup.f13 = weights.up_factor;
    setup.f2 = weights.down_factor;
    setup.gate_cap = GATE_CAP;
    setup.up_cap = UP_CAP;
    setup.bell[0] = bell;
    setup.threads = threads;

    cudaStream_t compute, activation, fetch;
    CK(cudaStreamCreateWithFlags(&compute, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&activation, cudaStreamNonBlocking));
    CK(cudaStreamCreateWithFlags(&fetch, cudaStreamNonBlocking));
    auto * gpu = device<uint8_t>(EXPERTS * weights.bytes);
    CK(cudaMemcpy(gpu, weights.arena, EXPERTS * weights.bytes, cudaMemcpyHostToDevice));
    const int key_base = layer * NE;
    const uint8_t * a[EXPERTS], * b[EXPERTS];
    for (int e = 0; e < EXPERTS; ++e) {
        a[e] = gpu + e * weights.bytes;
        b[e] = a[e] + weights.part_a;
    }
    const auto * da = static_cast<const uint8_t **>(upload(a, sizeof(a)));
    const auto * db = static_cast<const uint8_t **>(upload(b, sizeof(b)));
    const auto * dfu = static_cast<float *>(upload(weights.up_factor + key_base, EXPERTS * sizeof(float)));
    const auto * dfd = static_cast<float *>(upload(weights.down_factor + key_base, EXPERTS * sizeof(float)));
    auto * input = pinned<float>(SMALL_T * H);
    auto * gate_up = pinned<float>(2 * FF);
    auto * intermediate = pinned<float>(FF);
    auto * output = pinned<float>(H);
    auto * dx = device<float>(SMALL_T * H);
    auto * dy = device<float>(SMALL_T * TOPK * H);
    auto * dh = device<float>(SMALL_T * TOPK * FF);
    auto * dgu = device<float>(2 * FF);
    auto * cpu_dy = device<float>(H);
    auto * cpu_dh = device<float>(FF);
    auto * ids = device<int>(1);
    auto * jobs = device<VerifyExpertJob>(RESIDENT_MAX + FETCH_MAX_TEST);
    auto * counts = device<int>(2);
    auto * rows = device<int>(SMALL_T * TOPK);
    const int zero = 0, one = 1;
    CK(cudaMemcpy(rows, &zero, sizeof(zero), cudaMemcpyHostToDevice));
    CK(cudaMemcpy(counts, &one, sizeof(one), cudaMemcpyHostToDevice));
    const uint8_t * mapped = nullptr;
    CK(cudaHostGetDevicePointer(&mapped, weights.arena, 0));
    const uint8_t * source[FETCH_MAX_TEST];
    uint8_t * dest[FETCH_MAX_TEST];
    for (int i = 0; i < FETCH_MAX_TEST; ++i) {
        source[i] = mapped + (EXPERTS - FETCH_MAX_TEST + i) * weights.bytes;
        dest[i] = gpu + (EXPERTS - FETCH_MAX_TEST + i) * weights.bytes;
    }
    const auto * fsrc = static_cast<const uint8_t **>(upload(source, sizeof(source)));
    const auto * fdst = static_cast<uint8_t **>(upload(dest, sizeof(dest)));
    const int limit = FETCH_MAX_TEST;
    const auto * nfetch = static_cast<int *>(upload(&limit, sizeof(limit)));
    std::array<uint8_t, FETCH_MAX_TEST> formats{};
    formats.fill(NV ? 0u : 1u);
    const auto * format_dev = static_cast<uint8_t *>(upload(formats.data(), formats.size()));

    constexpr int SEED = 42;
    std::mt19937 gen(SEED);
    std::normal_distribution<float> distribution(0.0f, 1.0f);
    float reference[H], act_ref[FF], up_ref[2 * FF];
    const auto set_input = [&] {
        for (int i = 0; i < SMALL_T * H; ++i) input[i] = distribution(gen);
        CK(cudaMemcpy(dx, input, SMALL_T * H * sizeof(float), cudaMemcpyHostToDevice));
    };
    const auto launch_up = [&](int n, cudaStream_t stream, const int * group_ids) {
        if constexpr (NV) {
            k_gemv_nvfp4_u2<2, true, 16><<<dim3(2 * FF / 16, n), 128, 0, stream>>>(da, dfu, group_ids, dx, 0, nullptr, 2 * FF, H, dh);
        } else {
            k_gemv_mxfp8_sel<2, true><<<dim3(2 * FF / 16, n), 256, 0, stream>>>(da, group_ids, dx, 0, nullptr, 2 * FF, H, dh);
        }
    };
    const auto launch_down = [&](int n, cudaStream_t stream, const int * group_ids) {
        if constexpr (NV) {
            k_gemv_nvfp4_u2<3, false, 8><<<dim3(H / 48, n), 128, 0, stream>>>(db, dfd, group_ids, dh, FF, dy, H, FF, nullptr);
        } else {
            k_gemv_mxfp8_sel<2><<<dim3(H / 16, n), 256, 0, stream>>>(db, group_ids, dh, FF, dy, H, FF);
        }
    };
    constexpr int EXACTNESS_SAMPLES = 32;
    for (int quant : {0, 1}) {
        if (!NV && quant) break;
        setenv("INK2_CPU_ACT", quant ? "int8" : "fp32", 1);
        ink2cpu::start(setup);
        gen.seed(SEED);
        distribution.reset();
        Diff native_diff;
        for (int e = 0; e < EXACTNESS_SAMPLES; ++e) {
            set_input();
            CK(cudaMemcpy(ids, &e, sizeof(e), cudaMemcpyHostToDevice));
            launch_up(1, compute, ids);
            launch_down(1, compute, ids);
            CK(cudaMemcpyAsync(reference, dy, sizeof(reference), cudaMemcpyDeviceToHost, compute));
            CK(cudaStreamSynchronize(compute));
            std::memcpy(bell->x[0], input, H * sizeof(float));
            bell->layer = layer;
            bell->n = bell->t = bell->count[0] = 1;
            bell->e[0] = e;
            std::atomic_thread_fence(std::memory_order_release);
            bell->ring = e + 1;
            while (bell->ack[0] != unsigned(e + 1)) _mm_pause();
            std::atomic_thread_fence(std::memory_order_acquire);
            native_diff.compare(bell->y[0], reference, H);
        }
        ink2cpu::stop();
        bell->ring = 0;
        bell->ack[0] = 0;
        native_diff.print(quant ? "native-int8" : "native-fp32");
    }

    Workers pool(threads);
    const auto up = [&](int e) {
        const auto & part = weights.parts[key_base + e];
        pool.run([&](int t) { exact_rows<NV, true>(part.w13, part.s13, input, weights.up_factor[key_base + e], gate_up, t, threads); });
    };
    const auto down = [&](int e) {
        const auto & part = weights.parts[key_base + e];
        pool.run([&](int t) { exact_rows<NV, false>(part.w2, part.s2, intermediate, weights.down_factor[key_base + e], output, t, threads); });
    };
    const auto swiglu_gpu = [&] {
        CK(cudaMemcpyAsync(dgu, gate_up, 2 * FF * sizeof(float), cudaMemcpyHostToDevice, activation));
        kb_swiglu<<<(FF + 255) / 256, 256, 0, activation>>>(dgu, cpu_dh, 1);
        CK(cudaMemcpyAsync(intermediate, cpu_dh, FF * sizeof(float), cudaMemcpyDeviceToHost, activation));
        CK(cudaStreamSynchronize(activation));
    };
    gen.seed(SEED);
    distribution.reset();
    Diff up_diff, act_diff, down_diff, cpu_act_diff, all_cpu_diff, verifier_diff;
    for (int e = 0; e < EXACTNESS_SAMPLES; ++e) {
        set_input();
        CK(cudaMemcpyAsync(ids, &e, sizeof(e), cudaMemcpyHostToDevice, compute));
        launch_up(1, compute, ids);
        launch_down(1, compute, ids);
        if constexpr (NV) {
            k_gemv_nvfp4_u2<2, false, 16><<<2 * FF / 16, 128, 0, compute>>>(da, dfu, ids, dx, 0, dgu, 2 * FF, H, nullptr);
        } else {
            k_gemv_mxfp8_sel<2><<<2 * FF / 16, 256, 0, compute>>>(da, ids, dx, 0, dgu, 2 * FF, H);
        }
        CK(cudaMemcpyAsync(reference, dy, sizeof(reference), cudaMemcpyDeviceToHost, compute));
        CK(cudaMemcpyAsync(up_ref, dgu, sizeof(up_ref), cudaMemcpyDeviceToHost, compute));
        CK(cudaMemcpyAsync(act_ref, dh, sizeof(act_ref), cudaMemcpyDeviceToHost, compute));
        const VerifyExpertJob job{uint8_t(e), 0, 1};
        CK(cudaMemcpyAsync(jobs, &job, sizeof(job), cudaMemcpyHostToDevice, compute));
        k_verify_expert_u2<NV, true, 1><<<dim3(2 * FF / (NV ? 16 : 8), 1), 128, 0, compute>>>(da, dfu, dx, rows, jobs, counts, dh);
        k_verify_expert_u2<NV, false, 1><<<dim3(H / (NV ? 48 : 8), 1), 128, 0, compute>>>(db, dfd, dh, rows, jobs, counts, dy);
        CK(cudaMemcpyAsync(output, dy, H * sizeof(float), cudaMemcpyDeviceToHost, compute));
        CK(cudaStreamSynchronize(compute));
        verifier_diff.compare(output, reference, H);
        up(e);
        up_diff.compare(gate_up, up_ref, 2 * FF);
        swiglu_gpu();
        act_diff.compare(intermediate, act_ref, FF);
        down(e);
        down_diff.compare(output, reference, H);
        for (int i = 0; i < FF; ++i) {
            const float g = gate_up[2 * i], u = gate_up[2 * i + 1];
            intermediate[i] = (std::tanh(g / GATE_CAP) * GATE_CAP) * (1.0f / (1.0f + std::exp(-g))) * (std::tanh(u / UP_CAP) * UP_CAP);
        }
        cpu_act_diff.compare(intermediate, act_ref, FF);
        down(e);
        all_cpu_diff.compare(output, reference, H);
    }
    verifier_diff.print("verifier-vs-decode");
    up_diff.print("exact-up");
    act_diff.print("gpu-swiglu");
    down_diff.print("exact-output");
    cpu_act_diff.print("libm-swiglu");
    all_cpu_diff.print("libm-output");
    if (verifier_diff.bits || up_diff.bits || act_diff.bits || down_diff.bits) std::exit(2);

    cudaEvent_t fetch_part_a;
    CK(cudaEventCreateWithFlags(&fetch_part_a, cudaEventDisableTiming));
    const auto fetch_weights = [&](bool predictive, int n) {
        if (predictive) {
            k_fetch_oracle<<<2, 256, 0, fetch>>>(fsrc, fdst, format_dev, counts + 1);
        } else {
            k_fetch<<<dim3(2, n), 256, 0, fetch>>>(fsrc, fdst, nfetch, weights.part_a);
            CK(cudaEventRecord(fetch_part_a, fetch));
            k_fetch<<<dim3(2, n), 256, 0, fetch>>>(fsrc, fdst, nfetch, weights.bytes - weights.part_a, weights.part_a);
        }
    };

    cudaEvent_t completion, fetch_begin, fetch_end, resident_start, resident_done;
    CK(cudaEventCreateWithFlags(&completion, cudaEventDisableTiming));
    CK(cudaEventCreate(&fetch_begin));
    CK(cudaEventCreate(&fetch_end));
    CK(cudaEventCreate(&resident_start));
    CK(cudaEventCreate(&resident_done));

    constexpr int WARMUP = 4, SAMPLES = 40;
    struct Shape { int rows, resident, demand, predictive; };
    for (const Shape shape : {Shape{2, 8, 4, 4}, Shape{4, 16, 8, 4}, Shape{8, NV ? 18 : 22, 12, 4}}) {
        VerifyExpertJob plan[RESIDENT_MAX + FETCH_MAX_TEST];
        int row_index[SMALL_T * TOPK];
        int assigned = 0;
        for (int e = 0; e < shape.resident; ++e) {
            const int multiplicity = shape.rows == 2 ? 1 : 1 + e % (shape.rows == 4 ? 2 : 3);
            plan[e] = {uint8_t(e), uint8_t(assigned), uint8_t(multiplicity)};
            for (int r = 0; r < multiplicity; ++r) row_index[assigned++] = (e + r) % shape.rows;
        }
        for (int e = 0; e < FETCH_MAX_TEST; ++e) {
            plan[shape.resident + e] = {uint8_t(EXPERTS - FETCH_MAX_TEST + e), uint8_t(assigned), 1};
            row_index[assigned++] = e % shape.rows;
        }
        CK(cudaMemcpy(jobs, plan, (shape.resident + FETCH_MAX_TEST) * sizeof(VerifyExpertJob), cudaMemcpyHostToDevice));
        CK(cudaMemcpy(rows, row_index, assigned * sizeof(int), cudaMemcpyHostToDevice));
        set_input();
        std::printf("width=%d resident=%d demand=%d predictive=%d\n", shape.rows - 1, shape.resident, shape.demand, shape.predictive);
        struct Schedule { const char * name; bool cpu, gpu, predictive, alternate; int count; };
        for (const auto & sched : {
                Schedule{"cpu", true, false, false, false, 0},
                Schedule{"resident", false, true, false, false, 0},
                Schedule{"resident+cpu", true, true, false, false, 0},
                Schedule{"fetch-singleton+gpu", false, true, false, false, 1},
                Schedule{"demand+gpu", false, true, false, false, shape.demand},
                Schedule{"demand+gpu+cpu", true, true, false, false, shape.demand - 1},
                Schedule{"demand-then-cpu+gpu", true, true, false, true, shape.demand - 1},
                Schedule{"predictive+gpu", false, true, true, false, shape.predictive},
                Schedule{"predictive+gpu+cpu", true, true, true, false, shape.predictive},
                Schedule{"predictive-then-cpu+gpu", true, true, true, true, shape.predictive}}) {
            const int host_counts[] = {shape.resident, sched.count};
            CK(cudaMemcpy(counts, host_counts, sizeof(host_counts), cudaMemcpyHostToDevice));
            std::vector<double> wall, cpu, transfers, pcie, gpu;
            int overlap = 0;
            for (int i = 0; i < WARMUP + SAMPLES; ++i) {
                const auto start = Clock::now();
                if (sched.count) {
                    CK(cudaEventRecord(fetch_begin, fetch));
                    fetch_weights(sched.predictive, sched.count);
                    CK(cudaEventRecord(fetch_end, fetch));
                }
                if (sched.gpu) {
                    CK(cudaEventRecord(resident_start, compute));
                    k_verify_expert_u2<NV, true, 3><<<dim3(2 * FF / (NV ? 16 : 8), shape.resident), 128, 0, compute>>>(da, dfu, dx, rows, jobs, counts, dh);
                    k_verify_expert_u2<NV, false, 3><<<dim3(H / (NV ? 48 : 8), shape.resident), 128, 0, compute>>>(db, dfd, dh, rows, jobs, counts, dy);
                    CK(cudaEventRecord(resident_done, compute));
                    if (sched.count && !sched.predictive) {
                        CK(cudaStreamWaitEvent(compute, fetch_part_a));
                        k_verify_expert_u2<NV, true, 3><<<dim3(2 * FF / (NV ? 16 : 8), sched.count), 128, 0, compute>>>(da, dfu, dx, rows, jobs + shape.resident, counts + 1, dh);
                        CK(cudaStreamWaitEvent(compute, fetch_end));
                        k_verify_expert_u2<NV, false, 3><<<dim3(H / (NV ? 48 : 8), sched.count), 128, 0, compute>>>(db, dfd, dh, rows, jobs + shape.resident, counts + 1, dy);
                    }
                }
                if (sched.alternate) CK(cudaEventSynchronize(fetch_end));
                double cpu_time = 0, transfer_time = 0;
                if (sched.cpu) {
                    const int e = shape.resident + i % (EXPERTS - FETCH_MAX_TEST - shape.resident);
                    auto tick = Clock::now();
                    CK(cudaMemcpyAsync(input, dx, H * sizeof(float), cudaMemcpyDeviceToHost, activation));
                    CK(cudaStreamSynchronize(activation));
                    transfer_time += us(tick);
                    if (sched.gpu && i >= WARMUP) {
                        const cudaError_t status = cudaEventQuery(resident_done);
                        if (status == cudaErrorNotReady) ++overlap;
                        else CK(status);
                    }
                    tick = Clock::now();
                    up(e);
                    cpu_time += us(tick);
                    tick = Clock::now();
                    swiglu_gpu();
                    transfer_time += us(tick);
                    tick = Clock::now();
                    down(e);
                    cpu_time += us(tick);
                    tick = Clock::now();
                    CK(cudaMemcpyAsync(cpu_dy, output, H * sizeof(float), cudaMemcpyHostToDevice, activation));
                    CK(cudaEventRecord(completion, activation));
                    CK(cudaEventSynchronize(completion));
                    transfer_time += us(tick);
                }
                CK(cudaStreamSynchronize(compute));
                CK(cudaStreamSynchronize(fetch));
                const double elapsed = us(start);
                float fetch_ms = 0, gpu_ms = 0;
                if (sched.gpu) CK(cudaEventElapsedTime(&gpu_ms, resident_start, resident_done));
                if (sched.count) CK(cudaEventElapsedTime(&fetch_ms, fetch_begin, fetch_end));
                if (i >= WARMUP) {
                    wall.push_back(elapsed);
                    cpu.push_back(cpu_time);
                    transfers.push_back(transfer_time);
                    pcie.push_back(fetch_ms * 1000.0);
                    gpu.push_back(gpu_ms * 1000.0);
                }
            }
            const auto median = [](std::vector<double> & samples) {
                std::sort(samples.begin(), samples.end());
                return (samples[SAMPLES / 2 - 1] + samples[SAMPLES / 2]) / 2;
            };
            std::printf("%-26s wall_us=%7.1f cpu_us=%7.1f activation_us=%6.1f fetch_us=%7.1f resident_us=%6.1f overlap=%d/%d\n",
                        sched.name, median(wall), median(cpu), median(transfers), median(pcie), median(gpu), overlap, SAMPLES);
        }
    }
    CK(cudaEventDestroy(completion));
    CK(cudaEventDestroy(fetch_begin));
    CK(cudaEventDestroy(fetch_end));
    CK(cudaEventDestroy(fetch_part_a));
    CK(cudaEventDestroy(resident_start));
    CK(cudaEventDestroy(resident_done));
    CK(cudaStreamDestroy(compute));
    CK(cudaStreamDestroy(activation));
    CK(cudaStreamDestroy(fetch));
    for (const void * allocation : {static_cast<const void *>(da), static_cast<const void *>(db), static_cast<const void *>(dfu),
            static_cast<const void *>(dfd), static_cast<const void *>(gpu), static_cast<const void *>(dx), static_cast<const void *>(dy),
            static_cast<const void *>(dh), static_cast<const void *>(dgu), static_cast<const void *>(cpu_dy), static_cast<const void *>(cpu_dh),
            static_cast<const void *>(ids), static_cast<const void *>(jobs), static_cast<const void *>(counts), static_cast<const void *>(rows),
            static_cast<const void *>(fsrc), static_cast<const void *>(fdst),
            static_cast<const void *>(nfetch), static_cast<const void *>(format_dev)}) CK(cudaFree(const_cast<void *>(allocation)));
    CK(cudaFreeHost(bell));
    for (float * allocation : {input, gate_up, intermediate, output}) CK(cudaFreeHost(allocation));
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 3 || (std::strcmp(argv[2], "2") && std::strcmp(argv[2], "5"))) {
        std::fprintf(stderr, "usage: %s MODEL_SAFETENSORS 2|5\n", argv[0]);
        return 1;
    }
    if (!ink2cpu::isa()) return 1;
    const int threads = std::atoi(argv[2]);
    setenv("INK2_NUMA_POOL", "0", 1);
    Ckpt ck;
    ck.path = argv[1];
    const auto error = bel::safetensors::read_header(ck.path, ck.st);
    if (!error.empty()) { std::fprintf(stderr, "%s\n", error.c_str()); return 1; }
    const auto map_error = ck.map_file();
    if (!map_error.empty()) { std::fprintf(stderr, "%s\n", map_error.c_str()); return 1; }
    {
        Weights weights(ck, 0);
        run_probe<true>(weights, threads);
    }
    {
        Weights weights(ck, MXFP8_FIRST);
        run_probe<false>(weights, threads);
    }
}
