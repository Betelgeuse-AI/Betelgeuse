#include "mmq.cuh"
#include "grouped.cuh"
#include "staging.cuh"
#include <cublas_v2.h>
#include <cstring>
#include <string>

using namespace pairs;

template<class F> static double measure(F fn, int reps = 31) {
    cudaEvent_t a, b;
    CU(cudaEventCreate(&a));
    CU(cudaEventCreate(&b));
    for (int i = 0; i < 5; ++i) { fn(); }
    std::vector<float> times;
    for (int i = 0; i < reps; ++i) {
        CU(cudaEventRecord(a));
        fn();
        CU(cudaEventRecord(b));
        CU(cudaEventSynchronize(b));
        float ms;
        CU(cudaEventElapsedTime(&ms, a, b));
        times.push_back(ms * 1000);
    }
    CU(cudaEventDestroy(a));
    CU(cudaEventDestroy(b));
    std::sort(times.begin(), times.end());
    return times[reps / 2];
}

// Independent accumulators measure only register-resident IMMA issue, not matrix bandwidth.
__global__ void int4_control(int * out, u32 a, u32 b, int iterations) {
    int d[8][4] = {};
    for (int i = 0; i < iterations; ++i) {
#pragma unroll
        for (int j = 0; j < 8; ++j) {
            asm volatile("mma.sync.aligned.m16n8k64.row.col.s32.u4.s4.s32 "
                "{%0,%1,%2,%3}, {%4,%4,%4,%4}, {%5,%5}, {%0,%1,%2,%3};"
                : "+r"(d[j][0]), "+r"(d[j][1]), "+r"(d[j][2]), "+r"(d[j][3]) : "r"(a), "r"(b));
        }
    }
    int sum = 0;
    for (int j = 0; j < 8; ++j) {
        for (int h = 0; h < 4; ++h) { sum += d[j][h]; }
    }
    out[blockIdx.x * blockDim.x + threadIdx.x] = sum;
}

static void check_groups(const block * host, const block * panel, uint4 * groups, float * x, float * y, int rows, int k) {
    constexpr int b = 19;
    std::vector<float> input(k*b), test(rows*b);
    for (int j = 1; j < b; ++j) {
        for (int i = 0; i < k; ++i) {
            input[j*k+i] = float((i*31 + j*97 + i*j*17) % 255 - 127) * (1 + i/256 % 4);
        }
    }
    CU(cudaMemcpy(x, input.data(), k*b*4, cudaMemcpyHostToDevice));
    quantize_groups<false><<<(k*b+2047)/2048, 256>>>(x, groups, k*b/256, k/256);
    group_mm<false>(panel, groups, y, k, rows, b, rows, 0);
    CU(cudaMemcpy(test.data(), y, test.size()*4, cudaMemcpyDeviceToHost));
    double err = 0, den = 0;
    for (int col = 0; col < b; ++col) {
        for (int row = 0; row < rows; row += std::max(1, rows/64)) {
            double ref = 0;
            for (int g = 0; g < k/256; ++g) {
                const float * vals = input.data() + col*k + g*256;
                float vmax = 0;
                for (int i = 0; i < 256; ++i) { vmax = fmaxf(vmax, fabsf(vals[i])); }
                float inv = vmax ? 127.f / vmax : 0;
                const block & w = host[row*(k/256)+g];
                float2 mo = __half22float2(w.meta);
                for (int i = 0; i < 256; ++i) {
                    int q = (w.codes[i/8] >> (4*(i%8))) & 15;
                    ref += (q + double(mo.y))*mo.x * std::nearbyint(vals[i]*inv) * (vmax / 127.f);
                }
            }
            double diff = ref - test[col*rows+row];
            err += diff*diff;
            den += ref*ref;
        }
    }
    printf("group256_b19_cpu_nmse=%.4g\n", err/den);
    if (!(err/den < 1.e-9)) { exit(10); }
}

// Measure the dense math alone, without unpack, group scales or attention.
static void ceilings(int rows, int k, float * out) {
    cublasHandle_t handle;
    if (cublasCreate(&handle) != CUBLAS_STATUS_SUCCESS) { exit(6); }
    constexpr int b = 512;
    int8_t * w, * a;
    CU(cudaMalloc(&w, size_t(rows) * k));
    CU(cudaMalloc(&a, size_t(b) * k));
    CU(cudaMemset(w, 1, size_t(rows) * k));
    CU(cudaMemset(a, 2, size_t(b) * k));
    int one = 1, zero = 0;
    auto mm = [&] {
        if (cublasGemmEx(handle, CUBLAS_OP_T, CUBLAS_OP_N, rows, b, k, &one, w, CUDA_R_8I, k,
                a, CUDA_R_8I, k, &zero, out, CUDA_R_32I, rows, CUBLAS_COMPUTE_32I, CUBLAS_GEMM_DEFAULT_TENSOR_OP) != CUBLAS_STATUS_SUCCESS) { exit(6); }
    };
    double us = measure(mm, 15);
    int value;
    CU(cudaMemcpy(&value, out, 4, cudaMemcpyDeviceToHost));
    if (value != 2*k) { exit(6); }
    printf("dense_s8_us=%.2f dense_s8_tops=%.3f\n", us, 2. * k * rows * b / (us * 1e6));
    CU(cudaFree(w));
    CU(cudaFree(a));
    cublasDestroy(handle);
    constexpr int iters = 1024;
    auto issue = [&] { int4_control<<<512, 128>>>(reinterpret_cast<int *>(out), 0x11111111, 0x22222222, iters); };
    us = measure(issue, 11);
    CU(cudaMemcpy(&value, out, 4, cudaMemcpyDeviceToHost));
    if (value != iters*64*2*32) { exit(6); }
    printf("u4_s4_register_control_us=%.2f tops=%.2f\n", us, 512.*4*8*iters*16*8*64*2/(us*1e6));
}

int main(int argc, char ** argv) {
    if (argc != 5) {
        fprintf(stderr, "usage: bench gguf byte_offset K N\n");
        return 1;
    }
    const int k = std::stoi(argv[3]), rows = std::stoi(argv[4]);
    if ((k != 6656 && k != 19968 && k != 4096) || rows < 256 || rows % 64 || rows > 202048 || k * int64_t(rows) > 1400000000) { return 1; }
    int count = rows * (k / 256);
    size_t bytes = count * sizeof(block);
    block * host;
    CU(cudaMallocHost(&host, bytes));
    FILE * f = fopen(argv[1], "rb");
    if (!f || fseek(f, std::stol(argv[2]), SEEK_SET) || fread(host, 1, bytes, f) != bytes) { return 2; }
    fclose(f);
    init();
    block * raw, * rt;
    u32 * buf, * cursor;
    float * x, * y, * partial;
    activation * q;
    CU(cudaMalloc(&raw, bytes));
    CU(cudaMalloc(&rt, bytes));
    CU(cudaMalloc(&buf, count / 32 * size_t(1 + header + max_words) * 4));
    CU(cudaMalloc(&cursor, 4));
    CU(cudaMalloc(&partial, count * 4));
    CU(cudaMalloc(&x, k * 4));
    CU(cudaMalloc(&y, rows * 4));
    CU(cudaMalloc(&q, (k / 32) * sizeof(activation)));
    double transfer = measure([&] { CU(cudaMemcpyAsync(raw, host, bytes, cudaMemcpyHostToDevice)); }, 9);
    size_t n = encode(raw, buf, count, cursor, k);
    double unpack_us = measure([&] { unpack(buf, rt, 0, count, k, 0); });
    std::vector<block> back(count);
    CU(cudaMemcpy(back.data(), rt, bytes, cudaMemcpyDeviceToHost));
    if (memcmp(host, back.data(), bytes)) {
        for (size_t i = 0; i < bytes; ++i) {
            if (((uint8_t *)host)[i] != ((uint8_t *)back.data())[i]) {
                fprintf(stderr, "first differing byte %zu: %02x vs %02x\n", i, ((uint8_t *)host)[i], ((uint8_t *)back.data())[i]);
                break;
            }
        }
        return 3;
    }
    std::vector<float> input(k), output(rows);
    for (int i = 0; i < k; ++i) { input[i] = sinf(i * 0.007f) * (1 + (i % 73)); }
    CU(cudaMemcpy(x, input.data(), k * 4, cudaMemcpyHostToDevice));
    quantize<<<k / 256, 256>>>(x, q, k);
    double us = measure([&] { gemv(buf, q, y, partial, rows, k, 0); });
    CU(cudaMemcpy(output.data(), y, rows * 4, cudaMemcpyDeviceToHost));
    std::vector<activation> hq(k / 32);
    CU(cudaMemcpy(hq.data(), q, k / 32 * sizeof(activation), cudaMemcpyDeviceToHost));
    double err = 0, den = 0;
    for (int i = 0; i < rows; ++i) {
        double ref = 0;
        for (int j = 0; j < k / 32; ++j) {
            const block & w = host[i * (k / 256) + j / 8];
            int sum = 0;
            for (int h = 0; h < 32; ++h) {
                int code = (w.codes[(j%8)*4 + h/8] >> ((h%8)*4)) & 15;
                sum += code * reinterpret_cast<const int8_t *>(hq[j].q)[h];
            }
            float2 ds = __half22float2(hq[j].ds), mo = __half22float2(w.meta);
            ref += double(mo.x) * (ds.x * sum + mo.y * ds.y);
        }
        err += (output[i] - ref) * (output[i] - ref);
        den += ref * ref;
    }
    double nmse = err / std::max(1.e-30, den);
    printf("N=%d K=%d raw=%zu packed=%zu bpw=%.5f h2d_us=%.2f h2d_GBs=%.2f unpack_us=%.2f gemv_us=%.2f physical_GBs=%.2f equivalent_GBs=%.2f mismatch=0 nmse=%.3g\n",
           rows, k, bytes, n, (n + sizeof(u32) * (slots + 256)) * 8. / (double(rows)*k), transfer, bytes / transfer * .001, unpack_us, us, n / us * .001, bytes / us * .001, nmse);
    if (!(nmse < 1.e-9)) { return 4; }
    double panel = measure([&] { unpack<true>(buf, rt, 0, count, k, 0); });
    if (rows <= 19968) {
        staging buffers(k, 2048);
        for (int mode : {0,1}) {
            double staged = measure([&] { buffers.run(buf, nullptr, q, y, partial, rows, k, 1, mode); }, 11);
            std::vector<float> check(rows);
            CU(cudaMemcpy(check.data(), y, rows * 4, cudaMemcpyDeviceToHost));
            double distance = 0;
            for (int i = 0; i < rows; ++i) { distance += pow(double(check[i]) - output[i], 2); }
            printf("staged_gemv overlap=%d us=%.2f nmse=%.4g\n", mode, staged, distance / den);
            if (!(distance / den < 1e-9)) { return 8; }
        }
    }
    CU(cudaFree(y));
    CU(cudaFree(q));
    CU(cudaFree(x));
    CU(cudaMalloc(&y, size_t(rows) * 512 * 4));
    CU(cudaMalloc(&q, 512 * (k / 32) * sizeof(activation)));
    CU(cudaMalloc(&x, k * 512 * 4));
    input.resize(k * 512);
    for (size_t i = k; i < input.size(); ++i) { input[i] = input[i % k] * ((i/k)%2 ? -1 : 1); }
    CU(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));
    quantize<<<k * 512 / 256, 256>>>(x, q, k * 512);
    for (int b : { 3, 16, 128, 512 }) {
        double mm = measure([&] { gemm(rt, q, y, k, rows, b, rows, 0); }, 7);
        std::vector<float> got(size_t(rows)*b);
        CU(cudaMemcpy(got.data(), y, got.size()*4, cudaMemcpyDeviceToHost));
        double err2 = 0;
        for (size_t i = 0; i < got.size(); ++i) {
            double diff = got[i] - output[i%rows] * ((i/rows)%2 ? -1 : 1);
            err2 += diff * diff;
        }
        printf("B=%d panel_us=%.2f mmq_us=%.2f tops=%.2f nmse=%.3g\n", b, panel, mm, 2. * k * rows * b / (mm * 1e6), err2 / (b*den));
        if (!(err2 / (b*den) < 1.e-8)) { return 5; }
    }
    auto * groups = reinterpret_cast<uint4 *>(q);
    std::vector<float> ref(size_t(rows)*512);
    for (int split : {0, 1}) {
        for (int b : {16, 128, 512}) {
            if (split) { quantize_groups<true><<<k*b/2048,256>>>(x, groups, k*b/256,k/256); }
            else { quantize_groups<false><<<k*b/2048,256>>>(x, groups, k*b/256,k/256); }
            double ms = measure([&] {
                if (split) { group_mm<true>(rt, groups, y, k, rows, b, rows, 0); }
                else { group_mm<false>(rt, groups, y, k, rows, b, rows, 0); }
            }, 9);
            std::vector<float> test(size_t(b)*rows);
            CU(cudaMemcpy(test.data(), y, test.size()*4, cudaMemcpyDeviceToHost));
            if (split && memcmp(ref.data(),test.data(),test.size()*4)) { fprintf(stderr, "split mismatch\n"); return 7; }
            if (!split) { std::copy(test.begin(),test.end(),ref.begin()); }
            double e2 = 0;
            for (size_t i = 0; i < test.size(); ++i) {
                double d = test[i] - output[i%rows] * ((i/rows)%2 ? -1 : 1);
                e2 += d*d;
            }
            printf("split=%d b=%d us=%.2f tops=%.2f vs_g32=%.4g\n",split,b,ms,2.*k*rows*b/(ms*1e6),e2/(b*den));
        }
    }
    if (rows <= 19968) {
        check_groups(host, rt, groups, x, y, rows, k);
        CU(cudaMemcpy(x, input.data(), input.size()*4, cudaMemcpyHostToDevice));
        quantize_groups<false><<<k*512/2048,256>>>(x, groups, k*512/256,k/256);
        CU(cudaMemcpy(host, rt, bytes, cudaMemcpyDeviceToHost));
        staging buffers(k, 2048);
        for (int mode : {0,1,2}) {
            double staged = measure([&] { buffers.run(buf, mode == 2 ? host : nullptr, groups, y, partial, rows, k, 512, mode != 0); }, 9);
            std::vector<float> check(ref.size());
            CU(cudaMemcpy(check.data(), y, check.size()*4, cudaMemcpyDeviceToHost));
            if (memcmp(check.data(),ref.data(),check.size()*4)) { return 9; }
            printf("staged_gemm source=%s overlap=%d us=%.2f\n", mode == 2 ? "pinned" : "compressed", mode != 0, staged);
        }
    }
    ceilings(rows, k, y);
    return 0;
}
