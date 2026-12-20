#include "mmq.cuh"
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
    ceilings(rows, k, y);
    return 0;
}
