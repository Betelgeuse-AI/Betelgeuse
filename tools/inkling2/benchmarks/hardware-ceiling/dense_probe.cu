// Standalone FP32-input dense projection timing using the native runtime kernels.
#include "../../ink2_engine.cu"
#include <cupti_range_profiler.h>
#include <cupti_profiler_target.h>

namespace {

__global__ void quantize_rows(const uint16_t * src, int8_t * codes, half * scales) {
    const size_t i = size_t(blockIdx.x) * blockDim.x + threadIdx.x;
    const float x = __uint_as_float(uint32_t(src[i]) << 16);
    const float maximum = warp_max(fabsf(x));
    const float scale = maximum / 127.0f;
    if ((threadIdx.x & 31) == 0) scales[i / 32] = __float2half_rn(scale);
    codes[i] = scale > 0 ? __float2int_rn(x / scale) : 0;
}

void print_counter_access() {
    CUpti_Profiler_Initialize_Params init = {CUpti_Profiler_Initialize_Params_STRUCT_SIZE};
    CUptiResult status = cuptiProfilerInitialize(&init);
    if (status == CUPTI_SUCCESS) {
        CUpti_RangeProfiler_Enable_Params enable = {CUpti_RangeProfiler_Enable_Params_STRUCT_SIZE};
        status = cuptiRangeProfilerEnable(&enable);
        if (status == CUPTI_SUCCESS) {
            CUpti_RangeProfiler_Disable_Params disable = {CUpti_RangeProfiler_Disable_Params_STRUCT_SIZE};
            disable.pRangeProfilerObject = enable.pRangeProfilerObject;
            cuptiRangeProfilerDisable(&disable);
        }
    }
    const char * name = nullptr;
    cuptiGetResultString(status, &name);
    std::printf("range profiler %d %s\n", int(status), name ? name : "unknown");
}

void measure(const Ckpt & ck, const std::string & name, int n, int k) {
    const std::string key = "model.llm." + name;
    const auto & tensor = ck.t(key);
    const size_t elements = size_t(n) * k;
    if (tensor.dtype != "BF16" || tensor.shape.size() != 2 || tensor.shape[0] < n || tensor.shape[1] != k) std::abort();
    auto * weights = static_cast<uint16_t *>(upload(ck.data(key), 2 * elements));
    auto * q = static_cast<int8_t *>(dalloc(elements));
    auto * ds = static_cast<half *>(dalloc(elements / 16));
    auto * y = dfloats(n);
    vec x(k), ref(n), got(n);
    std::mt19937 gen(42);
    std::normal_distribution<float> normal(0, 1);
    for (auto & v : x) v = normal(gen);
    const auto * dx = dvec(x);
    quantize_rows<<<elements / 256, 256>>>(weights, q, ds);
    cudaEvent_t start, end;
    CK(cudaEventCreate(&start));
    CK(cudaEventCreate(&end));
    auto time = [&](auto launch, float * result) {
        for (int i = 0; i < 5; ++i) launch();
        CK(cudaEventRecord(start));
        for (int i = 0; i < 50; ++i) launch();
        CK(cudaEventRecord(end));
        CK(cudaEventSynchronize(end));
        float elapsed = 0;
        CK(cudaEventElapsedTime(&elapsed, start, end));
        CK(cudaMemcpy(result, y, size_t(n) * sizeof(float), cudaMemcpyDeviceToHost));
        return elapsed / 50;
    };
    const int bf_threads = n <= 4096 ? 128 : 256;
    const int bf_rows = bf_threads / 8;
    const float bf_ms = time([&] {
        k_gemv_bf16<4><<<(n + bf_rows - 1) / bf_rows, bf_threads>>>(weights, dx, y, n, k);
    }, ref.data());
    const float q8_ms = time([&] {
        k_gemv_q8<4><<<(n + 31) / 32, 256, size_t(k) * sizeof(float)>>>(q, ds, dx, y, n, k);
    }, got.data());
    double sq = 0, ref_sq = 0;
    float max_diff = 0;
    for (int i = 0; i < n; ++i) {
        const float d = got[i] - ref[i];
        sq += double(d) * d;
        ref_sq += double(ref[i]) * ref[i];
        max_diff = std::max(max_diff, std::abs(d));
    }
    const bool same_top = std::max_element(ref.begin(), ref.end()) - ref.begin() ==
                          std::max_element(got.begin(), got.end()) - got.begin();
    std::printf("%s %dx%d bf16_ms=%.5f q8_ms=%.5f relative_rms=%.6f max_abs=%.6f top1_equal=%d\n",
                 name.c_str(), n, k, bf_ms, q8_ms, std::sqrt(sq / ref_sq), max_diff, same_top);
    CK(cudaEventDestroy(start));
    CK(cudaEventDestroy(end));
    for (void * p : {static_cast<void *>(weights), static_cast<void *>(q), static_cast<void *>(ds),
                    static_cast<void *>(y), static_cast<void *>(const_cast<float *>(dx))}) CK(cudaFree(p));
}

} // namespace

int main(int argc, char ** argv) {
    if (argc != 2) return 1;
    CK(cudaFree(nullptr));
    print_counter_access();
    Ckpt ck;
    ck.path = argv[1];
    if (!bel::safetensors::read_header(ck.path, ck.st).empty() || !ck.map_file().empty()) return 1;
    // Align the vocabulary test to a full quantization block and kernel row group.
    measure(ck, "unembed.weight", 200064, H);
    measure(ck, "layers.0.attn.wq_du.weight", QD, H);
    measure(ck, "layers.0.attn.wo_ud.weight", H, QD);
}
