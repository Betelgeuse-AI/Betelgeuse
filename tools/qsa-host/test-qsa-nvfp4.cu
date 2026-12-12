#include "qsa-host-store.h"

#include <cuda_runtime.h>
#include <cuda_fp16.h>

#include <cmath>
#include <cstdio>
#include <cstring>
#include <random>
#include <stdexcept>
#include <string>
#include <vector>

namespace {

void check_impl(bool ok, int line) {
    if (!ok) throw std::runtime_error("NVFP4 test failed at line " + std::to_string(line));
}

#define check(condition) check_impl(condition, __LINE__)

// Reference quantizer written directly from the vLLM QSA NVFP4 writer
// (_store_qat_row): amax/6 clamped to [2^-9, 448] as an E4M3 scale, E2M1
// codes by alternating midpoint comparisons, scale byte 0x7f on inf/NaN amax.
void ref_quantize_head(const float * x, uint8_t * out) {
    uint8_t codes[256];
    for (int g = 0; g < 16; ++g) {
        float amax = 0.0f;
        for (int j = 0; j < 16; ++j) {
            const float v = x[g*16 + j];
            amax = std::isnan(v) ? INFINITY : std::fmax(amax, std::fabs(v));
        }
        float scaled = amax/6.0f;
        if (scaled < 0x1p-9f) scaled = 0x1p-9f;
        if (scaled > 448.0f) scaled = 448.0f;
        float s;
        uint8_t enc;
        if (std::isinf(scaled)) { enc = 0x7e; s = 448.0f; }
        else {
            enc = qsa_host::nvfp4_e4m3_encode(scaled);
            s = qsa_host::nvfp4_e4m3_decode(enc);
        }
        out[128 + g] = (amax < INFINITY) ? enc : 0x7f;
        for (int j = 0; j < 16; ++j) {
            const float v = x[g*16 + j];
            const float ax = std::fabs(v);
            uint32_t mag = 0;
            mag += (ax > 0.25f*s);
            mag += (ax >= 0.75f*s);
            mag += (ax > 1.25f*s);
            mag += (ax >= 1.75f*s);
            mag += (ax > 2.5f*s);
            mag += (ax >= 3.5f*s);
            mag += (ax > 5.0f*s);
            codes[g*16 + j] = (uint8_t) (mag | (std::signbit(v) ? 8u : 0u));
        }
    }
    for (int i = 0; i < 128; ++i) out[i] = (uint8_t) (codes[2*i] | (codes[2*i + 1] << 4));
}

std::vector<float> make_rows(size_t rows) {
    std::vector<float> x(rows*512);
    std::mt19937 rng(1234);
    std::normal_distribution<float> dist(0.0f, 2.0f);
    for (auto & v : x) v = dist(rng);
    // edge cases in row 0: zeros, ties at midpoints, tiny, huge, inf, nan, -0
    float * r0 = x.data();
    for (int i = 0; i < 16; ++i) r0[i] = 0.0f;
    r0[16] = -0.0f;
    r0[17] = 0x1p-20f;
    r0[18] = 1e30f;
    r0[19] = INFINITY;
    r0[20] = NAN;
    r0[21] = -INFINITY;
    r0[22] = -NAN;
    const float ties[] = {0.25f, 0.75f, 1.25f, 1.75f, 2.5f, 3.5f, 5.0f, 6.0f, 12.0f};
    for (int i = 0; i < 9; ++i) { r0[32 + i] = ties[i]; r0[64 + i] = -ties[i]; }
    // row 1: a group whose amax is driven by one NaN, and subnormal scales
    float * r1 = x.data() + 512;
    for (int i = 0; i < 16; ++i) r1[i] = 1e-4f*(i + 1);
    r1[5] = NAN;
    return x;
}

void test_quantize_cuda_vs_cpu() {
    constexpr size_t rows = 33;
    const std::vector<float> x = make_rows(rows);
    std::vector<uint8_t> cpu(rows*288), ref(rows*288), gpu(rows*288);
    for (size_t r = 0; r < rows; ++r) {
        qsa_host::quantize_nvfp4_row_cpu(x.data() + r*512, cpu.data() + r*288);
        ref_quantize_head(x.data() + r*512, ref.data() + r*288);
        ref_quantize_head(x.data() + r*512 + 256, ref.data() + r*288 + 144);
    }
    check(cpu == ref);
    float * dsrc = nullptr;
    uint8_t * ddst = nullptr;
    check(cudaMalloc(&dsrc, x.size()*sizeof(float)) == cudaSuccess);
    check(cudaMalloc(&ddst, gpu.size()) == cudaSuccess);
    check(cudaMemcpy(dsrc, x.data(), x.size()*sizeof(float), cudaMemcpyHostToDevice) == cudaSuccess);
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    qsa_host::quantize_nvfp4_cuda(dsrc, 0, rows, 512*sizeof(float), ddst, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess);
    check(cudaMemcpy(gpu.data(), ddst, gpu.size(), cudaMemcpyDeviceToHost) == cudaSuccess);
    if (gpu != cpu) {
        size_t bad = 0;
        for (size_t i = 0; i < gpu.size(); ++i) if (gpu[i] != cpu[i]) ++bad;
        std::fprintf(stderr, "cuda-vs-cpu byte mismatches: %zu/%zu\n", bad, gpu.size());
    }
    check(gpu == cpu);
    check(cudaFree(dsrc) == cudaSuccess);
    check(cudaFree(ddst) == cudaSuccess);
    check(cudaStreamDestroy(stream) == cudaSuccess);
}

void test_roundtrip() {
    constexpr size_t rows = 9;
    const std::vector<float> x = make_rows(rows);
    for (size_t r = 0; r < rows; ++r) {
        uint8_t packed[288];
        float back[512];
        qsa_host::quantize_nvfp4_row_cpu(x.data() + r*512, packed);
        qsa_host::dequantize_nvfp4_row_cpu(packed, back);
        if (r == 0) continue; // contains inf/nan edge cases by design
        // E2M1 round-to-nearest error is at most half the widest step (4..6).
        for (int h = 0; h < 2; ++h) {
            for (int g = 0; g < 16; ++g) {
                if (packed[h*144 + 128 + g] == 0x7f) continue; // inf/NaN group (row 1)
                const float s = qsa_host::nvfp4_e4m3_decode(packed[h*144 + 128 + g]);
                for (int j = 0; j < 16; ++j) {
                    const int i = h*256 + g*16 + j;
                    check(std::fabs(back[i] - x[r*512 + i]) <= 1.01f*s);
                }
            }
        }
    }
    // exceptional scale bytes: row 0 groups 1 (inf/nan) must be 0x7f
    uint8_t packed[288];
    qsa_host::quantize_nvfp4_row_cpu(x.data(), packed);
    check(packed[128 + 1] == 0x7f);
    check(packed[128 + 0] != 0x7f); // zero group: smallest scale, codes all zero
    check(packed[128 + 0] == 0x01); // 2^-9 in E4M3
}

void test_tile_dequant() {
    constexpr uint32_t cells = 64;
    const qsa_host::config cfg{1, cells, 16, 4, 64, 4, 576, size_t(1) << 20, size_t(64) << 20, false,
        0, 0, nullptr, 0, qsa_host::KV_NVFP4};
    qsa_host::store s(cfg);
    check(s.kv_format() == qsa_host::KV_NVFP4);
    const std::vector<float> x = make_rows(cells);
    std::vector<uint8_t> packed(cells*576);
    for (uint32_t c = 0; c < cells; ++c) {
        qsa_host::quantize_nvfp4_row_cpu(x.data() + c*512, packed.data() + c*576);
        qsa_host::quantize_nvfp4_row_cpu(x.data() + ((c + 7) % cells)*512, packed.data() + c*576 + 288);
    }
    s.seed(0, packed.data(), packed.size());
    const uint32_t sel[] = {3, 9, 40};
    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);
    uint16_t * ddst = nullptr;
    constexpr uint32_t cap = 256;
    check(cudaMalloc(&ddst, cap*2048) == cudaSuccess);
    {
        auto tile = s.gather(0, std::vector<uint32_t>(sel, sel + 3));
        tile.copy_nvfp4_f16_compact(ddst, 3, cap, stream);
    } // tile release must precede stream destruction
    check(cudaStreamSynchronize(stream) == cudaSuccess);
    std::vector<uint16_t> out(cap*1024);
    check(cudaMemcpy(out.data(), ddst, out.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    float back[512];
    for (int r = 0; r < 3; ++r) {
        const uint32_t c = sel[r];
        auto half_to_float = [](uint16_t h) {
            __half hv = reinterpret_cast<__half &>(h);
            return __half2float(hv);
        };
        qsa_host::dequantize_nvfp4_row_cpu(packed.data() + c*576, back);
        for (int i = 0; i < 512; ++i) check(half_to_float(out[r*512 + i]) == __half2float(__float2half(back[i])));
        qsa_host::dequantize_nvfp4_row_cpu(packed.data() + c*576 + 288, back);
        for (int i = 0; i < 512; ++i) check(half_to_float(out[cap*512 + r*512 + i]) == __half2float(__float2half(back[i])));
    }
    for (size_t i = 3*512; i < cap*512; ++i) check(out[i] == 0); // zero-filled padding
    // Bitmap selector + dense physical scatter must reproduce the same rows.
    {
        const int32_t ids[] = {40, -1, 3, 9, 3};
        int32_t * dids = nullptr;
        check(cudaMalloc(&dids, sizeof(ids)) == cudaSuccess);
        check(cudaMemcpy(dids, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess);
        std::vector<uint32_t> selected;
        s.select_union_bitmap_cuda(dids, 5, cells, stream, selected);
        check((selected == std::vector<uint32_t>{3, 9, 40}));
        auto tile = s.gather(0, selected);
        tile.copy_nvfp4_f16_dense(ddst, selected.data(), selected.size(), cells, cap, stream);
        check(cudaStreamSynchronize(stream) == cudaSuccess);
        check(cudaMemcpy(out.data(), ddst, out.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
        auto direct_cfg = cfg;
        direct_cfg.direct = true;
        direct_cfg.tile_rows = cap;
        qsa_host::store direct(direct_cfg);
        uint8_t * rows = nullptr;
        int64_t * idx = nullptr;
        check(cudaMalloc(&rows, packed.size()) == cudaSuccess);
        check(cudaMalloc(&idx, cells*sizeof(int64_t)) == cudaSuccess);
        std::vector<uint8_t> planes(packed.size());
        std::vector<int64_t> indices(cells);
        for (uint32_t i = 0; i < cells; ++i) {
            indices[i] = cells - 1 - i;
            std::memcpy(planes.data() + i*288, packed.data() + indices[i]*576, 288);
            std::memcpy(planes.data() + (cells + i)*288, packed.data() + indices[i]*576 + 288, 288);
        }
        check(cudaMemcpy(rows, planes.data(), planes.size(), cudaMemcpyHostToDevice) == cudaSuccess);
        check(cudaMemcpy(idx, indices.data(), cells*sizeof(int64_t), cudaMemcpyHostToDevice) == cudaSuccess);
        cudaGraph_t graph;
        cudaGraphExec_t exec;
        check(cudaStreamBeginCapture(stream, cudaStreamCaptureModeThreadLocal) == cudaSuccess);
        direct.append_direct(0, rows, rows + cells*288, idx, idx, cells, stream);
        direct.gather_direct(0, dids, 5, cells, cap, ddst, stream);
        check(cudaStreamEndCapture(stream, &graph) == cudaSuccess);
        check(cudaGraphInstantiate(&exec, graph, 0) == cudaSuccess);
        check(cudaGraphLaunch(exec, stream) == cudaSuccess);
        check(cudaStreamSynchronize(stream) == cudaSuccess);
        std::vector<uint16_t> actual(out.size());
        check(cudaMemcpy(actual.data(), ddst, cap*2048, cudaMemcpyDeviceToHost) == cudaSuccess);
        check(actual == out);
        direct.prepare_seq_rm(0, 4, 12);
        direct.seq_rm(0, 4, 12);
        uint8_t snapshot[576];
        direct.read(0, 3, snapshot);
        check(std::memcmp(snapshot, packed.data() + 3*576, 576) == 0);
        direct.read(0, 9, snapshot);
        for (auto byte : snapshot) check(byte == 0);
        const int32_t changed[] = {-1, 9, 9, -1, -1};
        check(cudaMemcpy(dids, changed, sizeof(changed), cudaMemcpyHostToDevice) == cudaSuccess);
        check(cudaGraphLaunch(exec, stream) == cudaSuccess);
        check(cudaStreamSynchronize(stream) == cudaSuccess);
        check(cudaMemcpy(actual.data(), ddst, cap*2048, cudaMemcpyDeviceToHost) == cudaSuccess);
        for (size_t i = 0; i < actual.size(); ++i) check(actual[i] == ((i/512)%cap == 9 ? out[i] : 0));
        check(cudaGraphExecDestroy(exec) == cudaSuccess);
        check(cudaGraphDestroy(graph) == cudaSuccess);
        check(cudaFree(idx) == cudaSuccess);
        check(cudaFree(rows) == cudaSuccess);
        check(cudaFree(dids) == cudaSuccess);
        auto half_to_float = [](uint16_t h) {
            __half hv = reinterpret_cast<__half &>(h);
            return __half2float(hv);
        };
        for (int r = 0; r < 3; ++r) {
            const uint32_t c = sel[r];
            qsa_host::dequantize_nvfp4_row_cpu(packed.data() + c*576, back);
            for (int i = 0; i < 512; ++i) check(half_to_float(out[c*512 + i]) == __half2float(__float2half(back[i])));
        }
    }
    check(cudaFree(ddst) == cudaSuccess);
    check(cudaStreamDestroy(stream) == cudaSuccess);
}

} // namespace

int main() {
    try {
        test_quantize_cuda_vs_cpu();
        test_roundtrip();
        test_tile_dequant();
        std::printf("nvfp4 quantize cuda==cpu==ref exceptional=exact\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
