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

void test_long_direct_growth_and_overflow() {
    // Verify >32K direct geometry (262144 logical cells, compact tile_rows=131328 < cells),
    // incremental VMM growth (8192 -> 40960 -> 65536), bounded sparse gather_direct,
    // compact bitmap mask, seq_rm / seq_cp ownership, and direct -> host overflow.
    constexpr uint32_t layers = 2;
    constexpr uint32_t max_cells = 262144;
    constexpr uint32_t init_cells = 8192;
    constexpr uint32_t tile_rows = 131328;
    const size_t total_blocks = ((size_t) max_cells/16)*layers;
    const qsa_host::config cfg{
        layers, max_cells, 16, (uint32_t) total_blocks, tile_rows, 4, 576,
        size_t(512) << 20, size_t(512) << 20, false, 8192, 2304*16,
        nullptr, 0, qsa_host::KV_NVFP4, false, true, init_cells,
    };
    qsa_host::store s(cfg);
    check(s.direct());
    check(s.direct_mapped_cells() == init_cells);
    check(s.direct_max_cells() == max_cells);
    const char * vmm_env = std::getenv("BEL_QSA_VMM");
    const bool expect_vmm = !vmm_env || std::strcmp(vmm_env, "0") != 0;
    check(s.direct_uses_vmm() == expect_vmm);

    cudaStream_t stream;
    check(cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking) == cudaSuccess);

    // Prepare 4 synthetic NVFP4 rows for distinct cell positions across 8192 and 40960.
    const std::vector<float> src = make_rows(4);
    std::vector<uint8_t> packed(4*576);
    std::vector<uint8_t> k_plane(4*288), v_plane(4*288);
    for (uint32_t r = 0; r < 4; ++r) {
        qsa_host::quantize_nvfp4_row_cpu(src.data() + r*512, packed.data() + r*576);
        qsa_host::quantize_nvfp4_row_cpu(src.data() + ((r + 1) % 4)*512, packed.data() + r*576 + 288);
        std::memcpy(k_plane.data() + r*288, packed.data() + r*576, 288);
        std::memcpy(v_plane.data() + r*288, packed.data() + r*576 + 288, 288);
    }

    uint8_t * dk = nullptr, * dv = nullptr;
    int64_t * dki = nullptr;
    check(cudaMalloc(&dk, k_plane.size()) == cudaSuccess);
    check(cudaMalloc(&dv, v_plane.size()) == cudaSuccess);
    check(cudaMalloc(&dki, 4*sizeof(int64_t)) == cudaSuccess);
    check(cudaMemcpy(dk, k_plane.data(), k_plane.size(), cudaMemcpyHostToDevice) == cudaSuccess);
    check(cudaMemcpy(dv, v_plane.data(), v_plane.size(), cudaMemcpyHostToDevice) == cudaSuccess);

    const int64_t early_cells[2] = { 17, 8191 };
    check(cudaMemcpy(dki, early_cells, sizeof(early_cells), cudaMemcpyHostToDevice) == cudaSuccess);
    s.append_direct(0, dk, dv, dki, dki, 2, stream);
    s.append_direct(1, dk + 2*288, dv + 2*288, dki, dki, 2, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess);

    // Grow past 32K boundary via VMM (VA must remain constant, existing cells preserved).
    check(s.estimate_grow_direct_bytes(40960) > 0);
    const bool moved = s.grow_direct(40960, stream);
    check(moved == !expect_vmm);
    check(s.direct_mapped_cells() >= 40960);

    const int64_t late_cells[2] = { 32769, 40000 };
    check(cudaMemcpy(dki, late_cells, sizeof(late_cells), cudaMemcpyHostToDevice) == cudaSuccess);
    s.append_direct(0, dk + 2*288, dv + 2*288, dki, dki, 2, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess);

    // Verify sparse compact gather_direct + compact bitmap mask at cells = 40001 (> 32768), cap = 256.
    constexpr uint32_t cap = 256;
    const uint32_t active = 40001;
    const int32_t ids[6] = { 40000, 17, -1, 32769, 40000, 17 }; // width=2, stride=3
    int32_t * dids = nullptr;
    uint16_t * dkv = nullptr, * dmask = nullptr;
    check(cudaMalloc(&dids, sizeof(ids)) == cudaSuccess);
    check(cudaMalloc(&dkv, cap*2048) == cudaSuccess);
    check(cudaMalloc(&dmask, size_t(cap)*2*sizeof(uint16_t)) == cudaSuccess);
    check(cudaMemcpy(dids, ids, sizeof(ids), cudaMemcpyHostToDevice) == cudaSuccess);

    s.gather_direct(0, dids, 6, active, cap, dkv, stream, true);
    s.build_compact_mask_bitmap_cuda(dids, 3, 2, active, cap, dmask, stream);
    check(cudaStreamSynchronize(stream) == cudaSuccess);

    std::vector<uint16_t> kv_out(cap*1024);
    std::vector<uint16_t> mask_out(cap*2);
    check(cudaMemcpy(kv_out.data(), dkv, kv_out.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);
    check(cudaMemcpy(mask_out.data(), dmask, mask_out.size()*sizeof(uint16_t), cudaMemcpyDeviceToHost) == cudaSuccess);

    // Sorted selected cells are {17, 32769, 40000} -> compact rows 0, 1, 2 (corresponding to packed rows 0, 2, 3).
    const uint32_t expected_src_row[3] = { 0, 2, 3 };
    auto half_to_float = [](uint16_t h) {
        __half hv = reinterpret_cast<__half &>(h);
        return __half2float(hv);
    };
    auto same_f = [](float a, float b) {
        return (std::isnan(a) && std::isnan(b)) || a == b;
    };
    float ref[512];
    for (int r = 0; r < 3; ++r) {
        const uint32_t sr = expected_src_row[r];
        qsa_host::dequantize_nvfp4_row_cpu(packed.data() + sr*576, ref);
        for (int i = 0; i < 512; ++i) check(same_f(half_to_float(kv_out[r*512 + i]), __half2float(__float2half(ref[i]))));
        qsa_host::dequantize_nvfp4_row_cpu(packed.data() + sr*576 + 288, ref);
        for (int i = 0; i < 512; ++i) check(same_f(half_to_float(kv_out[cap*512 + r*512 + i]), __half2float(__float2half(ref[i]))));
    }
    for (size_t i = 3*512; i < cap*512; ++i) check(kv_out[i] == 0);
    // Query 0: {40000(2), 17(0), -1}; Query 1: {32769(1), 40000(2), 17(0)}
    check(mask_out[0] == 0 && mask_out[1] == 0xfc00 && mask_out[2] == 0);
    check(mask_out[cap + 0] == 0 && mask_out[cap + 1] == 0 && mask_out[cap + 2] == 0);

    // Verify seq_cp & suffix seq_rm on direct VMM storage (including beyond mapped boundary).
    s.seq_cp(0, 40000, 40001, 41000);
    uint8_t row_buf[576], row_cp[576];
    s.read(0, 40000, row_buf);
    s.read(0, 41000, row_cp);
    check(std::memcmp(row_buf, packed.data() + 3*576, 576) == 0);
    check(std::memcmp(row_cp, packed.data() + 3*576, 576) == 0);
    s.seq_rm(0, 32769, max_cells);
    s.read(0, 40000, row_buf);
    for (auto b : row_buf) check(b == 0);

    // Partial block (cells 3000 valid, 3001 removed, 3002..3015 unwritten) plus legitimate all-zero cell 32.
    {
        uint8_t * zbuf = nullptr;
        int64_t * zki = nullptr;
        check(cudaMalloc(&zbuf, 3*576) == cudaSuccess);
        check(cudaMalloc(&zki, 3*sizeof(int64_t)) == cudaSuccess);
        const int64_t zcells[3] = { 3000, 3001, 32 };
        std::vector<uint8_t> hkv(3*288, 0);
        std::memcpy(hkv.data(), packed.data() + 0*576, 288);
        std::memcpy(hkv.data() + 288, packed.data() + 1*576, 288);
        check(cudaMemcpy(zbuf, hkv.data(), 3*288, cudaMemcpyHostToDevice) == cudaSuccess);
        std::memcpy(hkv.data(), packed.data() + 0*576 + 288, 288);
        std::memcpy(hkv.data() + 288, packed.data() + 1*576 + 288, 288);
        check(cudaMemcpy(zbuf + 3*288, hkv.data(), 3*288, cudaMemcpyHostToDevice) == cudaSuccess);
        check(cudaMemcpy(zki, zcells, sizeof(zcells), cudaMemcpyHostToDevice) == cudaSuccess);
        s.append_direct(0, zbuf, zbuf + 3*288, zki, zki, 3, stream);
        check(cudaStreamSynchronize(stream) == cudaSuccess);
        check(cudaFree(zki) == cudaSuccess);
        check(cudaFree(zbuf) == cudaSuccess);
        s.seq_rm(0, 3001, 3002);
        check(s.cell_state(0, 3000) == 1);
        check(s.cell_state(0, 3001) == 2);
        check(s.cell_state(0, 3002) == 0);
        check(s.cell_state(0, 32) == 1);
    }

    // Verify GPU-to-host overflow preserves authoritative cell validity (not payload-derived).
    s.transition_direct_to_host(size_t(16) << 20, 42000);
    check(!s.direct());
    check(s.statistics().overflowed);
    check(s.statistics().migrated_partial_blocks >= 4);
    check(s.cell_state(0, 17) == 1 && s.cell_state(0, 16) == 0 && s.cell_state(0, 18) == 0);
    check(s.cell_state(0, 3000) == 1 && s.cell_state(0, 3001) == 2 && s.cell_state(0, 3002) == 0);
    check(s.cell_state(0, 32) == 1 && s.cell_state(0, 33) == 0);
    check(s.cell_state(0, 40000) == 2 && s.cell_state(0, 41000) == 2);
    check(s.cell_state(1, 8191) == 1 && s.cell_state(1, 8190) == 0);
    s.read(0, 17, row_buf);
    check(std::memcmp(row_buf, packed.data() + 0*576, 576) == 0);
    s.read(0, 32, row_buf);
    for (auto b : row_buf) check(b == 0);
    s.read(1, 8191, row_buf);
    check(std::memcmp(row_buf, packed.data() + 3*576, 576) == 0);
    const uint64_t reuses_before = s.statistics().cell_reuses;
    s.write(0, 3001, packed.data() + 0*576);
    check(s.statistics().cell_reuses == reuses_before + 1);
    check(s.cell_state(0, 3001) == 1);

    check(cudaFree(dmask) == cudaSuccess);
    check(cudaFree(dkv) == cudaSuccess);
    check(cudaFree(dids) == cudaSuccess);
    check(cudaFree(dki) == cudaSuccess);
    check(cudaFree(dv) == cudaSuccess);
    check(cudaFree(dk) == cudaSuccess);
    check(cudaStreamDestroy(stream) == cudaSuccess);
}

} // namespace

int main() {
    try {
        test_quantize_cuda_vs_cpu();
        test_roundtrip();
        test_tile_dequant();
        test_long_direct_growth_and_overflow();
        std::printf("nvfp4 quantize cuda==cpu==ref exceptional=exact\n");
        return 0;
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
