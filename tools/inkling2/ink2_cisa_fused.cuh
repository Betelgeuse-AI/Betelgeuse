// Merge the three ordered shortlists. Each union block keeps the source index for each head.
__global__ void k_cisa_union(const int* lists, const int* counts, int4* blocks, int bound, int* sizes) {
    const int group = blockIdx.x;
    const int h = group * NREP;
    int i[NREP] = {};
    const int total[NREP] = {counts[h], counts[h + 1], counts[h + 2]};
    const int* src = lists + (size_t) h * Ink2Cisa::MAX_SHORTLIST;
    int4* dst = blocks + (size_t) group * bound;
    int n = 0;
    for (; n < bound; ++n) {
        const int a = i[0] < total[0] ? src[i[0]] : INT_MAX;
        const int b = i[1] < total[1] ? src[Ink2Cisa::MAX_SHORTLIST + i[1]] : INT_MAX;
        const int c = i[2] < total[2] ? src[2 * Ink2Cisa::MAX_SHORTLIST + i[2]] : INT_MAX;
        const int first = min(a, min(b, c));
        if (first == INT_MAX) break;
        dst[n] = make_int4(first, a == first ? i[0]++ : -1, b == first ? i[1]++ : -1, c == first ? i[2]++ : -1);
    }
    sizes[group] = n;
}

template <int RANK>
__global__ void k_cisa_fused_blocks(const float* __restrict__ q, const void* __restrict__ C, const half* __restrict__ sc,
                                   const float* __restrict__ rel, const int* __restrict__ pos, int fmt, int win,
                                   const int4* __restrict__ blocks, const int* __restrict__ sizes, int old, int recent, int max_chunks,
                                   float* __restrict__ scores, float* __restrict__ pm, float* __restrict__ pl,
                                   float* __restrict__ po, unsigned long long* __restrict__ timing = nullptr) {
    constexpr int TILE = 16, LD = RANK + 4, B = Ink2Cisa::CISA_BLK;
    const int tid = threadIdx.x, row = tid / 8, sub = tid % 8, h0 = blockIdx.y * NREP;
    const int p = *pos, past = max(0, p - win + 1) / B;
    const int stride = old + recent, bound = NREP * old, ordinal = blockIdx.x;
    const bool old_block = ordinal < bound;
    int4 item;
    if (old_block) {
        if (ordinal >= sizes[blockIdx.y]) return;
        item = blocks[(size_t) blockIdx.y * bound + ordinal];
    } else {
        const int j = ordinal - bound;
        item = make_int4(past + j, old + j, old + j, old + j);
    }
    const int first = item.x * B;
    const int n = min(B, p - first + 1);
    if (n <= 0) return;
    const int index[NREP] = {item.y, item.z, item.w};
    extern __shared__ __align__(16) float storage[];
    float* tile = storage + NREP * RANK;
    __shared__ float prob[NREP][TILE], mx[NREP], sum[NREP], adjust[NREP];
    for (int i = tid; i < NREP * RANK; i += HD) storage[i] = q[(size_t) h0 * RANK + i];
    if (tid < NREP) { mx[tid] = -INFINITY; sum[tid] = 0.0f; }
    float out[NREP][RANK / HD] = {};
    unsigned long long measured[4] = {};
    for (int k = 0; k < n; k += TILE) {
        auto tick = timing && tid == 0 ? clock64() : 0;
        const int count = min(TILE, n - k);
        for (int i = tid; i < TILE * RANK / 4; i += HD) {
            const int t = i / (RANK / 4), d = (i % (RANK / 4)) * 4;
            const float4 cell = t < count ? lat_ld4(C, sc, first + k + t, RANK, d, fmt) : make_float4(0, 0, 0, 0);
            *reinterpret_cast<float4*>(tile + t * LD + d) = cell;
        }
        __syncthreads();
        if (timing && tid == 0) { const auto now = clock64(); measured[0] += now - tick; tick = now; }
        float dot[NREP] = {};
        for (int d = sub * 4; d < RANK; d += 32) {
            const float4 x = *reinterpret_cast<const float4*>(tile + row * LD + d);
#pragma unroll
            for (int h = 0; h < NREP; ++h) {
                const float4 y = *reinterpret_cast<const float4*>(storage + h * RANK + d);
                dot[h] += x.x * y.x + x.y * y.y + x.z * y.z + x.w * y.w;
            }
        }
#pragma unroll
        for (int h = 0; h < NREP; ++h) {
            for (int offset = 4; offset; offset /= 2) dot[h] += __shfl_xor_sync(0xffffffffu, dot[h], offset, 8);
            const int dist = p - first - k - row;
            if (sub == 0) prob[h][row] = row < count ? dot[h] + (dist < EXTENT ? rel[(h0 + h) * EXTENT + dist] : 0.0f)
                                                     : -INFINITY;
        }
        __syncthreads();
        if (timing && tid == 0) { const auto now = clock64(); measured[1] += now - tick; tick = now; }
        if (tid < 2 * 32) {
            const int h = tid / TILE, t = tid % TILE;
            const float score = h < NREP ? prob[h][t] : -INFINITY;
            float highest = score;
            for (int offset = TILE / 2; offset; offset /= 2)
                highest = fmaxf(highest, __shfl_xor_sync(0xffffffffu, highest, offset, TILE));
            const float prev = h < NREP ? mx[h] : -INFINITY;
            const float m = fmaxf(prev, highest);
            const float w = h < NREP && t < count ? expf(score - m) : 0.0f;
            float total = w;
            for (int offset = TILE / 2; offset; offset /= 2)
                total += __shfl_xor_sync(0xffffffffu, total, offset, TILE);
            if (h < NREP) {
                prob[h][t] = w;
                if (t == 0) {
                    const float rescale = prev == -INFINITY ? 0.0f : expf(prev - m);
                    sum[h] = sum[h] * rescale + total; mx[h] = m; adjust[h] = rescale;
                }
            }
        }
        __syncthreads();
        if (timing && tid == 0) { const auto now = clock64(); measured[2] += now - tick; tick = now; }
#pragma unroll
        for (int d = 0; d < RANK / HD; ++d) {
#pragma unroll
            for (int h = 0; h < NREP; ++h) out[h][d] *= adjust[h];
            for (int t = 0; t < count; ++t) {
                const float x = tile[t * LD + d * HD + tid];
#pragma unroll
                for (int h = 0; h < NREP; ++h) out[h][d] += prob[h][t] * x;
            }
        }
        __syncthreads();
        if (timing && tid == 0) measured[3] += clock64() - tick;
    }
    if (timing && tid == 0)
        for (int phase = 0; phase < 4; ++phase) timing[((size_t) blockIdx.y * gridDim.x + ordinal) * 4 + phase] = measured[phase];
    for (int h = 0; h < NREP; ++h) {
        if (index[h] < 0) continue;
        const size_t offset = (size_t) (h0 + h) * stride + index[h];
        if (tid == 0) {
            pm[offset] = mx[h]; pl[offset] = sum[h];
            if (old_block) {
                const float score = mx[h] + logf(sum[h]);
                scores[(size_t) (h0 + h) * max_chunks + index[h]] = isfinite(score) ? score : -FLT_MAX;
            }
        }
#pragma unroll
        for (int d = 0; d < RANK / HD; ++d) po[offset * RANK + d * HD + tid] = out[h][d];
    }
}

__global__ void k_cisa_fused_parts(const int* pos, int win, const int* lists, const int* counts,
                                   const int* selected, const int* nselected, int old, int stride, int* parts) {
    const int h = blockIdx.x, p = *pos, B = Ink2Cisa::CISA_BLK;
    const int oldest = max(0, p - win + 1) / B;
    const int* list = lists + (size_t) h * Ink2Cisa::MAX_SHORTLIST;
    for (int i = threadIdx.x; i < stride; i += blockDim.x) {
        int part = -1;
        if (i < nselected[h]) {
            const int target = selected[(size_t) h * Ink2Cisa::MAX_SEL + i];
            for (int j = 0; j < counts[h]; ++j) if (list[j] == target) { part = j; break; }
        } else if (i >= old && oldest + i - old <= p / B) {
            part = i;
        }
        parts[(size_t) h * stride + i] = part;
    }
}
