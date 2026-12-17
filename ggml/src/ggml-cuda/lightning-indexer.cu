#include "common.cuh"
#include "lightning-indexer.cuh"
#include "fattn-common.cuh"
#include "convert.cuh"
#include "mma.cuh"
#include "top-k.cuh"
#include <cstring>

#if defined(GGML_CUDA_USE_CUB) && !defined(GGML_USE_MUSA)
#include <cub/version.cuh>
// Retain the tested legacy threshold-tie contract; newer DeviceTopK dispatch is not qualified.
#if CUB_VERSION == 300304 || (CUB_VERSION >= 200000 && CUB_VERSION < 300000)
#define GGML_CUDA_QSA_SELECTOR
#include <cub/block/block_radix_sort.cuh>
#endif
#endif

// tokens scored per block by the tile kernel
#define LIGHTNING_INDEXER_TILE_TOKENS 8

// heads whose queries the tile kernel stages per pass, MUSA arch 21 caps static shared memory
// at 28 KB and the queries of four heads do not fit there next to the key tile
#if defined(GGML_USE_MUSA) && defined(__MUSA_ARCH__) && __MUSA_ARCH__ < 220
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 2
#else
#define LIGHTNING_INDEXER_TILE_HEADS_PER_PASS 4
#endif


template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K>
static __global__ void lightning_indexer_kernel_mma(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3
    ) {
    constexpr int MMA_DIM = 16;
    constexpr int WAVE_SIZE = ggml_cuda_get_physical_warp_size();
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WAVE_SIZE;
    constexpr int N_EMBD_PADDED = N_EMBD + 8;
    constexpr int K_VECS_PADDED = K_VECS_PER_BLOCK + 8;
    constexpr int HEAD_CHUNK    = MMA_DIM;
    constexpr int N_HEAD_CHUNKS = N_HEAD / HEAD_CHUNK;
    constexpr int N_KV_TILES    = K_VECS_PER_BLOCK / MMA_DIM;
    constexpr int N_EMBD_TILES  = N_EMBD / MMA_DIM;

    static_assert(N_HEAD           % MMA_DIM == 0, "N_HEAD must be a multiple of 16");
    static_assert(N_EMBD           % MMA_DIM == 0, "N_EMBD must be a multiple of 16");
    static_assert(K_VECS_PER_BLOCK % MMA_DIM == 0, "K_VECS_PER_BLOCK must be a multiple of 16");

#if defined(AMD_WMMA_AVAILABLE) || defined(AMD_MFMA_AVAILABLE)
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float, ggml_cuda_mma::DATA_LAYOUT_J_MAJOR>;
#else
    using tile_qk = ggml_cuda_mma::tile<MMA_DIM, MMA_DIM, float>;
#endif

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WAVE_SIZE + i_lane;

    const int start_kv = blockIdx.x * K_VECS_PER_BLOCK;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    __shared__ float w_shared[N_HEAD];
    __shared__ half  q_shared[2][HEAD_CHUNK][N_EMBD_PADDED];
    __shared__ half  k_shared[K_VECS_PER_BLOCK][N_EMBD_PADDED];
    __shared__ float qk_chunk[HEAD_CHUNK][K_VECS_PADDED];
    __shared__ float score_shared[K_VECS_PER_BLOCK];

    for (int i = tid; i < N_HEAD; i += THREADS_PER_BLOCK) {
        w_shared[i] = w_base[i];
    }
    for (int i = tid; i < K_VECS_PER_BLOCK; i += THREADS_PER_BLOCK) {
        score_shared[i] = 0.0f;
    }

    constexpr int N_K_VEC = K_VECS_PER_BLOCK * (N_EMBD / 4);
    if constexpr (TYPE_K == GGML_TYPE_F16) {
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const int2 * k_ptr = (const int2 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = k_ptr[i_embd4];
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    } else {
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, half, 4>();
        for (int i = tid; i < N_K_VEC; i += THREADS_PER_BLOCK) {
            const int i_k_vec = i / (N_EMBD / 4);
            const int i_embd4 = i % (N_EMBD / 4);
            const int i_kv    = start_kv + i_k_vec;
            if (i_kv < n_kv) {
                const void * k_ptr = (const void *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                dequantize_k(k_ptr, &k_shared[i_k_vec][i_embd4*4], i_embd4*4);
            } else {
                *(int2 *) &k_shared[i_k_vec][i_embd4*4] = make_int2(0, 0);
            }
        }
    }

    constexpr int N_Q_CHUNK_VEC = HEAD_CHUNK * (N_EMBD / 4);
    constexpr int N_Q_NEXT = (N_Q_CHUNK_VEC + THREADS_PER_BLOCK - 1) / THREADS_PER_BLOCK;

    for (int i = tid; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK) {
        const int i_head  = i / (N_EMBD / 4);
        const int i_embd4 = i % (N_EMBD / 4);
        const float4 q = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
        const half2 qh[2] = {make_half2(q.x, q.y), make_half2(q.z, q.w)};
        ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[0][i_head][i_embd4*4], qh);
    }

    __syncthreads();

    constexpr ggml_cuda_mma::data_layout input_layout = ggml_cuda_mma::get_input_data_layout();

    for (int hc = 0; hc < N_HEAD_CHUNKS; ++hc) {
        const int buf  = hc & 1;
        const int nbuf = (hc + 1) & 1;
        const bool has_next = (hc + 1) < N_HEAD_CHUNKS;

        float4 q_next[N_Q_NEXT];
        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = (hc + 1) * HEAD_CHUNK + i / (N_EMBD / 4);
                const int i_embd4 =                         i % (N_EMBD / 4);
                q_next[j] = *(const float4 *) (q_base + i_head*nbq1 + i_embd4*sizeof(float4));
            }
        }

        for (int kt = i_warp; kt < N_KV_TILES; kt += WARPS_PER_BLOCK) {
            tile_qk Dqk;
#pragma unroll
            for (int et = 0; et < N_EMBD_TILES; ++et) {
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Aq;
                ggml_cuda_mma::tile<MMA_DIM, MMA_DIM/2, half2, input_layout> Bk;
                ggml_cuda_mma::load_generic(Aq, (const half2 *) &q_shared[buf][0][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::load_generic(Bk, (const half2 *) &k_shared[kt*MMA_DIM][et*MMA_DIM], N_EMBD_PADDED/2);
                ggml_cuda_mma::mma(Dqk, Aq, Bk);
            }
#pragma unroll
            for (int l = 0; l < Dqk.ne; ++l) {
                const int head_local = Dqk.get_i(l);
                const int kv_local   = kt*MMA_DIM + Dqk.get_j(l);
                qk_chunk[head_local][kv_local] = Dqk.x[l];
            }
        }

        __syncthreads();

        if (has_next) {
#pragma unroll
            for (int i = tid, j = 0; i < N_Q_CHUNK_VEC; i += THREADS_PER_BLOCK, ++j) {
                const int i_head  = i / (N_EMBD / 4);
                const int i_embd4 = i % (N_EMBD / 4);
                const half2 qh[2] = {make_half2(q_next[j].x, q_next[j].y), make_half2(q_next[j].z, q_next[j].w)};
                ggml_cuda_memcpy_1<sizeof(qh)>(&q_shared[nbuf][i_head][i_embd4*4], qh);
            }
        }

        for (int kv = tid; kv < K_VECS_PER_BLOCK; kv += THREADS_PER_BLOCK) {
            float s = 0.0f;
#pragma unroll
            for (int h = 0; h < HEAD_CHUNK; ++h) {
                const float qk = qk_chunk[h][kv];
                s += (qk > 0.0f ? qk : 0.0f) * w_shared[hc*HEAD_CHUNK + h];
            }
            score_shared[kv] += s;
        }

        __syncthreads();
    }

    for (int i_kv_local = tid; i_kv_local < K_VECS_PER_BLOCK; i_kv_local += THREADS_PER_BLOCK) {
        const int i_kv = start_kv + i_kv_local;
        if (i_kv < n_kv) {
            const half  * m_base   = (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float       * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            dst_base[i_kv] = score_shared[i_kv_local] + __half2float(m_base[i_kv]);
        }
    }
}

// TODO there is one ugly assumption used in this kernel - that WARP_SIZE is equal to 32
// thanks to that one warp operating on float4 processes whole indexer K/Q vectors
// 32 * 4 = 128 (N_EMBD)

template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K, bool indirect = false>
static __global__ void lightning_indexer_kernel_vec(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * map = nullptr, const int2 * visible = nullptr, int pool_offset = 0, int map_rows = 0
    ) {

    constexpr int K_VECS_PER_WARP = K_VECS_PER_BLOCK / WARPS_PER_BLOCK;
    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;

    const int i_batch  = blockIdx.y;
    const int i_stream = blockIdx.z;
    const int i_warp   = threadIdx.y;
    const int i_lane   = threadIdx.x;
    const int tid      = i_warp * WARP_SIZE + i_lane;

    // each warp processes K_VECS_PER_WARP K vectors
    const int start_kv_block = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_kv = start_kv_block + i_warp * K_VECS_PER_WARP;

    const char  * q_base = (const char  *)                 Q + i_batch*nbq2 + i_stream*nbq3;
    const float * w_base = (const float *) ((const char *) W + i_batch*nbw1 + i_stream*nbw3);

    // phase 1 - load (and dequantize if needed) K to registers

    float4 k_reg_f[K_VECS_PER_WARP];

    if constexpr (TYPE_K == GGML_TYPE_F32) {
        // direct copy of float4
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const float4 * k_base = (const float4 *) ((const char *) K + i_kv*nbk2 + i_stream*nbk3);
                k_reg_f[k] = k_base[i_lane];
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    } else {
        // dequantize remaining types to float
        constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            int i_kv = start_kv + k;
            if (i_kv < n_kv) {
                const int idx = indirect ? map[pool_offset + i_kv] : i_kv;
                const int row = indirect && (idx < 0 || idx >= map_rows) ? 0 : idx;
                const void * k_base = K + row*nbk2 + i_stream*nbk3;
                dequantize_k(k_base, &k_reg_f[k], i_lane * 4);
            } else {
                k_reg_f[k] = make_float4(0, 0, 0, 0);
            }
        }
    }

    float score_k[K_VECS_PER_WARP] = { 0.0f };

    // load weights and Q only for N_HEAD_INNER heads at once to reduce shared memory usage
    constexpr int N_HEAD_INNER = N_HEAD / 4;

    for (int i_head_0 = 0; i_head_0 < N_HEAD; i_head_0 += N_HEAD_INNER) {
        // phase 2 - load weights and Q to shared memory

        __shared__ float  w_shared[N_HEAD_INNER];
        __shared__ float4 q_shared_f[N_HEAD_INNER][N_EMBD / 4];

        if (tid < N_HEAD_INNER) {
            w_shared[tid] = w_base[i_head_0 + tid];
        }

        constexpr int n_q = N_HEAD_INNER * (N_EMBD / 4);
#pragma unroll
        for (int i_q = tid; i_q < n_q; i_q += THREADS_PER_BLOCK) {
            const int i_head_inner = i_q / (N_EMBD / 4);
            const int i_head = i_head_0 + i_head_inner;
            const int i_embd = i_q % (N_EMBD / 4);
            q_shared_f[i_head_inner][i_embd] = *(const float4 *) (q_base + i_head*nbq1 + i_embd*sizeof(float4));
        }

        __syncthreads();

        // phase 3 - calculate lightning indexer scores

        for (int i_head_inner = 0; i_head_inner < N_HEAD_INNER; ++i_head_inner) {
            const float w_val = w_shared[i_head_inner];
            float qk[K_VECS_PER_WARP] = { 0.0f };

            // dot product of floats
            const float4 q_vec = q_shared_f[i_head_inner][i_lane];

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                ggml_cuda_mad(qk[k], q_vec.x, k_reg_f[k].x);
                ggml_cuda_mad(qk[k], q_vec.y, k_reg_f[k].y);
                ggml_cuda_mad(qk[k], q_vec.z, k_reg_f[k].z);
                ggml_cuda_mad(qk[k], q_vec.w, k_reg_f[k].w);
            }

#pragma unroll
            for (int k = 0; k < K_VECS_PER_WARP; ++k) {
                float sum = warp_reduce_sum<WARP_SIZE, true>(qk[k]);

                // ReLU, weight
                if (i_lane == 0) {
                    sum = (sum > 0.0f) ? sum : 0.0f;
                    score_k[k] += sum * w_val;
                }
            }
        }

        __syncthreads();
    }

    // phase 4 - store outputs to shared memory

    __shared__ float dst_shared[K_VECS_PER_BLOCK];

    if (i_lane == 0) {
#pragma unroll
        for (int k = 0; k < K_VECS_PER_WARP; ++k) {
            dst_shared[i_warp * K_VECS_PER_WARP + k] = score_k[k];
        }
    }

    __syncthreads();

    // phase 5 - write from shared memory to VRAM in coalesced manner

    if (tid < K_VECS_PER_BLOCK) {
        int i_kv = start_kv_block + tid;
        if (i_kv < n_kv) {
            const half * m_base = indirect ? nullptr : (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
            float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);
            const int p = pool_offset + i_kv;
            const float mask = indirect ? (p >= visible[i_batch].x && p < visible[i_batch].y ? 0.0f : -INFINITY) : __half2float(m_base[i_kv]);
            dst_base[i_kv] = dst_shared[tid] + mask;
        }
    }
}

// one block scores a tile of K_VECS_PER_BLOCK keys against TOKENS_PER_BLOCK tokens: the keys are
// staged in half precision and the queries of every head in float, each thread owns KEYS_PER_THREAD
// keys for one token, a warp shares its token so the query reads are broadcasts, and every key
// element is widened once for all heads, so no dot product needs a cross thread reduction
template <int WARPS_PER_BLOCK, int K_VECS_PER_BLOCK, int64_t N_EMBD, int64_t N_HEAD, ggml_type TYPE_K, bool indirect = false>
static __global__ void lightning_indexer_kernel_tile(
        const float * Q, const char * K, const float * W, const half * M, float * dst,
        int64_t n_stream, int64_t n_batch, int64_t n_kv,
        size_t nb1, size_t nb2, size_t nb3,
        size_t nbq1, size_t nbq2, size_t nbq3,
        size_t nbk1, size_t nbk2, size_t nbk3,
        size_t nbw1, size_t nbw2, size_t nbw3,
        size_t nbm1, size_t nbm2, size_t nbm3,
        int64_t nem3, const int32_t * map = nullptr, const int2 * visible = nullptr, int pool_offset = 0, int map_rows = 0
    ) {

    constexpr int THREADS_PER_BLOCK = WARPS_PER_BLOCK * WARP_SIZE;
    constexpr int TOKENS_PER_BLOCK  = LIGHTNING_INDEXER_TILE_TOKENS;
    constexpr int KEY_LANES         = THREADS_PER_BLOCK / TOKENS_PER_BLOCK;
    constexpr int KEYS_PER_THREAD   = K_VECS_PER_BLOCK / KEY_LANES;
    constexpr int N_EMBD_H2         = N_EMBD / 2;
    constexpr int HEADS_PER_PASS    = N_HEAD < LIGHTNING_INDEXER_TILE_HEADS_PER_PASS ? N_HEAD : LIGHTNING_INDEXER_TILE_HEADS_PER_PASS;

    static_assert(THREADS_PER_BLOCK % TOKENS_PER_BLOCK == 0, "threads must cover the token tile");
    static_assert(K_VECS_PER_BLOCK % KEY_LANES == 0, "key lanes must cover the key tile");
    static_assert(N_HEAD % HEADS_PER_PASS == 0, "head passes must cover the heads");

    const int tid         = threadIdx.y * WARP_SIZE + threadIdx.x;
    const int start_kv    = blockIdx.x * K_VECS_PER_BLOCK;
    const int start_batch = blockIdx.y * TOKENS_PER_BLOCK;
    const int i_stream    = blockIdx.z;

    // the row padding keeps the keys of consecutive threads in distinct banks
    __shared__ half2 k_shared[K_VECS_PER_BLOCK][N_EMBD_H2 + 1];
    __shared__ float2 q_shared[HEADS_PER_PASS][TOKENS_PER_BLOCK][N_EMBD_H2];
    __shared__ float w_shared[N_HEAD][TOKENS_PER_BLOCK];

    // phase 1 - stage the key tile four elements at a time, rows past n_kv are zero

#pragma unroll
    for (int i = tid; i < K_VECS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
        const int r  = i / (N_EMBD / 4);
        const int c4 = i % (N_EMBD / 4);

        half2 lo = make_half2(0.0f, 0.0f);
        half2 hi = lo;
        if (start_kv + r < n_kv) {
            const int idx = indirect ? map[pool_offset + start_kv + r] : start_kv + r;
            const int row = indirect && (idx < 0 || idx >= map_rows) ? 0 : idx;
            const char * k_row = K + row*nbk2 + i_stream*nbk3;
            if constexpr (TYPE_K == GGML_TYPE_F16) {
                lo = ((const half2 *) k_row)[2*c4 + 0];
                hi = ((const half2 *) k_row)[2*c4 + 1];
            } else {
                float4 v;
                if constexpr (TYPE_K == GGML_TYPE_F32) {
                    v = ((const float4 *) k_row)[c4];
                } else {
                    constexpr dequantize_V_t dequantize_k = get_dequantize_V<TYPE_K, float, 4>();
                    dequantize_k(k_row, &v, c4 * 4);
                }
                lo = make_half2(v.x, v.y);
                hi = make_half2(v.z, v.w);
            }
        }

        k_shared[r][2*c4 + 0] = lo;
        k_shared[r][2*c4 + 1] = hi;
    }

    // phase 2 - stage the weights of every head, tokens past n_batch are zero

    if (tid < N_HEAD * TOKENS_PER_BLOCK) {
        const int h = tid / TOKENS_PER_BLOCK;
        const int r = tid % TOKENS_PER_BLOCK;
        w_shared[h][r] = start_batch + r < n_batch ?
            ((const float *) ((const char *) W + (start_batch + r)*nbw1 + i_stream*nbw3))[h] : 0.0f;
    }

    const int kl = tid % KEY_LANES;
    const int tl = tid / KEY_LANES;

    float qk[N_HEAD][KEYS_PER_THREAD] = { { 0.0f } };

#pragma unroll
    for (int h0 = 0; h0 < N_HEAD; h0 += HEADS_PER_PASS) {
        // the previous pass is fully consumed before its queries are replaced
        if (h0 > 0) {
            __syncthreads();
        }

        // phase 3 - stage the queries of the heads of this pass, tokens past n_batch are zero

#pragma unroll
        for (int i = tid; i < HEADS_PER_PASS * TOKENS_PER_BLOCK * (N_EMBD / 4); i += THREADS_PER_BLOCK) {
            const int h  = i / (TOKENS_PER_BLOCK * (N_EMBD / 4));
            const int r  = i / (N_EMBD / 4) % TOKENS_PER_BLOCK;
            const int c4 = i % (N_EMBD / 4);

            float4 v = make_float4(0.0f, 0.0f, 0.0f, 0.0f);
            if (start_batch + r < n_batch) {
                v = *(const float4 *) ((const char *) Q + (h0 + h)*nbq1 + (start_batch + r)*nbq2 + i_stream*nbq3 + c4*sizeof(float4));
            }

            q_shared[h][r][2*c4 + 0] = make_float2(v.x, v.y);
            q_shared[h][r][2*c4 + 1] = make_float2(v.z, v.w);
        }

        __syncthreads();

        // phase 4 - float products of the widened keys for the heads of this pass

#pragma unroll 8
        for (int c = 0; c < N_EMBD_H2; ++c) {
            float2 k_val[KEYS_PER_THREAD];
#pragma unroll
            for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                k_val[j] = __half22float2(k_shared[kl + j*KEY_LANES][c]);
            }
#pragma unroll
            for (int h = 0; h < HEADS_PER_PASS; ++h) {
                const float2 q_val = q_shared[h][tl][c];
#pragma unroll
                for (int j = 0; j < KEYS_PER_THREAD; ++j) {
                    qk[h0 + h][j] = fmaf(k_val[j].x, q_val.x, qk[h0 + h][j]);
                    qk[h0 + h][j] = fmaf(k_val[j].y, q_val.y, qk[h0 + h][j]);
                }
            }
        }
    }

    // phase 5 - ReLU, weight, add the mask and write, consecutive threads write consecutive keys

    float score[KEYS_PER_THREAD] = { 0.0f };

#pragma unroll
    for (int h = 0; h < N_HEAD; ++h) {
#pragma unroll
        for (int j = 0; j < KEYS_PER_THREAD; ++j) {
            score[j] += fmaxf(qk[h][j], 0.0f) * w_shared[h][tl];
        }
    }

    const int i_batch = start_batch + tl;
    if (i_batch >= n_batch) {
        return;
    }

    const half * m_base = indirect ? nullptr : (const half *) ((const char *) M + i_batch*nbm1 + (i_stream%nem3)*nbm3);
    float * dst_base = (float *) ((char *) dst + i_batch*nb1 + i_stream*nb3);

#pragma unroll
    for (int j = 0; j < KEYS_PER_THREAD; ++j) {
        const int i_kv = start_kv + kl + j*KEY_LANES;
        if (i_kv < n_kv) {
            const int p = pool_offset + i_kv;
            const float mask = indirect ? (p >= visible[i_batch].x && p < visible[i_batch].y ? 0.0f : -INFINITY) : __half2float(m_base[i_kv]);
            dst_base[i_kv] = score[j] + mask;
        }
    }
}

#ifdef GGML_CUDA_QSA_SELECTOR
namespace {

constexpr int qsa_queries = 64;
constexpr int qsa_pools   = 1024;
constexpr int qsa_top    = 512;
constexpr int qsa_block  = 256;

// Match the radix selector's float-bit ordering and lower-column threshold tie break.
static __device__ uint64_t qsa_rank(float score, uint32_t column) {
    const uint32_t bits = __float_as_uint(score);
    const uint32_t ordered = bits ^ ((uint32_t) (-(int32_t) (bits >> 31)) | 0x80000000U);
    return uint64_t(ordered) << 32 | ~column;
}

static __global__ void qsa_merge(const float * scores, uint64_t * best, int offset, int width, int stride) {
    constexpr int items = (qsa_pools + qsa_top)/qsa_block;
    using sort = cub::BlockRadixSort<uint64_t, qsa_block, items>;
    __shared__ typename sort::TempStorage storage;
    auto * row_best = best + blockIdx.x*qsa_top;
    const auto * row_score = scores + blockIdx.x*stride;
    uint64_t keys[items];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int col = threadIdx.x + i*qsa_block;
        keys[i] = col < qsa_top ? (offset == 0 ? 0 : row_best[col]) :
            col - qsa_top < width ? qsa_rank(row_score[col - qsa_top], offset + col - qsa_top) : 0;
    }
    sort(storage).SortDescendingBlockedToStriped(keys);
#pragma unroll
    for (int i = 0; i < qsa_top/qsa_block; ++i) {
        row_best[threadIdx.x + i*qsa_block] = keys[i];
    }
}

static __global__ void qsa_selected_cells(
        const float * scores, const int32_t * picks, const uint64_t * best,
        const int32_t * members, const int32_t * tail, const int2 * visible, int32_t * dst,
        int n_pool, int n_pick, int n_cell, int stride) {
    constexpr int items = (4*qsa_top + 3 + qsa_block - 1)/qsa_block;
    using sort = cub::BlockRadixSort<int32_t, qsa_block, items>;
    __shared__ typename sort::TempStorage storage;
    __shared__ int32_t sorted[items*qsa_block];
    int32_t rows[items];
    const int2 span = visible[blockIdx.x];
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = threadIdx.x + i*qsa_block;
        int row = INT_MAX;
        if (slot < 4*n_pick) {
            const int p = picks ? picks[blockIdx.x*n_pick + slot/4] : int(~uint32_t(best[blockIdx.x*qsa_top + slot/4]));
            if (p >= span.x && p < span.y && p < n_pool) {
                const uint64_t key = best ? best[blockIdx.x*qsa_top + slot/4] : 0;
                const bool live = picks ? scores[blockIdx.x*n_pool + p] > -INFINITY :
                    key >= qsa_rank(-FLT_MAX, UINT32_MAX) && key <= qsa_rank(INFINITY, 0);
                if (live) {
                    row = members[4*p + slot%4];
                }
            }
        } else if (slot < 4*n_pick + 3) {
            row = tail[3*blockIdx.x + slot - 4*n_pick];
        }
        rows[i] = row >= 0 && row < n_cell ? row : INT_MAX;
    }
    // Dense attention visits physical cells in ascending order and counts each cell once.
    sort(storage).SortBlockedToStriped(rows);
#pragma unroll
    for (int i = 0; i < items; ++i) {
        sorted[threadIdx.x + i*qsa_block] = rows[i];
    }
    __syncthreads();
#pragma unroll
    for (int i = 0; i < items; ++i) {
        const int slot = threadIdx.x + i*qsa_block;
        if (slot < stride) {
            const int row = rows[i];
            dst[blockIdx.x*stride + slot] = row == INT_MAX || (slot > 0 && sorted[slot - 1] == row) ? -1 : row;
        }
    }
}

// Tensor-core scoring path for large query batches. Scores come from an
// FP16 GEMM (cuBLAS) instead of the vector tile kernel; merging and cell
// expansion reuse the exact kernels above. FP16 rounding of Q and of the
// dequantized pooled keys can flip near-tie selections relative to the
// FP32 path; measured agreement is reported in q3.11/q3.12 notes. Any
// failure before the selected-cells kernel falls back to the legacy path.
__global__ void qsa_dequant_pooled(const char * k, const int32_t * map, size_t k_nb1, half * out, int n_pool) {
    const int p = blockIdx.x;
    if (p >= n_pool) return;
    const int d = threadIdx.x; // 0..127
    const auto * row = reinterpret_cast<const block_q4_0 *>(k + size_t(map[p])*k_nb1);
    const block_q4_0 & b = row[d/32];
    const int i = d % 32;
    // ggml Q4_0 packs interleaved halves: byte j holds elements j and j+16.
    const uint8_t nib = (b.qs[i % 16] >> ((i / 16) * 4)) & 0xF;
    out[size_t(p)*128 + d] = __float2half(__half2float(b.d) * (int(nib) - 8));
}

__global__ void qsa_convert_q(const float * q, size_t q_nb1, size_t q_nb2, half * out, int row0, int count) {
    const int64_t idx = size_t(blockIdx.x)*blockDim.x + threadIdx.x;
    const int64_t total = int64_t(count)*4*128;
    if (idx >= total) return;
    const int d = int(idx % 128);
    const int qq = int(idx / 128);
    const char * src = reinterpret_cast<const char *>(q) + size_t(row0 + qq/4)*q_nb2 + size_t(qq % 4)*q_nb1 + d*4;
    out[idx] = __float2half(*reinterpret_cast<const float *>(src));
}

// Fused epilogue + hierarchical merge: one block per query row loops over
// all pool tiles, computing scores from the GEMM output on the fly and
// keeping the running top-512 in registers. One launch per query block
// instead of one per (block x pool tile).
__global__ void qsa_merge_fused(const float * c2, const float * w, size_t w_nb1, const int2 * visible,
        uint64_t * best, int n_pool) {
    constexpr int items = (qsa_pools + qsa_top)/qsa_block;
    using sort = cub::BlockRadixSort<uint64_t, qsa_block, items>;
    __shared__ typename sort::TempStorage storage;
    const int q = blockIdx.x;
    const int t = threadIdx.x;
    const int2 span = visible[q];
    const float * wrow = reinterpret_cast<const float *>(reinterpret_cast<const char *>(w) + size_t(q)*w_nb1);
    uint64_t mybest[2] = {0, 0};
    uint64_t keys[items];
    for (int offset = 0; offset < n_pool; offset += qsa_pools) {
        const int width = (n_pool - offset < qsa_pools) ? (n_pool - offset) : qsa_pools;
        keys[0] = mybest[0];
        keys[1] = mybest[1];
#pragma unroll
        for (int i = 2; i < items; ++i) {
            const int col = t + i*qsa_block - qsa_top;
            uint64_t key = 0;
            if (col < width) {
                const int p = offset + col;
                float s = 0.0f;
#pragma unroll
                for (int h = 0; h < 4; ++h) {
                    const float v = c2[size_t(p) + size_t(q*4 + h)*n_pool];
                    s += (v > 0.0f ? v : 0.0f) * wrow[h];
                }
                s += (p >= span.x && p < span.y ? 0.0f : -INFINITY);
                key = qsa_rank(s, (uint32_t) p);
            }
            keys[i] = key;
        }
        sort(storage).SortDescendingBlockedToStriped(keys);
        mybest[0] = keys[0];
        mybest[1] = keys[1];
        __syncthreads();
    }
    uint64_t * row_best = best + size_t(q)*qsa_top;
    row_best[t] = mybest[0];
    if (t + qsa_block < qsa_top) {
        row_best[t + qsa_block] = mybest[1];
    }
}

// Verified threshold top-512: sample-guided threshold, single-scan warp
// compaction into a bounded candidate buffer, exact candidate sort by
// rank64. Verification: collected count in [512, CAP] (or == visible)
// implies the threshold is at or below the true 512th score, so the
// candidate top-512 equals the global top-512. Failures set flags[row]=1
// and the caller re-runs the fused merge for the slab. The predictor
// affects performance only, never correctness.
constexpr int qsa_thresh_cap = 4096;

__device__ __forceinline__ float qsa_score_at(const float * c2, const float * wrow, int q, int p, int n_pool) {
    float s = 0.0f;
#pragma unroll
    for (int h = 0; h < 4; ++h) {
        const float v = c2[size_t(p) + size_t(q*4 + h)*n_pool];
        s += (v > 0.0f ? v : 0.0f) * wrow[h];
    }
    return s;
}

__global__ void qsa_thresh_topk(const float * c2, const float * w, size_t w_nb1, const int2 * visible,
        uint64_t * best, uint64_t * cand, int32_t * flags, int n_pool) {
    using sort4k = cub::BlockRadixSort<uint64_t, qsa_block, 16>;
    using sortcap = cub::BlockRadixSort<uint64_t, qsa_block, qsa_thresh_cap/qsa_block>;
    union SharedU {
        typename sort4k::TempStorage s4;
        uint64_t sample[4096];
        typename sortcap::TempStorage sc;
    };
    __shared__ SharedU shu;
    __shared__ int shared_count;
    __shared__ int shared_over;
    __shared__ int shared_ok;
    const int q = blockIdx.x;
    const int t = threadIdx.x;
    const int2 span = visible[q];
    const int vis = span.y - span.x;
    uint64_t * row_best = best + size_t(q)*qsa_top;
    if (vis <= 0) {
        row_best[t] = 0;
        if (t + qsa_block < qsa_top) row_best[t + qsa_block] = 0;
        if (t == 0) flags[q] = 0;
        return;
    }
    const float * wrow = reinterpret_cast<const float *>(reinterpret_cast<const char *>(w) + size_t(q)*w_nb1);
    const int nsamp = vis < 4096 ? vis : 4096;
    uint64_t skeys[16];
#pragma unroll
    for (int i = 0; i < 16; ++i) {
        const int idx = t + i*qsa_block;
        uint64_t key = 0;
        if (idx < nsamp) {
            const int col = span.x + int(int64_t(idx)*vis/nsamp);
            key = qsa_rank(qsa_score_at(c2, wrow, q, col, n_pool), (uint32_t) col);
        }
        skeys[i] = key;
    }
    sort4k(shu.s4).SortDescendingBlockedToStriped(skeys);
#pragma unroll
    for (int i = 0; i < 16; ++i) shu.sample[t + i*qsa_block] = skeys[i];
    __syncthreads();
    if (t == 0) {
        int k = int(int64_t(1024)*nsamp/vis);
        k = k < 1 ? 1 : (k > nsamp - 1 ? nsamp - 1 : k);
        const uint32_t obits = uint32_t(shu.sample[k] >> 32);
        const uint32_t fbits = (obits & 0x80000000U) ? (obits ^ 0x80000000U) : ~obits;
        // stash threshold score bits in shared_over-adjacent slot via shared_ok trick:
        shared_ok = int(fbits);
        shared_count = 0;
        shared_over = 0;
    }
    __syncthreads();
    const float tv = __int_as_float(shared_ok);
    uint64_t * mycand = cand + size_t(q)*qsa_thresh_cap;
    for (int base = span.x; base < span.y; base += qsa_block) {
        const int col = base + t;
        const float s = col < span.y ? qsa_score_at(c2, wrow, q, col, n_pool) : -INFINITY;
        const bool pred = col < span.y && s >= tv;
        const unsigned mask = __ballot_sync(0xffffffffu, pred);
        const int lane = t & 31;
        const int pop = __popc(mask);
        if (pop) {
            __shared__ int warp_base[qsa_block/32];
            if (lane == 0) warp_base[t >> 5] = atomicAdd(&shared_count, pop);
            __syncwarp();
            const int pos = warp_base[t >> 5] + __popc(mask & ((1u << lane) - 1u));
            if (pred) {
                if (pos < qsa_thresh_cap) mycand[pos] = qsa_rank(s, (uint32_t) col);
                else shared_over = 1;
            }
        }
    }
    __syncthreads();
    if (t == 0) {
        shared_ok = (!shared_over && (shared_count >= qsa_top || shared_count == vis)) ? 1 : 0;
        flags[q] = shared_ok ? 0 : 1;
    }
    __syncthreads();
    if (!shared_ok) {
        row_best[t] = 0;
        if (t + qsa_block < qsa_top) row_best[t + qsa_block] = 0;
        return;
    }
    uint64_t keys[qsa_thresh_cap/qsa_block];
    const int cnt = shared_count < qsa_thresh_cap ? shared_count : qsa_thresh_cap;
#pragma unroll
    for (int i = 0; i < qsa_thresh_cap/qsa_block; ++i) {
        const int idx = t + i*qsa_block;
        keys[i] = idx < cnt ? mycand[idx] : 0;
    }
    sortcap(shu.sc).SortDescendingBlockedToStriped(keys);
    row_best[t] = keys[0];
    if (t + qsa_block < qsa_top) row_best[t + qsa_block] = keys[1];
}

static bool lightning_indexer_compact_tc(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * w = dst->src[2];
    const auto * visible = static_cast<const int2 *>(dst->src[3]->data);
    const auto * map     = static_cast<const int32_t *>(dst->src[4]->data);
    const auto * members = static_cast<const int32_t *>(dst->src[5]->data);
    const auto * tail    = static_cast<const int32_t *>(dst->src[6]->data);
    const int n_pool = dst->src[4]->ne[0];
    const int n_pick = std::min(n_pool, qsa_top);
    const int n_cell = ggml_get_op_params_i32(dst, 0);
    const int n_batch = q->ne[2];
    const int stride = dst->ne[0];
    const int QB = 128;
    const auto stream = ctx.stream();

    ggml_cuda_pool_alloc<half> kf(ctx.pool(), int64_t(n_pool)*128);
    qsa_dequant_pooled<<<n_pool, 128, 0, stream>>>((const char *) k->data, map, k->nb[1], kf.get(), n_pool);

    ggml_cuda_pool_alloc<half> qf(ctx.pool(), int64_t(QB)*4*128);
    ggml_cuda_pool_alloc<float> c2(ctx.pool(), int64_t(QB)*4*n_pool);
    ggml_cuda_pool_alloc<uint64_t> best(ctx.pool(), int64_t(QB)*qsa_top);
    static const bool thresh_on = [] {
        const char * e = std::getenv("BEL_QSA_THRESH_TOPK");
        return !e || std::strcmp(e, "0") != 0;
    }();
    ggml_cuda_pool_alloc<uint64_t> cand(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> tflags(ctx.pool());
    if (thresh_on) {
        cand.alloc(int64_t(QB)*qsa_thresh_cap);
        tflags.alloc(QB);
    }

    cublasHandle_t hc = ctx.cublas_handle();
    CUBLAS_CHECK(cublasSetStream(hc, stream));
    const float alpha = 1.0f, beta = 0.0f;
    for (int row0 = 0; row0 < n_batch; row0 += QB) {
        const int count = std::min(QB, n_batch - row0);
        const int64_t qtotal = int64_t(count)*4*128;
        qsa_convert_q<<<(unsigned int)((qtotal + 255)/256), 256, 0, stream>>>(
            (const float *) q->data, q->nb[1], q->nb[2], qf.get(), row0, count);
        // C2 col-major [n_pool, count*4]: C(p,qq) = sum_d Kdeq[p,d] * Q[qq,d]
        const cublasStatus_t st = cublasGemmEx(hc, CUBLAS_OP_T, CUBLAS_OP_N, n_pool, count*4, 128, &alpha,
                kf.get(), CUDA_R_16F, 128, qf.get(), CUDA_R_16F, 128, &beta, c2.get(), CUDA_R_32F, n_pool,
                CUBLAS_COMPUTE_32F, CUBLAS_GEMM_DEFAULT);
        if (st != CUBLAS_STATUS_SUCCESS) {
            cudaGetLastError();
            return false;
        }
        bool need_merge = !thresh_on;
        if (thresh_on) {
            qsa_thresh_topk<<<count, qsa_block, 0, stream>>>(
                c2.get(), (const float *) w->data, w->nb[1], visible + row0, best.get(),
                cand.get(), tflags.get(), n_pool);
            static thread_local int32_t flags_h[128];
            CUDA_CHECK(cudaMemcpyAsync(flags_h, tflags.get(), count*sizeof(int32_t),
                    cudaMemcpyDeviceToHost, stream));
            CUDA_CHECK(cudaStreamSynchronize(stream));
            need_merge = false;
            for (int i = 0; i < count; ++i) need_merge = need_merge || flags_h[i] != 0;
        }
        if (need_merge) {
            qsa_merge_fused<<<count, qsa_block, 0, stream>>>(
                c2.get(), (const float *) w->data, w->nb[1], visible + row0, best.get(), n_pool);
        }
        qsa_selected_cells<<<count, qsa_block, 0, stream>>>(c2.get(), nullptr, best.get(), members,
            tail + 3*row0, visible + row0, static_cast<int32_t *>(dst->data) + int64_t(row0)*stride,
            n_pool, n_pick, n_cell, stride);
    }
    return true;
}

static void lightning_indexer_compact(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
    const auto * q = dst->src[0];
    const auto * k = dst->src[1];
    const auto * w = dst->src[2];
    const auto * visible = static_cast<const int2 *>(dst->src[3]->data);
    const auto * map     = static_cast<const int32_t *>(dst->src[4]->data);
    const auto * members = static_cast<const int32_t *>(dst->src[5]->data);
    const auto * tail    = static_cast<const int32_t *>(dst->src[6]->data);
    const int n_pool = dst->src[4]->ne[0];
    const int n_pick = std::min(n_pool, qsa_top);
    const int n_cell = ggml_get_op_params_i32(dst, 0);
    const int n_batch = q->ne[2];
    const int stride = dst->ne[0];
    if (n_batch >= 256 && n_pool >= 4096 && k->type == GGML_TYPE_Q4_0) {
        try {
            if (lightning_indexer_compact_tc(ctx, dst)) {
                return;
            }
        } catch (const std::bad_alloc &) {
            // fall through to the legacy path with smaller workspace
        }
    }
    const int batch_tile = std::min(n_batch, qsa_queries);
    const auto stream = ctx.stream();
    ggml_cuda_pool_alloc<float> scores(ctx.pool(), batch_tile*std::min(n_pool, qsa_pools));
    ggml_cuda_pool_alloc<uint64_t> best(ctx.pool());
    ggml_cuda_pool_alloc<int32_t> picks(ctx.pool());

    const bool short_reference = n_pool <= qsa_pools && n_batch <= qsa_queries;
    if (short_reference) {
        picks.alloc(batch_tile*n_pick);
    } else {
        best.alloc(batch_tile*qsa_top);
    }
    for (int row = 0; row < n_batch; row += batch_tile) {
        const int count = std::min(batch_tile, n_batch - row);
        const auto * q_data = reinterpret_cast<const float *>(static_cast<const char *>(q->data) + row*q->nb[2]);
        const auto * w_data = reinterpret_cast<const float *>(static_cast<const char *>(w->data) + row*w->nb[1]);
        for (int pool = 0; pool < n_pool; pool += qsa_pools) {
            const int width = std::min(qsa_pools, n_pool - pool);
            const dim3 block(ggml_cuda_info().devices[ctx.device].warp_size, 8);
            const int n_blocks = (width + 63)/64;
            const int q_rows = n_batch < LIGHTNING_INDEXER_TILE_TOKENS ? count : (count + LIGHTNING_INDEXER_TILE_TOKENS - 1)/LIGHTNING_INDEXER_TILE_TOKENS;
            const auto kernel = n_batch < LIGHTNING_INDEXER_TILE_TOKENS ?
                lightning_indexer_kernel_vec<8, 64, 128, 4, GGML_TYPE_Q4_0, true> :
                lightning_indexer_kernel_tile<8, 64, 128, 4, GGML_TYPE_Q4_0, true>;
            kernel<<<dim3(n_blocks, q_rows), block, 0, stream>>>(q_data, static_cast<const char *>(k->data), w_data,
                nullptr, scores.get(), 1, count, width, width*sizeof(float), 0, 0,
                q->nb[1], q->nb[2], q->nb[3], k->nb[1], k->nb[1], 0,
                w->nb[1], w->nb[2], w->nb[3], 0, 0, 0, 1, map, visible + row, pool, k->ne[1]);
            if (!short_reference) {
                qsa_merge<<<count, qsa_block, 0, stream>>>(scores.get(), best.get(), pool, width, width);
            }
        }
        if (short_reference) {
            ggml_tensor score = {};
            score.type = GGML_TYPE_F32;
            score.data = scores.get();
            score.ne[0] = n_pool;
            score.ne[1] = count;
            score.ne[2] = score.ne[3] = 1;
            score.nb[0] = sizeof(float);
            score.nb[1] = n_pool*sizeof(float);
            score.nb[2] = score.nb[3] = count*score.nb[1];
            ggml_tensor top = {};
            top.type = GGML_TYPE_I32;
            top.ne[0] = n_pick;
            top.src[0] = &score;
            top.data = picks.get();
            ggml_cuda_op_top_k(ctx, &top);
        }
        qsa_selected_cells<<<count, qsa_block, 0, stream>>>(scores.get(), picks.get(), best.get(), members,
            tail + 3*row, visible + row, static_cast<int32_t *>(dst->data) + int64_t(row)*stride,
            n_pool, n_pick, n_cell, stride);
    }
}

} // namespace
#endif // GGML_CUDA_QSA_SELECTOR

#define LIGHTNING_INDEXER_CASE(lightning_indexer_kernel, n_embd, n_head, K, type_K)         \
    if (K->type == (type_K)) {                                                              \
        lightning_indexer_kernel<WARPS_PER_BLOCK, K_VECS_PER_BLOCK, n_embd, n_head, type_K> \
            <<<grid, block, 0, ctx.stream()>>>(                                             \
            q_d, k_d, w_d, m_d, dst_d,                                                      \
            n_stream, n_batch, n_kv,                                                        \
            nb1, nb2, nb3,                                                                  \
            nbq1, nbq2, nbq3,                                                               \
            nbk1, nbk2, nbk3,                                                               \
            nbw1, nbw2, nbw3,                                                               \
            nbm1, nbm2, nbm3,                                                               \
            nem3                                                                            \
        );                                                                                  \
    } else

void ggml_cuda_lightning_indexer(ggml_backend_cuda_context & ctx, ggml_tensor * dst) {
#ifdef GGML_CUDA_QSA_SELECTOR
    if (dst->type == GGML_TYPE_I32) {
        lightning_indexer_compact(ctx, dst);
        return;
    }
#endif
    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_ASSERT(dst->type == GGML_TYPE_F32);
    GGML_ASSERT(  q->type == GGML_TYPE_F32);
    GGML_ASSERT(  w->type == GGML_TYPE_F32);
    GGML_ASSERT(  m->type == GGML_TYPE_F16);

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    // input tensor rows must be contiguous
    GGML_ASSERT(nbq0 == ggml_type_size(q->type));
    GGML_ASSERT(nbk0 == ggml_type_size(k->type));
    GGML_ASSERT(nbw0 == ggml_type_size(w->type));
    GGML_ASSERT(nbm0 == ggml_type_size(m->type));

    // dst cannot be transposed or permuted
    GGML_ASSERT(nb0 == sizeof(float));
    GGML_ASSERT(nb0 <= nb1);
    GGML_ASSERT(nb1 <= nb2);
    GGML_ASSERT(nb2 <= nb3);

    const int n_embd   = q->ne[0];
    const int n_head   = q->ne[1];
    const int n_batch  = q->ne[2];
    const int n_stream = q->ne[3];
    const int n_kv     = k->ne[2];

    const float *   q_d = (const float *)   q->data;
    const char  *   k_d = (const char  *)   k->data;
    const float *   w_d = (const float *)   w->data;
    const half  *   m_d = (const half  *)   m->data;
    float       * dst_d = (      float *) dst->data;

    const int device = ggml_cuda_get_device();
    const int cc     = ggml_cuda_info().devices[device].cc;

    if (n_embd == 128 && n_head == 64) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 64, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 64, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 32) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 32, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 32, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 16) {
        if ((turing_mma_available(cc) || amd_mfma_available(cc) || amd_wmma_available(cc)) && k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_BF16) {
            constexpr int K_VECS_PER_BLOCK = 32;
            constexpr int WARPS_PER_BLOCK  = 4;

            dim3 block(ggml_cuda_info().devices[device].warp_size, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_mma, 128, 16, k, GGML_TYPE_Q8_0)
            GGML_ABORT("fatal error");
        } else {
            // use vector kernel
            constexpr int K_VECS_PER_WARP = 8;
            constexpr int WARPS_PER_BLOCK = 8;
            constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

            dim3 block(32, WARPS_PER_BLOCK);
            int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
            dim3 grid(num_kv_blocks, n_batch, n_stream);

            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q4_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q5_1)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_Q8_0)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_BF16)
            LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 16, k, GGML_TYPE_F32)
            GGML_ABORT("fatal error");
        }
    } else if (n_embd == 128 && n_head == 4 && n_batch >= LIGHTNING_INDEXER_TILE_TOKENS) {
        // too few heads for a wmma tile, the tile kernel shares the keys across the tokens
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = 64;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        int num_batch_blocks = (n_batch + LIGHTNING_INDEXER_TILE_TOKENS - 1) / LIGHTNING_INDEXER_TILE_TOKENS;
        dim3 grid(num_kv_blocks, num_batch_blocks, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_tile, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else if (n_embd == 128 && n_head == 4) {
        // a batch smaller than a token tile, use vector kernel
        constexpr int K_VECS_PER_WARP = 8;
        constexpr int WARPS_PER_BLOCK = 8;
        constexpr int K_VECS_PER_BLOCK = K_VECS_PER_WARP * WARPS_PER_BLOCK;

        dim3 block(32, WARPS_PER_BLOCK);
        int num_kv_blocks = (n_kv + (K_VECS_PER_BLOCK) - 1) / (K_VECS_PER_BLOCK);
        dim3 grid(num_kv_blocks, n_batch, n_stream);

        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q4_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q5_1)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_Q8_0)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_BF16)
        LIGHTNING_INDEXER_CASE(lightning_indexer_kernel_vec, 128, 4, k, GGML_TYPE_F32)
        GGML_ABORT("fatal error");
    } else {
        GGML_ABORT("fatal error");
    }
}

bool ggml_cuda_lightning_indexer_supported(int device, const ggml_tensor * dst) {
    if (dst->type == GGML_TYPE_I32) {
#ifdef GGML_CUDA_QSA_SELECTOR
        const auto * q = dst->src[0];
        const auto * k = dst->src[1];
        const auto & info = ggml_cuda_info().devices[device];
        const int64_t pools = dst->src[4]->ne[0];
        // The legacy few-row bitonic path can pick different ties on a larger GPU.
        if (pools > qsa_top && pools <= qsa_pools && q->ne[2] > qsa_queries && q->ne[2] <= info.nsm) {
            return false;
        }
        return (info.cc == GGML_CUDA_CC_AMPERE_GA10X || info.cc == GGML_CUDA_CC_VOLTA) &&
            q->type == GGML_TYPE_F32 && q->ne[0] == 128 && q->ne[1] == 4 && q->ne[3] == 1 &&
            q->nb[0] == sizeof(float) && q->nb[1] % 16 == 0 && q->nb[2] % 16 == 0 &&
            k->type == GGML_TYPE_Q4_0 && k->ne[0] == 128;
#else
        return false;
#endif
    }
    GGML_UNUSED(device);

    const ggml_tensor * q = dst->src[0];
    const ggml_tensor * k = dst->src[1];
    const ggml_tensor * w = dst->src[2]; // weights
    const ggml_tensor * m = dst->src[3]; // mask

    GGML_TENSOR_LOCALS(int64_t, neq,  q, ne)
    GGML_TENSOR_LOCALS(size_t,  nbq,  q, nb)
    GGML_TENSOR_LOCALS(int64_t, nek,  k, ne)
    GGML_TENSOR_LOCALS(size_t,  nbk,  k, nb)
    GGML_TENSOR_LOCALS(int64_t, new,  w, ne)
    GGML_TENSOR_LOCALS(size_t,  nbw,  w, nb)
    GGML_TENSOR_LOCALS(int64_t, nem,  m, ne)
    GGML_TENSOR_LOCALS(size_t,  nbm,  m, nb)
    GGML_TENSOR_LOCALS(int64_t, ne, dst, ne)
    GGML_TENSOR_LOCALS(size_t,  nb, dst, nb)

    if (neq0 != 128) {
        return false;
    }

    if (neq1 != 64 && neq1 != 32 && neq1 != 16 && neq1 != 4) {
        return false;
    }

    // alignment checks
    for (const ggml_tensor * t : {q, k}) {
        if (ggml_is_quantized(t->type)) {
            continue;
        }
        for (size_t i = 1; i < GGML_MAX_DIMS; ++i) {
            if (t->nb[i] % 16 != 0) {
                return false;
            }
        }
    }

    switch(k->type) {
        case GGML_TYPE_F32:
        case GGML_TYPE_BF16:
        case GGML_TYPE_F16:
        case GGML_TYPE_Q8_0:
        case GGML_TYPE_Q5_1:
        case GGML_TYPE_Q5_0:
        case GGML_TYPE_Q4_1:
        case GGML_TYPE_Q4_0:
            return true;
        default:
            return false;
    }
}
