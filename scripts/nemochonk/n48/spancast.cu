// Independent SM86 research implementation of Su and Huang, arXiv:2612.05048. See docs/spancast.md.
#include "unicode.h"
#include "llama.h"
#include "llama-moe-cache.h"
#include "ggml-cpu.h"
#include <chrono>
#include <random>
#include <set>
#include "nlohmann/json.hpp"
#include <cuda_runtime.h>
#include <cublas_v2.h>
#include <algorithm>
#include <climits>
#include <memory>
#include <cmath>
#include <fstream>
#include <iostream>
#include <map>
#include <stdexcept>
#include <vector>

namespace sc {
using json = nlohmann::json;
using ids = std::vector<int>;
using std::string;
constexpr int width = 768, vocab = 32768, max_prefix = 256, max_span = 16, max_branches = 4;

static void require(bool ok, const string & message) {
    if (!ok) throw std::runtime_error(message);
}

static void check(cudaError_t rc) {
    require(rc == cudaSuccess, cudaGetErrorString(rc));
}

struct tokenizer {
    std::map<string, int> tokens;
    std::map<std::pair<int, int>, std::pair<int, int>> merges;
    std::vector<string> bytes;

    explicit tokenizer(const string & path) : bytes(vocab) {
        std::ifstream file(path);
        const json data = json::parse(file);
        const auto & model = data.at("model");
        require(model.at("type") == "BPE" && data.at("pre_tokenizer").at("type") == "ByteLevel" &&
                !data.at("pre_tokenizer").at("add_prefix_space").get<bool>() && model.at("vocab").size() == vocab, "expected the 32K SpanCast byte BPE");
        for (auto & item : model.at("vocab").items()) {
            const int id = item.value().get<int>();
            require(id >= 0 && id < vocab && bytes[id].empty() && !item.key().empty(), "bad vocabulary ID");
            tokens[item.key()] = id;
            for (auto cp : unicode_cpts_from_utf8(item.key())) bytes[id] += char(unicode_cpt_to_byte(cp));
        }
        int rank = 0;
        for (const auto & pair : model.at("merges")) {
            string a = pair.at(0), b = pair.at(1);
            merges[{tokens.at(a), tokens.at(b)}] = {rank++, tokens.at(a + b)};
        }
    }

    ids encode(const string & text) const {
        ids result;
        const std::vector<string> patterns = { R"('s|'t|'re|'ve|'m|'ll|'d| ?\p{L}+| ?\p{N}+| ?[^\s\p{L}\p{N}]+|\s+(?!\S)|\s+)" };
        for (const auto & part : unicode_regex_split(text, patterns, false)) {
            ids row;
            for (unsigned char c : part) row.push_back(tokens.at(unicode_byte_to_utf8(c)));
            while (row.size() > 1) {
                int rank = INT_MAX, merged = -1;
                size_t at = 0;
                for (size_t i = 1; i < row.size(); ++i) {
                    auto it = merges.find({row[i-1], row[i]});
                    if (it != merges.end() && it->second.first < rank) {
                        rank = it->second.first;
                        merged = it->second.second;
                        at = i;
                    }
                }
                if (merged < 0) break;
                row[at-1] = merged;
                row.erase(row.begin() + at);
            }
            result.insert(result.end(), row.begin(), row.end());
        }
        return result;
    }

    string decode(const ids & seq) const {
        string result;
        for (int t : seq) result += bytes.at(t);
        return result;
    }
};

__device__ float warp_sum(float x) {
    for (int d = 16; d; d >>= 1) x += __shfl_xor_sync(0xffffffffu, x, d);
    return x;
}

__device__ float rms32(float x) {
    return x * rsqrtf(warp_sum(x*x) / 32 + 1e-6f);
}

__device__ float sigmoid(float x) {
    return 1 / (1 + expf(-x));
}

__global__ void norm(float * out, const float * x, const float * scale, int n) {
    const int base = blockIdx.x * n;
    float sum = 0;
    for (int i = threadIdx.x; i < n; i += 32) sum += x[base+i] * x[base+i];
    const float inv = rsqrtf(warp_sum(sum) / n + 1e-6f);
    for (int i = threadIdx.x; i < n; i += 32) out[base+i] = x[base+i] * inv * (scale ? scale[i] : 1);
}

__global__ void add(float * y, const float * x, const float * scale, int n, int period, float factor) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n) y[i] += factor * x[i] * (scale ? scale[i % period] : 1);
}

__global__ void gather(float * x, float * obs, const int * token, const float * emb, const float * mask, const float * horizon, int span) {
    const int t = blockIdx.x, id = token[t];
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const float v = id >= 0 ? emb[id*width+j] : 0;
        x[t*width+j] = id >= 0 ? v : mask[j] + horizon[(t%span)*width+j];
        if (obs) obs[t*width+j] = v;
    }
}

// One warp owns a group. Prefix chunks replay the previous 16 evidence rows from zero state.
__global__ void channel(float * z, float * last, const float * eb, const float * obs, const float * initial,
        const float * ma, const float * m1, const float * m2, const float * ms, const float * beta, int groups, int length) {
    const int g = blockIdx.x, lane = threadIdx.x;
    const int base = g*32 + lane, col = g*1024 + lane;
    const int start = initial ? blockIdx.y * length : blockIdx.y * 32;
    const int end = initial ? start + length : min(length, start + 32);
    float state = initial ? initial[base] : 0;
    for (int t = initial || start == 0 ? start : start - 16; t < end; ++t) {
        const float * row = eb + t*groups*33;
        const int off = t*groups*32 + base;
        float a = row[groups*32 + g] + beta[base];
        for (int k = 0; k < 32; ++k) a += __shfl_sync(0xffffffffu, state, k) * ma[col+k*32];
        a = sigmoid(a);
        const float v = rms32(a * state + (1-a) * (row[base] + (obs ? obs[off] : 0)));
        float u = 0, w = 0, r = 0;
        for (int k = 0; k < 32; ++k) {
            const float b = __shfl_sync(0xffffffffu, v, k);
            u += b * m1[col+k*32];
            w += b * m2[col+k*32];
            r += b * ms[col+k*32];
        }
        state = rms32(r + 0.5f * tanhf(u) * w);
        if (t >= start) z[off] = u * sigmoid(u) * w;
    }
    if (last && end == length) last[base] = state;
}

__global__ void cross(float * out, const float * z, const float * mix, const float * alpha, int groups) {
    const int g = blockIdx.x, j = threadIdx.x, base = blockIdx.y*groups*32;
    float sum = 0;
    for (int i = 0; i < groups; ++i) sum += z[base+i*32+j] * mix[g*groups+i];
    const int off = g*32+j;
    const float x = z[base+off];
    out[base+off] = x + alpha[off] * rms32(x*sum);
}

__global__ void phase(float * data, const float * phi, const float * scale, const float * freq, int stride, int pos, int length) {
    const int h = blockIdx.x, t = blockIdx.y, lane = threadIdx.x;
    const int j = h*64 + lane*2;
    float * pair = data + t*stride + j;
    float x = pair[0], y = pair[1];
    const float inv = rsqrtf(warp_sum(x*x+y*y) / 64 + 1e-6f);
    x *= inv * scale[j];
    y *= inv * scale[j+1];
    const float angle = (pos + t%length + 0.5f*tanhf(phi[t*stride+h])) * expf(fminf(2, fmaxf(-12, freq[h*32+lane])));
    float s, c;
    sincosf(angle, &s, &c);
    pair[0] = x*c - y*s;
    pair[1] = y*c + x*s;
}

// The initial softmax mass has a learned logit and a zero value. Never materialize a T x T score matrix.
__global__ void attend(float * out, const float * q, const float * tau, const float * bias, const float * gamma,
        const float * kv, const float * observed, const int * token, int q_stride, int kv_stride, int n, int span) {
    const int h = blockIdx.x, t = blockIdx.y, j = h*64 + threadIdx.x*2, d = gridDim.x*64;
    const int local = t % span, first = t - local;
    const float scale = expf(fminf(3, fmaxf(-2, gamma[h]))) / 8;
    const float x = q[t*q_stride+j], y = q[t*q_stride+j+1];
    float max_s = tau[t*q_stride+h] + bias[h], mass = 1, vx = 0, vy = 0;
    const int count = token ? n + local + 1 : t + 1;
    for (int i = 0; i < count; ++i) {
        if (i >= n && token[first+i-n] < 0) continue;
        const float * k = (i < n ? kv + i*kv_stride : observed + (first+i-n)*kv_stride) + j;
        const float score = scale * warp_sum(x*k[0] + y*k[1]);
        const float next = fmaxf(score, max_s);
        const float a = expf(max_s-next), b = expf(score-next);
        vx = a*vx + b*k[d];
        vy = a*vy + b*k[d+1];
        mass = a*mass + b;
        max_s = next;
    }
    out[t*d+j] = vx / mass;
    out[t*d+j+1] = vy / mass;
}

__global__ void fuse(float * x, const float * deep, const float * gs, const float * gd, const float * bias, int span) {
    const int t = blockIdx.x;
    for (int j = threadIdx.x; j < width; j += blockDim.x) {
        const int i = t*width+j, k = (t%span)*width+j;
        x[i] += sigmoid(gs[i] + gd[k] + bias[j]) * deep[k];
    }
}

__global__ void softmax(float * rows, int n, float scale) {
    float * row = rows + blockIdx.x * n;
    __shared__ float buf[256];
    int lane = threadIdx.x;
    float m = -INFINITY;
    for (int i = lane; i < n; i += 256) m = fmaxf(m, row[i]*scale);
    buf[lane] = m;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (lane < d) buf[lane] = fmaxf(buf[lane], buf[lane+d]);
        __syncthreads();
    }
    m = buf[0];
    __syncthreads();
    float sum = 0;
    for (int i = lane; i < n; i += 256) sum += (row[i] = expf(row[i]*scale-m));
    buf[lane] = sum;
    __syncthreads();
    for (int d = 128; d; d >>= 1) {
        if (lane < d) buf[lane] += buf[lane+d];
        __syncthreads();
    }
    for (int i = lane; i < n; i += 256) row[i] /= buf[0];
}

__global__ void pointer_mix(float * probs, const float * ptr, const float * gate, const int * prefix, int n) {
    const int t = blockIdx.x;
    const float g = sigmoid(gate[t]);
    float * row = probs + t*vocab;
    for (int i = threadIdx.x; i < vocab; i += blockDim.x) row[i] *= 1-g;
    __syncthreads();
    if (threadIdx.x == 0) {
        for (int i = 0; i < n; ++i) row[prefix[i]] += g * ptr[t*n+i];
    }
}

__global__ void add_bias(float * x, const float * bias) {
    for (int i = threadIdx.x; i < width; i += blockDim.x) x[blockIdx.x*width+i] += bias[i];
}

struct buffer {
    float * data = nullptr;
    explicit buffer(size_t size) { check(cudaMalloc(&data, size*sizeof(float))); }
    ~buffer() { cudaFree(data); }
    buffer(const buffer &) = delete;
    buffer & operator=(const buffer &) = delete;
};

struct model {
    static constexpr size_t parameters = 98581980, capacity = 32u << 20;
    buffer weights{parameters}, work{capacity};
    cublasHandle_t blas = nullptr;
    json tensors;
    size_t used = 0;
    int n = 0, span = 0;
    int * prefix = nullptr;
    float * memory = nullptr;
    float * boundary = nullptr;
    float * pointer_keys = nullptr;
    float * deep = nullptr;

    explicit model(const string & path) {
        std::ifstream file(path, std::ios::binary | std::ios::ate);
        const auto size = file.tellg();
        uint64_t len = 0;
        file.seekg(0);
        file.read((char *) &len, sizeof(len));
        require(file && len <= 65536 && size == std::streamoff(8+len+parameters*4), "incomplete or incompatible F32 safetensors");
        string header(len, ' ');
        file.read(header.data(), len);
        tensors = json::parse(header);
        require(tensors.at("__metadata__").at("architecture") == "spancast" && tensors.size() == 177, "unexpected draft architecture");
        std::vector<float> chunk(1 << 20);
        for (size_t off = 0; off < parameters; off += chunk.size()) {
            const size_t bytes = std::min(parameters-off, chunk.size()) * sizeof(float);
            require(bool(file.read((char *) chunk.data(), bytes)), "short weight read");
            check(cudaMemcpy(weights.data+off, chunk.data(), bytes, cudaMemcpyHostToDevice));
        }
        require(cublasCreate(&blas) == CUBLAS_STATUS_SUCCESS, "cuBLAS init failed");
    }

    ~model() { cublasDestroy(blas); }

    float * weight(const string & name, std::initializer_list<int> shape) const {
        const auto & tensor = tensors.at(name);
        size_t count = 1;
        for (int d : shape) count *= d;
        const auto & range = tensor.at("data_offsets");
        const auto off = range.at(0).get<uint64_t>();
        require(tensor.at("dtype") == "F32" && tensor.at("shape") == std::vector<int>(shape) && off % 4 == 0 &&
                off/4 <= parameters-count && range.at(1) == off+4*count, "bad draft tensor: " + name);
        return weights.data + off/4;
    }

    float * alloc(size_t count) {
        require(count <= capacity-used, "draft workspace exhausted");
        float * result = work.data + used;
        used += count;
        return result;
    }

    int * upload(const ids & seq) {
        int * out = reinterpret_cast<int *>(alloc(seq.size()));
        check(cudaMemcpy(out, seq.data(), seq.size()*sizeof(int), cudaMemcpyHostToDevice));
        return out;
    }

    float * normalized(const float * x, int rows, int cols, const string & key) {
        float * out = alloc(rows*cols);
        norm<<<rows, 32>>>(out, x, key.empty() ? nullptr : weight(key, {cols}), cols);
        return out;
    }

    float * project(const float * x, int rows, int in, int out, const string & key, const float * w = nullptr) {
        if (!w) w = weight(key, {out, in});
        float * y = alloc(rows*out);
        const float one = 1, zero = 0;
        require(cublasSgemm(blas, CUBLAS_OP_T, CUBLAS_OP_N, out, rows, in, &one, w, in, x, in, &zero, y, out) == CUBLAS_STATUS_SUCCESS, "projection failed: " + key);
        return y;
    }

    void accumulate(float * y, const float * x, int size, const float * scale = nullptr, float factor = 1) {
        add<<<(size+255)/256, 256>>>(y, x, scale, size, width, factor);
    }

    float * grouped(const string & block, const float * x, int rows, const float * obs, float * last) {
        const bool decoder = obs != nullptr;
        const int g = decoder ? 64 : 96;
        const string key = block + "chan.";
        const float * e = project(normalized(x, rows, width, key+"w_n"), rows, width, g*33, key+"w_eb.weight");
        float * z = alloc(rows*g*32);
        const auto * evidence = obs ? project(obs, rows, width, g*32, key+"w_obs_in.weight") : nullptr;
        channel<<<dim3(g, decoder ? rows/span : (rows+31)/32), 32>>>(z, last, e, evidence, decoder ? boundary : nullptr,
                weight(key+"ma", {g,32,32}), weight(key+"m1", {g,32,32}), weight(key+"m2", {g,32,32}), weight(key+"ms", {g,32,32}),
                weight(key+"beta", {g,32}), g, decoder ? span : rows);
        float * mixed = alloc(rows*g*32);
        cross<<<dim3(g, rows), 32>>>(mixed, z, weight(key+"c_mix", {g,g}), weight(key+"alpha_mix", {g,32}), g);
        return project(mixed, rows, g*32, width, key+"w_out.weight");
    }

    void rotate(float * x, const float * phi, const string & key, const string & freq, int h, int rows, int stride, int base) {
        phase<<<dim3(h, rows), 32>>>(x, phi, weight(key, {h,64}), weight(freq+"log_freq", {h,32}), stride, base, base ? span : rows);
    }

    void encode(const ids & tokens) {
        require(!tokens.empty() && tokens.size() <= max_prefix, "bad prefix length");
        for (int t : tokens) require(t >= 0 && t < vocab, "bad prefix token");
        n = int(tokens.size());
        used = 0;
        prefix = upload(tokens);
        float * x = alloc(n*width);
        gather<<<n,256>>>(x, nullptr, prefix, weight("emb.weight", {vocab,width}), nullptr, nullptr, n);
        float * last = alloc(3072);
        float * mix[2];
        float * coeff[2];
        const string mem = "mem_compiler.";
        for (int i = 0; i < 2; ++i) {
            mix[i] = alloc(n*width);
            check(cudaMemset(mix[i], 0, n*width*sizeof(float)));
            coeff[i] = alloc(6);
            check(cudaMemcpy(coeff[i], weight(mem+(i ? "mix_ctx" : "mix_lex"), {6}), 6*sizeof(float), cudaMemcpyDeviceToDevice));
            softmax<<<1,256>>>(coeff[i], 6, 1);
        }
        for (int l = 0; l < 6; ++l) {
            const size_t mark = used;
            const string b = "blocks." + std::to_string(l) + ".";
            accumulate(x, grouped(b, x, n, nullptr, last), n*width);
            const int stride = 3*width+24;
            float * qkv = project(normalized(x, n, width, b+"w_n2"), n, width, stride, b+"w_qkv_pt.weight");
            const float * phi = qkv+3*width;
            rotate(qkv, phi, b+"q_norm_w", b, 12, n, stride, 0);
            rotate(qkv+width, phi, b+"k_norm_w", b, 12, n, stride, 0);
            float * o = alloc(n*width);
            attend<<<dim3(12,n),32>>>(o, qkv, phi+12, weight(b+"tau_bias", {12}), weight(b+"log_gamma", {12}),
                    qkv+width, nullptr, nullptr, stride, stride, n, n);
            accumulate(x, project(o, n, width, width, b+"w_o.weight"), n*width);
            for (int i = 0; i < 2; ++i) add<<<n*3,256>>>(mix[i], x, coeff[i]+l, n*width, 1, 1);
            used = mark;
        }
        pointer_keys = project(normalized(x, n, width, "norm.weight"), n, width, width, "pk.weight");
        memory = project(normalized(mix[0], n, width, mem+"w_nlex"), n, width, 2064, mem+"lex_to_kvp.weight");
        accumulate(memory, project(normalized(mix[1], n, width, mem+"w_nctx"), n, width, 2064, mem+"ctx_to_kvp.weight"), n*2064);
        rotate(memory, memory+2048, mem+"k_norm_w", mem, 16, n, 2064, 0);
        const float * bridge = project(normalized(last, 1, 3072, mem+"w_nbnd"), 1, 3072, 2048, mem+"bnd_to_solv.weight");
        boundary = normalized(bridge, 64, 32, "");
    }

    float * solve(const ids & slots, bool initial) {
        const int rows = int(slots.size()), size = rows*width;
        require(rows > 0 && rows <= max_branches*span && rows % span == 0, "bad branch dimensions");
        const int * token = upload(slots);
        float * raw = alloc(size), * obs = alloc(size);
        gather<<<rows,256>>>(raw, obs, token, weight("emb.weight", {vocab,width}), weight("mask", {width}), weight("horizon_emb", {33,width}), span);
        float * x = project(normalized(raw, rows, width, "head_in.0.weight"), rows, width, width, "head_in.1.weight");
        if (!initial) {
            const string f = "deep_fusion.";
            float * dp = project(deep, span, width, width, f+"deep_proj.weight");
            float * gs = project(normalized(x, rows, width, f+"norm_s.weight"), rows, width, width, f+"gate_s.weight");
            float * gd = project(normalized(deep, span, width, f+"norm_d.weight"), span, width, width, f+"gate_d.weight");
            fuse<<<rows,256>>>(x, dp, gs, gd, weight(f+"gate_d.bias", {width}), span);
        }
        const string mem = "mem_compiler.";
        for (int r = 0; r < (initial ? 4 : 2); ++r) {
            const auto mark = used;
            const string b = r%2 ? "extra_solvers.0." : "solver.";
            auto wave = [&](const string & name) { return weight(b+name, {5,width}) + r*width; };
            float * input = alloc(size);
            check(cudaMemcpyAsync(input, x, size*sizeof(float), cudaMemcpyDeviceToDevice));
            add_bias<<<rows,256>>>(input, wave("wave_emb"));
            accumulate(x, grouped(b, input, rows, obs, nullptr), size, wave("wave_scale_c"));
            float * kv = nullptr;
            if (!initial) {
                kv = project(normalized(x, rows, width, mem+"w_nobs"), rows, width, 2064, mem+"obs_to_kvp.weight");
                rotate(kv, kv+2048, mem+"k_norm_w", mem, 16, rows, 2064, n);
            }
            float * q = project(normalized(x, rows, width, b+"w_n2"), rows, width, 1056, b+"w_q_pt.weight");
            rotate(q, q+1024, b+"q_norm_w", mem, 16, rows, 1056, n);
            float * o = alloc(rows*1024);
            attend<<<dim3(16,rows),32>>>(o, q, q+1040, weight(b+"tau_bias", {16}), weight(b+"log_gamma", {16}), memory, kv, token, 1056, 2064, n, span);
            accumulate(x, project(o, rows, 1024, width, b+"w_o.weight"), size, wave("wave_scale_m"));
            used = mark;
        }
        return normalized(x, rows, width, initial ? "norm.weight" : "head_norm.weight");
    }

    std::vector<float> distribution(const float * x, int rows) {
        const auto mark = used;
        float * probs = project(x, rows, width, vocab, "emb.weight");
        float * query = project(x, rows, width, width, "pq.weight");
        float * ptr = project(query, rows, width, n, "", pointer_keys);
        float * gate = project(x, rows, width, 1, "gate.weight");
        softmax<<<rows,256>>>(probs, vocab, 1);
        softmax<<<rows,256>>>(ptr, n, 1/std::sqrt(float(width)));
        pointer_mix<<<rows,256>>>(probs, ptr, gate, prefix, n);
        std::vector<float> host(size_t(rows)*vocab);
        check(cudaMemcpy(host.data(), probs, host.size()*sizeof(float), cudaMemcpyDeviceToHost));
        used = mark;
        for (float p : host) {
            if (!(p >= 0 && p <= 1.001f)) throw std::runtime_error("invalid proposal probability");
        }
        return host;
    }

    struct path {
        ids tokens;
        std::vector<double> reach;
        int pivot = -1;
    };

    std::vector<path> propose(const ids & input, int k, int branches) {
        require(k >= 1 && k <= max_span && branches >= 0 && branches <= max_branches, "invalid tree limits");
        encode(input);
        span = k;
        deep = solve(ids(k,-1), true);
        auto q = distribution(deep, k);
        path main;
        auto best = [](const float * p) { return int(std::max_element(p, p+vocab) - p); };
        for (int i = 0; i < k; ++i) main.tokens.push_back(best(q.data()+i*vocab));
        const size_t mark = used;
        if (k > 1) {
            auto calibrated = distribution(solve(main.tokens, false), k-1);
            std::copy(calibrated.begin(), calibrated.end(), q.begin()+vocab);
        }
        double mass = 1;
        for (int i = 0; i < k; ++i) main.reach.push_back(mass *= q[i*vocab+main.tokens[i]]);
        std::vector<path> tree{main}, parents{main};
        struct choice { double score; int row, pos, id; };
        for (int level = 0; level < 2 && branches; ++level) {
            std::vector<choice> choices;
            for (int r = 0; r < int(parents.size()); ++r) {
                const path & parent = parents[r];
                for (int t = parent.pivot+1; t < k; ++t) {
                    const float * p = q.data() + (r*k+t)*vocab;
                    const double before = t ? parent.reach[t-1] : 1;
                    for (int id = 1; id < vocab; ++id) {
                        if (id == parent.tokens[t]) continue;
                        const double score = before*p[id];
                        if (int(choices.size()) == branches && score <= choices.back().score) continue;
                        choices.push_back({score,r,t,id});
                        std::stable_sort(choices.begin(), choices.end(), [](const choice & a, const choice & b) { return a.score > b.score; });
                        if (int(choices.size()) > branches) choices.pop_back();
                    }
                }
            }
            if (choices.empty()) break;
            ids masked;
            std::vector<path> next;
            for (auto c : choices) {
                path child = parents[c.row];
                child.pivot = c.pos;
                child.tokens[c.pos] = c.id;
                child.reach[c.pos] = c.score;
                for (int t = 0; t < k; ++t) masked.push_back(t <= c.pos ? child.tokens[t] : -1);
                next.push_back(child);
            }
            used = mark;
            q = distribution(solve(masked, false), int(masked.size()));
            for (int r = 0; r < int(next.size()); ++r) {
                path & child = next[r];
                for (int t = child.pivot+1; t < k; ++t) {
                    const float * p = q.data()+(r*k+t)*vocab;
                    child.tokens[t] = best(p);
                    child.reach[t] = child.reach[t-1]*p[child.tokens[t]];
                }
                tree.push_back(child);
            }
            parents.swap(next);
        }
        return tree;
    }
};

using clock = std::chrono::steady_clock;
static double elapsed(clock::time_point start) {
    return std::chrono::duration<double,std::milli>(clock::now()-start).count();
}

static ids tokenize(const llama_vocab * v, const string & text, bool prompt) {
    ids result(text.size()+16);
    int size = llama_tokenize(v, text.data(), int(text.size()), result.data(), int(result.size()), prompt, prompt);
    require(size >= 0, "target tokenization failed");
    result.resize(size);
    return result;
}

static string piece(const llama_vocab * v, int token) {
    char buf[4096];
    int n = llama_token_to_piece(v, token, buf, sizeof(buf), 0, false);
    require(n >= 0, "oversize target piece");
    return string(buf, n);
}

struct candidate {
    ids tokens;
    std::vector<double> reach;
};

// Re-tokenize generated bytes, never interpret a draft vocabulary index as a target ID.
static std::vector<candidate> bridge(const tokenizer & tok, const llama_vocab * v, const std::vector<model::path> & paths) {
    std::vector<candidate> result;
    for (const auto & path : paths) {
        string text;
        std::vector<size_t> ends;
        for (int token : path.tokens) {
            if (token == 0) break;
            text += tok.bytes[token];
            ends.push_back(text.size());
        }
        if (text.empty()) continue;
        auto tokens = tokenize(v, text, false);
        candidate c;
        string decoded;
        for (int id : tokens) {
            if (llama_vocab_is_eog(v, id) || c.tokens.size() >= 8) break;
            const string part = piece(v, id);
            if (part.empty()) break;
            decoded += part;
            if (text.compare(0, decoded.size(), decoded) != 0) break;
            const size_t t = std::lower_bound(ends.begin(), ends.end(), decoded.size()) - ends.begin();
            c.tokens.push_back(id);
            c.reach.push_back(path.reach.at(t));
        }
        if (!c.tokens.empty()) result.push_back(c);
    }
    return result;
}

struct plan {
    ids path;
    double gain = 1;
    int gpu = 0, host = 0, disk = 0, evictions = 0, shared = 0;
};

struct scheduler {
    double ordinary = 19, draft = 0, accepted = 0.7, verify = 0, traffic = 0;
    int cooldown = 0;

    plan select(const llama_moe_cache & pager, int root, const std::vector<candidate> & paths, int limit) const {
        plan best;
        std::map<int, int> coverage;
        for (const auto & c : paths) {
            std::set<int> keys;
            for (int t : c.tokens) {
                for (const auto & e : pager.predict_mixed_routes(t)) keys.insert(e.key);
            }
            for (int key : keys) ++coverage[key];
        }
        const auto first = pager.predict_mixed_routes(root);
        for (const auto & c : paths) {
            std::set<int> seen;
            for (const auto & e : first) seen.insert(e.key);
            plan p;
            double extra = 0, expected = 1, prior = 1;
            for (int i = 0; i < std::min(limit, int(c.tokens.size())); ++i) {
                const int token = c.tokens[i];
                const auto route = pager.predict_mixed_routes(token);
                if (route.empty()) extra += traffic / 1.7e6;
                for (const auto & e : route) {
                    if (!seen.insert(e.key).second) continue;
                    p.shared += coverage[e.key] > 1;
                    p.gpu += e.location == llama_moe_prediction::GPU;
                    p.host += e.location == llama_moe_prediction::HOST;
                    p.disk += e.location == llama_moe_prediction::DISK;
                    p.evictions += e.displaces;
                    if (e.location == llama_moe_prediction::DISK) extra += e.bytes / 1.7e6;
                    if (e.location != llama_moe_prediction::GPU) extra += e.bytes / 11e6;
                    if (e.displaces) extra += e.bytes / 11e6;
                }
                p.path.push_back(token);
                prior *= accepted;
                expected += std::min(prior, c.reach[i]);
                // Charge only incremental transfers; ordinary already includes the root's demand.
                const double rows = i+2;
                const double batch = verify > 0 ? verify*rows : ordinary*(1+0.5*(i+1));
                p.gain = expected * ordinary / (draft + batch + extra);
                const bool near = std::abs(p.gain-best.gain) < 0.01;
                if (p.gain > 1 && (best.path.empty() || (near ? p.shared > best.shared : p.gain > best.gain))) best = p;
            }
        }
        return best;
    }
};

static uint64_t storage() {
    std::ifstream f("/sys/block/nvme0n1/stat");
    uint64_t a, b, sectors;
    return f >> a >> b >> sectors ? sectors*512 : 0;
}

// Only the active path needs target snapshots. A sampled sibling becomes the next root after suffix rollback.
static void run_target(model & draft, const tokenizer & tok, const string & text, const char * gguf, const string & mode, int count, float temp) {
    llama_backend_init();
    const llama_model_tensor_buft_override overrides[] = {{"\\.ffn_(up|down|gate|gate_up)_(ch|)exps", ggml_backend_cpu_buffer_type()}, {nullptr,nullptr}};
    auto mp = llama_model_default_params();
    mp.n_gpu_layers = 99;
    mp.tensor_buft_overrides = overrides;
    std::unique_ptr<llama_model, decltype(&llama_model_free)> target(llama_model_load_from_file(gguf, mp), llama_model_free);
    require(bool(target), "target load failed");
    const auto * v = llama_model_get_vocab(target.get());
    ids prompt = tokenize(v, text, true);
    require(!prompt.empty() && prompt.size()+count <= 4096, "prompt exceeds diagnostic context");
    auto cp = llama_context_default_params();
    cp.n_ctx = 4096;
    cp.n_batch = 512;
    cp.n_ubatch = 128;
    cp.n_rs_seq = 8;
    cp.n_threads = cp.n_threads_batch = 6;
    cp.moe_cache_size = size_t(8192) << 20;
    cp.prefill_min_tokens = 2097152;
    std::unique_ptr<llama_context, decltype(&llama_free)> ctx(llama_init_from_model(target.get(), cp), llama_free);
    require(bool(ctx), "target context failed");
    auto * pager = llama_get_mixed_pager(ctx.get());
    require(pager && llama_n_rs_seq(ctx.get()) >= 8, "mixed pager or recurrent snapshots unavailable");
    std::unique_ptr<llama_batch_ext, decltype(&llama_batch_ext_free)> batch(llama_batch_ext_init(ctx.get()), llama_batch_ext_free);
    require(bool(batch), "batch allocation failed");
    auto process = [&](const ids & inputs, int pos, bool verify) {
        llama_batch_ext_clear(batch.get());
        for (int i = 0; i < int(inputs.size()); ++i) {
            const int j = llama_batch_ext_add_token(batch.get(), 0, inputs[i]);
            const llama_pos at = pos+i;
            require(j >= 0 && llama_batch_ext_set_pos(batch.get(), j, &at) &&
                    llama_batch_ext_set_output_logits(batch.get(), j, verify || i+1 == int(inputs.size())), "bad target batch");
        }
        const auto type = verify ? LLAMA_PROCESS_TYPE_VERIFY : LLAMA_PROCESS_TYPE_DECODE;
        require(llama_process(ctx.get(), type, batch.get()) == 0, "target processing failed");
        llama_synchronize(ctx.get());
    };
    std::mt19937 rng(42);
    auto sample = [&](int idx) {
        const float * x = llama_get_logits_ith(ctx.get(), idx);
        const int nv = llama_vocab_n_tokens(v);
        require(x != nullptr, "missing target logits");
        const auto * top = std::max_element(x, x+nv);
        if (temp == 0) return int(top-x);
        std::vector<double> probs(nv);
        for (int i = 0; i < nv; ++i) probs[i] = std::exp((x[i]-*top)/temp);
        return std::discrete_distribution<int>(probs.begin(), probs.end())(rng);
    };
    const auto start = clock::now();
    int pos = 0;
    while (pos < int(prompt.size())) {
        const int end = std::min(int(prompt.size()),pos+512);
        process(ids(prompt.begin()+pos,prompt.begin()+end), pos, false);
        pos = end;
    }
    ids generated{sample(-1)};
    const auto begin = clock::now();
    string committed = text + piece(v, generated.back());
    int proposed = 0, accepted = 0, rounds = 0, fallbacks = 0;
    int gpu = 0, host = 0, disk = 0, evictions = 0, shared = 0;
    double draft_ms = 0, verify_ms = 0;
    scheduler cost;
    std::vector<candidate> branches;
    const auto io = storage();
    while (int(generated.size()) < count && !llama_vocab_is_eog(v, generated.back())) {
        const int left = count-int(generated.size());
        const int root = generated.back();
        const int cap = std::min(8, left-1);
        plan selected;
        if (mode != "ordinary" && cap > 0 && cost.cooldown == 0) {
            if (branches.empty()) {
                const auto ts = clock::now();
                ids prefix = tok.encode(committed);
                if (prefix.size() > max_prefix) prefix.erase(prefix.begin(), prefix.end()-max_prefix);
                const int depth = std::min(cap, cost.accepted > 0.6 ? 6 : 3);
                const int breadth = cost.traffic > 2e6 ? 1 : 3;
                if (!prefix.empty()) branches = bridge(tok, v, draft.propose(prefix, depth, breadth));
                const double ms = elapsed(ts);
                cost.draft = cost.draft ? 0.8*cost.draft + 0.2*ms : ms;
                draft_ms += ms;
            }
            selected = cost.select(*pager, root, branches, cap);
            if (mode == "diagnostic" && selected.path.empty() && !branches.empty()) {
                selected.path = branches.front().tokens;
                if (int(selected.path.size()) > cap) selected.path.resize(cap);
            }
            if (selected.path.empty()) cost.cooldown = 16;
        }
        if (cost.cooldown) --cost.cooldown;
        const int k = int(selected.path.size());
        ids inputs{root};
        inputs.insert(inputs.end(), selected.path.begin(), selected.path.end());
        const auto before = storage();
        const auto ts = clock::now();
        process(inputs, pos, k > 0);
        const double ms = elapsed(ts);
        const int base = int(generated.size());
        for (int j = 0; j <= k; ++j) {
            const int t = sample(j);
            generated.push_back(t);
            committed += piece(v,t);
            if (llama_vocab_is_eog(v,t) || j == k || t != selected.path[j]) break;
        }
        const int keep = int(generated.size())-base;
        pos += keep;
        if (keep < k+1) require(llama_memory_seq_rm(llama_get_memory(ctx.get()),0,pos,-1), "rejected suffix rollback failed");
        if (k) {
            ++rounds;
            gpu += selected.gpu;
            host += selected.host;
            disk += selected.disk;
            evictions += selected.evictions;
            shared += selected.shared;
            proposed += k;
            accepted += keep-1;
            verify_ms += ms;
            cost.accepted = 0.8*cost.accepted + 0.2*(keep-1)/k;
            cost.verify = cost.verify ? 0.8*cost.verify + 0.2*ms/(k+1) : ms/(k+1);
        } else {
            ++fallbacks;
            cost.ordinary = 0.8*cost.ordinary + 0.2*ms;
        }
        const auto after = storage();
        if (after >= before) cost.traffic = 0.8*cost.traffic + 0.2*(after-before)/keep;
        std::vector<candidate> remaining;
        for (auto & c : branches) {
            if (!k || int(c.tokens.size()) <= keep || !std::equal(generated.begin()+base, generated.end(), c.tokens.begin())) continue;
            c.tokens.erase(c.tokens.begin(), c.tokens.begin()+keep);
            const double p = c.reach[keep-1];
            c.reach.erase(c.reach.begin(), c.reach.begin()+keep);
            if (p <= 0) continue;
            for (double & r : c.reach) r /= p;
            remaining.push_back(std::move(c));
        }
        branches.swap(remaining);
    }
    const double decode = elapsed(begin);
    std::cout << json{{"ids",generated},{"tok_s",1000*(generated.size()-1)/decode},{"wall_ms",elapsed(start)},
            {"draft_ms",draft_ms},{"verify_ms",verify_ms},{"rounds",rounds},{"ordinary",fallbacks},
            {"forecast_gpu",gpu},{"forecast_host",host},{"forecast_disk",disk},{"forecast_evictions",evictions},{"forecast_shared",shared},
            {"accepted",accepted},{"proposed",proposed},{"device_reads",storage()-io}} << '\n';
}
} // namespace sc

int main(int argc, char ** argv) try {
    using namespace sc;
    require(argc == 3 || argc == 7, "usage: spancast DRAFT.safetensors TOKENIZER.json [TARGET.gguf ordinary|auto|diagnostic COUNT TEMP] < prompt");
    string text;
    for (char c; std::cin.get(c); ) {
        require(text.size() < 16384, "diagnostic input too long");
        text += c;
    }
    require(!text.empty(), "empty prompt");
    tokenizer tok(argv[2]);
    ids prefix = tok.encode(text);
    require(tok.decode(prefix) == text, "draft tokenizer round trip failed");
    model draft(argv[1]);
    if (argc == 7) {
        const string mode = argv[4];
        const int count = std::stoi(argv[5]);
        const float temp = std::stof(argv[6]);
        require((mode == "ordinary" || mode == "auto" || mode == "diagnostic") && count >= 2 && count <= 256 && temp >= 0 && temp <= 2, "invalid diagnostic arguments");
        run_target(draft,tok,text,argv[3],mode,count,temp);
    } else {
        if (prefix.size() > max_prefix) prefix.erase(prefix.begin(),prefix.end()-max_prefix);
        const auto start = sc::clock::now();
        const auto tree = draft.propose(prefix, 8, 4);
        json result = {{"ms",elapsed(start)}, {"input",prefix}};
        for (const auto & row : tree) result["paths"].push_back(row.tokens);
        std::cout << result << '\n';
    }
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
