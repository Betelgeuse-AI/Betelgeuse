// Offline, single-sequence Nano replay. No model weights or prompts required.
#include <algorithm>
#include <array>
#include <chrono>
#include <cmath>
#include <cstdint>
#include <cstdio>
#include <fstream>
#include <numeric>
#include <stdexcept>
#include <string>
#include <vector>

namespace {
constexpr int layers[] = {3,4,5,7,8,9,10,12,13,14,15,17,18,19,20,22,23,24,25,27,28,29,30,32,33,34,36,37};
constexpr int width = 512, top = 10, depth = 28, keys = depth*width, window = 64;
constexpr int horizons[] = {1, 2, 4, 8};
constexpr int cuts[] = {1, 8, 32, 128};
constexpr double pair_mb = 3.227648;
using row = std::array<int, top>;
using token = std::array<row, depth>;
using clock_type = std::chrono::steady_clock;

std::vector<token> load(const std::string & path, int steps) {
    std::ifstream in(path, std::ios::binary | std::ios::ate);
    const int64_t length = in.tellg();
    const int stride = 13*4*depth;
    char magic[4];
    if (steps < 130 || steps > 4096 || length < 200 + stride*steps || (length - 200) % stride ||
        !in.seekg(0).read(magic, 4) || std::string(magic, 4) != "MCT1") {
        throw std::runtime_error("Expected a complete MCT1 single-token suffix");
    }
    in.seekg(length - stride*steps);
    std::vector<token> result(steps);
    for (auto & x : result) {
        for (int l = 0; l < depth; ++l) {
            int32_t r[13];
            if (!in.read(reinterpret_cast<char *>(r), sizeof(r)) || r[0] != layers[l] || r[1] != top || r[2] != top) {
                throw std::runtime_error("Invalid Nano record");
            }
            std::array<bool, width> seen{};
            for (int i = 0; i < top; ++i) {
                const int e = r[3+i];
                if (e < 0 || e >= width || seen[e]) {
                    throw std::runtime_error("Invalid or duplicate expert");
                }
                x[l][i] = l*width + e;
                seen[e] = true;
            }
        }
    }
    return result;
}

struct state {
    int last = -100000;
    int count = 0;
    int rank = 0;
    int gap = 0;
    float fast = 0;
    float slow = 0;

    int update(int t, int selected) {
        if (selected) {
            rank = selected;
            gap = t - last;
            last = t;
            ++count;
        }
        fast = 0.84f*fast + (selected != 0);
        slow = 0.982f*slow + (selected != 0);
        const int age = t - last;
        const int a = (age > 0) + (age > 1) + (age > 3) + (age > 7) + (age > 15) + (age > 31) + (age > 63) + (age > 127) + (count == 0);
        const int b = (fast > 0.25f) + (fast > 1.2f) + (fast > 2.5f);
        const int c = (slow > 0.45f) + (slow > 1.25f) + (slow > 2.5f) + (slow > 5) + (slow > 10);
        return ((((a*4+b)*6+c)*2+(rank <= 3))*2+(gap <= 8));
    }
};

// A lag is eligible only when its entire eight-token continuation has already executed.
struct sequence {
    std::vector<state> cell = std::vector<state>(keys);
    std::array<token, window> ring{};
    std::array<int, window> previous{};
    std::array<uint8_t, keys> rank{};
    std::array<uint8_t, keys> votes{};
    std::array<int, keys> bins{};

    void observe(const token & input, int t) {
        rank.fill(0);
        votes.fill(0);
        for (auto & r : input) {
            for (int j = 0; j < top; ++j) {
                rank[r[j]] = j + 1;
            }
        }
        int best = 0, lag = 0;
        for (int d = 8; d <= std::min(t, window); ++d) {
            int match = 0;
            for (auto & r : ring[(t-d)%window]) {
                for (int k : r) {
                    match += rank[k] != 0;
                }
            }
            const int score = 2*match + previous[d-1];
            previous[d-1] = match;
            if (score > best) {
                best = score;
                lag = d;
            }
        }
        ring[t%window] = input;
        if (lag) {
            for (int j = 0; j < 4; ++j) {
                for (auto & r : ring[(t-lag+horizons[j])%window]) {
                    for (int k : r) {
                        votes[k] |= 1 << j;
                    }
                }
            }
        }
        for (int k = 0; k < keys; ++k) {
            bins[k] = cell[k].update(t, rank[k]);
        }
    }
};

struct head {
    int n = 0;
    int hits = 0;
    float probability = 0;

    void add(bool used) {
        ++n;
        hits += used;
    }
    void fit(float prior) {
        probability = (hits + prior*32)/(n + 32);
    }
};

struct model {
    struct bucket {
        head step[4][2];
        head reuse[4];
    };
    std::array<bucket, 960> table{};

    void train(const std::vector<token> & trace) {
        sequence s;
        std::vector<int> distance(keys);
        for (int t = 0; t + 1 < int(trace.size()); ++t) {
            s.observe(trace[t], t);
            const int ahead = std::min(128, int(trace.size()) - t - 1);
            std::fill(distance.begin(), distance.end(), 129);
            for (int h = ahead; h > 0; --h) {
                for (auto & r : trace[t+h]) {
                    for (int k : r) {
                        distance[k] = h;
                    }
                }
            }
            for (int k = 0; k < keys; ++k) {
                auto & b = table[s.bins[k]];
                for (int j = 0; j < 4; ++j) {
                    if (ahead >= cuts[j]) {
                        b.reuse[j].add(distance[k] <= cuts[j]);
                    }
                    if (ahead >= horizons[j]) {
                        const auto & r = trace[t+horizons[j]][k/width];
                        b.step[j][(s.votes[k] >> j) & 1].add(std::find(r.begin(), r.end(), k) != r.end());
                    }
                }
            }
        }
    }

    void fit() {
        for (auto & b : table) {
            for (int j = 0; j < 4; ++j) {
                b.reuse[j].fit(1 - std::pow(1 - float(top)/width, cuts[j]));
                auto & p = b.step[j];
                const float base = (p[0].hits + p[1].hits + float(top)/width)/(p[0].n + p[1].n + 1);
                p[0].fit(base);
                p[1].fit(base);
            }
        }
    }
};

struct cache {
    int misses = 0;
    std::vector<int> slots;
    std::vector<uint8_t> live = std::vector<uint8_t>(keys);

    template<class Score>
    void access(int capacity, const row & r, Score score) {
        for (int k : r) {
            if (live[k]) {
                continue;
            }
            ++misses;
            if (int(slots.size()) == capacity) {
                int victim = -1;
                double lowest = 1e30;
                for (int i = 0; i < capacity; ++i) {
                    const int e = slots[i];
                    const double value = score(e);
                    if (value < lowest && std::find(r.begin(), r.end(), e) == r.end()) {
                        victim = i;
                        lowest = value;
                    }
                }
                live[slots.at(victim)] = 0;
                slots[victim] = k;
            } else {
                slots.push_back(k);
            }
            live[k] = 1;
        }
    }
};

struct calibration {
    int64_t n = 0;
    double brier = 0;
    double residual[20]{};
    void add(double p, bool y) {
        ++n;
        brier += (p-y)*(p-y);
        residual[std::min(int(p*20), 19)] += p-y;
    }
    double ece() const {
        double sum = 0;
        for (double x : residual) {
            sum += std::abs(x);
        }
        return sum/n;
    }
};

void evaluate(const model & m, const std::vector<token> & trace, int capacity, const char * seed) {
    const int steps = trace.size();
    const double unit = pair_mb/steps;
    sequence s;
    cache lru, lfu, predicted, oracle;
    if (seed) {
        std::ifstream in(seed, std::ios::binary | std::ios::ate);
        const int64_t length = in.tellg();
        if (length < steps*keys || length % keys) {
            throw std::runtime_error("Expected one 28x512 residency mask per token");
        }
        in.seekg(length - steps*keys);
        for (int k = 0; k < keys; ++k) {
            const int bit = in.get();
            if (bit == 1 && int(oracle.slots.size()) < capacity) {
                oracle.slots.push_back(k);
                oracle.live[k] = 1;
            } else if (bit != 0) {
                throw std::runtime_error("Invalid seed or too many occupied slots");
            }
        }
        lru = lfu = predicted = oracle;
    }
    std::vector<int> next(keys, steps*depth);
    std::vector<token> future(steps);
    for (int t = steps - 1; t >= 0; --t) {
        for (int l = 0; l < depth; ++l) {
            for (int i = 0; i < top; ++i) {
                const int k = trace[t][l][i];
                future[t][l][i] = next[k];
                next[k] = t*depth+l;
            }
        }
    }
    const int occupied = oracle.slots.size();
    int compulsory = 0;
    for (int k = 0; k < keys; ++k) {
        compulsory += next[k] < steps*depth && !oracle.live[k];
    }
    std::vector<int> last(keys), count(keys);
    std::vector<float> value(keys);
    std::array<std::array<float, keys>, 4> scores{};
    calibration demand, reuse;
    int correct[4]{}, carried = 0, issue = 0, useful = 0, missing = 0, fixed = 0, fixed_hits = 0;
    double elapsed = 0;
    for (int t = 0; t < steps; ++t) {
        for (int l = 0; l < depth; ++l) {
            const auto & r = trace[t][l];
            for (int i = 0; i < top; ++i) {
                const int k = r[i];
                next[k] = future[t][l][i];
                last[k] = t*depth+l;
                ++count[k];
            }
            oracle.access(capacity, r, [&](int k) { return -next[k]; });
            lru.access(capacity, r, [&](int k) { return last[k]; });
            lfu.access(capacity, r, [&](int k) { return count[k]*steps*depth + last[k]; });
            predicted.access(capacity, r, [&](int k) { return value[k]; });
        }
        const auto start = clock_type::now();
        s.observe(trace[t], t);
        for (int k = 0; k < keys; ++k) {
            const auto & b = m.table[s.bins[k]];
            for (int j = 0; j < 4; ++j) {
                scores[j][k] = b.step[j][(s.votes[k] >> j) & 1].probability;
            }
            // Discounted next-use CDF. Every tier has the same aligned miss cost in this pooled replay.
            value[k] = 0.5f*scores[0][k] + 0.25f*b.reuse[1].probability + 0.15f*b.reuse[2].probability + 0.1f*b.reuse[3].probability;
        }
        elapsed += std::chrono::duration<double, std::micro>(clock_type::now()-start).count();
        if (t + 1 == steps) {
            continue;
        }
        for (int k = 0; k < keys; ++k) {
            const int gap = next[k]/depth - t;
            demand.add(scores[0][k], gap == 1);
            if (t + 32 < steps && predicted.live[k]) {
                reuse.add(m.table[s.bins[k]].reuse[2].probability, gap <= 32);
            }
            if (!predicted.live[k]) {
                missing += gap == 1;
                if (scores[0][k] > 0.5f) {
                    ++issue;
                    useful += gap == 1;
                }
            }
        }
        for (int l = 0; l < depth; ++l) {
            for (int k : trace[t][l]) {
                carried += next[k]/depth == t+1;
            }
            for (int j = 0; j < 4 && t+horizons[j] < steps; ++j) {
                const auto & r = trace[t+horizons[j]][l];
                std::array<int, width> ids;
                std::iota(ids.begin(), ids.end(), l*width);
                std::partial_sort(ids.begin(), ids.begin()+top, ids.end(), [&](int a, int b) {
                    return scores[j][a] != scores[j][b] ? scores[j][a] > scores[j][b] : a < b;
                });
                for (int i = 0; i < top; ++i) {
                    const bool hit = std::find(r.begin(), r.end(), ids[i]) != r.end();
                    correct[j] += hit;
                    if (j == 0 && !predicted.live[ids[i]]) {
                        ++fixed;
                        fixed_hits += hit;
                    }
                }
            }
        }
    }
    if (oracle.misses > std::min({lru.misses, lfu.misses, predicted.misses}) || oracle.misses < compulsory) {
        throw std::runtime_error("Inconsistent oracle");
    }
    std::printf("cap=%d seed=%d compulsory=%.3f MIN=%.3f LRU=%.3f LFU=%.3f predicted=%.3f carry=%.4f recall=", capacity, occupied,
                compulsory*unit, oracle.misses*unit, lru.misses*unit, lfu.misses*unit, predicted.misses*unit, double(carried)/((steps-1)*depth*top));
    for (int j = 0; j < 4; ++j) {
        std::printf("%.4f,", double(correct[j])/((steps-horizons[j])*depth*top));
    }
    std::printf(" Brier/ECE=%.6f/%.6f reuse32=%.6f/%.6f fixed=%d/%d gated=%d/%d missing=%d update_us=%.1f state=%zu model=%zu\n",
                demand.brier/demand.n, demand.ece(), reuse.brier/reuse.n, reuse.ece(), fixed_hits, fixed, useful, issue, missing, elapsed/steps,
                sizeof(s) + keys*(sizeof(state) + sizeof(float)) + sizeof(scores), sizeof(m));
}
} // namespace

int main(int argc, char ** argv) {
    try {
        if (argc < 6) {
            throw std::runtime_error("usage: foresight train-code.mct train-reasoning.mct [steps capacity trace [--seed masks]]...");
        }
        model m;
        m.train(load(argv[1], 511));
        m.train(load(argv[2], 511));
        m.fit();
        for (int i = 3; i < argc;) {
            if (argc-i < 3) {
                throw std::runtime_error("Missing steps, capacity or trace");
            }
            const int capacity = std::stoi(argv[i+1]);
            if (capacity < top || capacity > keys) {
                throw std::runtime_error("Invalid capacity");
            }
            const auto trace = load(argv[i+2], std::stoi(argv[i]));
            std::printf("%s ", argv[i+2]);
            i += 3;
            const char * seed = nullptr;
            if (i+1 < argc && std::string(argv[i]) == "--seed") {
                seed = argv[i+1];
                i += 2;
            }
            evaluate(m, trace, capacity, seed);
        }
    } catch (const std::exception & e) {
        std::fprintf(stderr, "%s\n", e.what());
        return 1;
    }
}
