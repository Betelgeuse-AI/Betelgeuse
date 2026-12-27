// CPU replay of the N24 short-context profile. No prefetch, fixed slots or shadows.
#include "n24-replay.h"

#include <limits>
#include <set>

static constexpr int steps = 511;
static constexpr double mb = BEL_NEMO_EXPERT_BYTES / 1e6;

// Store only the next use of each resident. Discard the farthest, including the incoming key (bypass).
static int minimum_reads(const std::vector<int> & seq, const std::vector<bool> & eligible, size_t capacity) {
    const int never = std::numeric_limits<int>::max();
    std::vector<int> first(n_keys, never), next(seq.size());
    for (int i = int(seq.size()) - 1; i >= 0; --i) {
        next[i] = first[seq[i]];
        first[seq[i]] = i;
    }
    std::set<int> resident;
    for (int i = 0; i < n_keys; ++i) {
        if (eligible[i] && first[i] != never) {
            resident.insert(first[i]);
        }
    }
    while (resident.size() > capacity) {
        resident.erase(std::prev(resident.end()));
    }
    int misses = 0;
    for (int i = 0; i < int(seq.size()); ++i) {
        misses += !resident.erase(i);
        if (next[i] != never) {
            resident.insert(next[i]);
        }
        if (resident.size() > capacity) {
            resident.erase(std::prev(resident.end()));
        }
    }
    return misses;
}

struct replay : n24_cache {
    using n24_cache::n24_cache;

    void batch(std::ifstream & in, const uint32_t * layers, int tokens) {
        std::vector<int32_t> ids(tokens * BEL_NEMO_TOPK);
        for (int i = 0; i < 28; ++i) {
            const int layer = layers[i];
            int32_t h[3];
            if (!in.read((char *) h, sizeof(h)) || h[0] != layer || h[1] != BEL_NEMO_TOPK || h[2] != int(ids.size()) ||
                    !in.read((char *) ids.data(), ids.size() * sizeof(int32_t)) ||
                    *std::min_element(ids.begin(), ids.end()) < 0 || *std::max_element(ids.begin(), ids.end()) >= BEL_NEMO_N_EXPERT) {
                throw std::runtime_error("Unexpected MCT1 lookup");
            }
            access(layer, ids.data(), tokens);
        }
    }

    void decode(std::ifstream & in, const uint32_t * layers) {
        const auto past = seen;
        std::vector<bool> initial(n_keys);
        for (int i = 0; i < n_keys; ++i) {
            initial[i] = slots[i] < gpu_slots || directory[i] >= 0;
        }
        const int before = reads;
        seq.clear();
        for (int i = 0; i < steps; ++i) {
            batch(in, layers, 1);
        }
        const int capacity = gpu_slots + int(keys.size());
        const int compulsory = std::count(seen.begin(), seen.end(), true) - std::count(past.begin(), past.end(), true);
        const int ideal = minimum_reads(seq, past, capacity);
        const int fixed = minimum_reads(seq, initial, capacity);
        const double unit = mb / steps;
        std::printf("total_MB=%.2f demand=%.3f compulsory=%.3f capacity=%.3f placement=%.3f replacement=%.3f",
                reads * mb, (reads - before) * unit, compulsory * unit, (ideal - compulsory) * unit, (fixed - ideal) * unit, (reads - before - fixed) * unit);
        for (int c : { 4096, 4887, 5690, 6144, 8192 }) {
            std::printf(" min%d=%.3f", c, minimum_reads(seq, past, c) * unit);
        }
        std::puts("");
    }
};

int main(int argc, char ** argv) try {
    if (argc < 5) {
        throw std::runtime_error("usage: n24-replay fit.bin trace.mct host_mib prompt_tokens [next_prompt_tokens ...]");
    }
    std::ifstream in(argv[2], std::ios::binary);
    uint32_t h[50];
    if (!in.read((char *) h, sizeof(h)) || h[0] != 0x3154434d || h[1] != 40 || h[2] != 10 || h[3] != 1 || h[5] != 512 || h[6] != 28 ||
            *std::max_element(h + 7, h + 35) >= 40 || h[45] != 2) {
        throw std::runtime_error("Expected N24 single-bank MCT1");
    }
    const int host_mib = std::stoi(argv[3]);
    if (host_mib < 2048 || host_mib > 32768) {
        throw std::runtime_error("Invalid host size");
    }
    replay cache(argv[1], host_mib * 1048576LL / BEL_NEMO_EXPERT_BYTES - 10);
    cache.batch(in, h + 7, 2); // startup probe
    for (int i = 4; i < argc; ++i) {
        const int prompt = std::stoi(argv[i]);
        if (prompt < 1 || prompt >= 512) {
            throw std::runtime_error("Expected short prompt");
        }
        for (int n = prompt; n > 0; n -= 32) {
            cache.batch(in, h + 7, std::min(32, n));
        }
        cache.decode(in, h + 7);
    }
    if (in.peek() != EOF) {
        throw std::runtime_error("Unconsumed trace records");
    }
    return 0;
} catch (const std::exception & e) {
    std::fprintf(stderr, "%s\n", e.what());
    return 1;
}
