// N32 Nano checkpoint, clean N25 policy, final 512-output continuation. No model or GPU needed.
#include "n24-replay.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <set>

static constexpr int steps = 511;
static constexpr int layers = 28;
static constexpr int width = 10;
static constexpr double mb = BEL_NEMO_EXPERT_BYTES / 1e6;

static int32_t word(FILE * f) {
    int32_t x;
    if (fread(&x, sizeof(x), 1, f) != 1) {
        throw std::runtime_error("truncated input");
    }
    return x;
}

static void require(bool ok) {
    if (!ok) {
        throw std::runtime_error("expected N32 Nano BEL_EXP1, MCT1 and 512 int32 token IDs");
    }
}

static void seed(FILE * f, n24_cache & c) {
    require(word(f) == 0x31505845 && word(f) == 1 && !fseek(f, 72, SEEK_SET));
    require(word(f) == 40 && word(f) == 512 && word(f) == gpu_slots && word(f) == 3202);
    require(word(f) == gpu_slots && word(f) == 1590 && !fseek(f, 120 + 40*8, SEEK_SET));
    for (int i = 0; i < gpu_slots + 1590; ++i) {
        const int slot = word(f);
        const int il = word(f);
        const int expert = word(f);
        require(il >= 0 && il < 40 && expert >= 0 && expert < 512 && slot >= 0);
        const int key = il*512 + expert;
        require(c.slots[key] == gpu_slots && c.directory[key] == -1);
        if (i < gpu_slots) {
            require(slot < gpu_slots && c.lru.key_of[slot] < 0);
            c.slots[key] = slot;
            c.lru.key_of[slot] = key;
            c.lru.move(slot, 0);
            ++c.lru.n_filled;
            require(!fseek(f, 28, SEEK_CUR));
        } else {
            require(slot < 3202 && c.keys[slot] < 0);
            c.directory[key] = slot;
            c.keys[slot] = key;
            word(f);
        }
    }
    c.free_slots.clear();
    for (int i = int(c.keys.size()) - 1; i >= 0; --i) {
        if (c.keys[i] < 0) {
            c.free_slots.push_back(i);
        }
    }
}

int main(int argc, char ** argv) try {
    if (argc != 5) {
        fprintf(stderr, "usage: n33-locality fit.bin saved.bin trace.mct tokens.i32\n");
        return 2;
    }
    FILE * manifest = fopen(argv[2], "rb");
    FILE * trace = fopen(argv[3], "rb");
    FILE * ids = fopen(argv[4], "rb");
    require(manifest && trace && ids);
    n24_cache c(argv[1], 3202);
    seed(manifest, c);
    fclose(manifest);
    require(word(trace) == 0x3154434d && word(trace) == 40 && word(trace) == width && word(trace) == 1);
    require(word(trace) == 0 && word(trace) == 512 && word(trace) == layers);
    std::array<int, layers> order;
    int prev = -1;
    for (int & il : order) {
        il = word(trace);
        require(il > prev && il < 40);
        prev = il;
    }
    // Skip variable-length prompt records and any older requests. Verify every layer of the suffix below.
    constexpr long payload = steps*layers*(3 + width)*4;
    require(!fseek(trace, -payload, SEEK_END) && ftell(trace) >= 200 + layers*(3 + 2*width)*4);
    std::vector<int> last(n_keys, -1), reads(40);
    std::set<int> tokens;
    int unique = 0, first = 0, new_token = 0, gap = 0, late = 0;
    for (int t = 0; t < steps; ++t) {
        const int token = word(ids);
        require(token >= 0 && token < 262144);
        const bool fresh = tokens.insert(token).second;
        for (int il : order) {
            require(word(trace) == il && word(trace) == width && word(trace) == width);
            int32_t row[width];
            for (int32_t & e : row) {
                e = word(trace);
                require(e >= 0 && e < 512);
                const int key = il*512 + e;
                const bool miss = c.slots[key] == gpu_slots && c.directory[key] < 0;
                if (miss) {
                    ++reads[il];
                    first += last[key] < 0;
                    new_token += fresh;
                    gap += last[key] >= 0 && t - last[key] >= 65 && t - last[key] <= 256;
                    late += t >= 127;
                }
                require(last[key] != t);
                unique += last[key] < 0;
                last[key] = t;
            }
            c.access(il, row, 1);
        }
    }
    const int final_id = word(ids);
    require(final_id >= 0 && final_id < 262144 && fgetc(ids) == EOF);
    fclose(trace);
    fclose(ids);
    printf("tokens=%zu pairs=%d reads=%d first=%d new_token=%d gap65_256=%d MB=%.3f after128=%.3f\n",
           tokens.size(), unique, c.reads, first, new_token, gap, mb*c.reads/steps, mb*late/(steps - 127));
    for (int il : order) {
        printf("layer=%d reads=%d MB=%.3f\n", il, reads[il], mb*reads[il]/steps);
    }
    return 0;
} catch (const std::exception & e) {
    fprintf(stderr, "n33-locality: %s\n", e.what());
    return 1;
}
