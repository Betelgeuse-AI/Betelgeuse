// N32 Nano checkpoint, clean N25 policy, final 512-output continuation. No model or GPU needed.
#include "n33-saved.h"

#include <array>
#include <cstdio>
#include <cstring>
#include <set>

static constexpr int steps = 511;
static constexpr int layers = 28;
static constexpr int width = 10;
static constexpr double mb = BEL_NEMO_EXPERT_BYTES / 1e6;

using n33::require;
using n33::word;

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
    n33::seed(manifest, c);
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
