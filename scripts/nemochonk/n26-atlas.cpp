// CPU replay worker for n26_atlas.py. All keys include the physical block ID.
#include "n24-replay.h"
#include "n26-atlas.h"
#include "n33-saved.h"

#include <chrono>
#include <iostream>
#include <list>
#include <memory>
#include <numeric>
#include <set>

static constexpr int top = atlas::top;
static constexpr int layers = atlas::blocks;
static constexpr int width = atlas::width;
static constexpr int routes = top * layers;
using ids = std::vector<int>;
static_assert(sizeof(int) == 4);

static ids read_ids(int n, int limit) {
    ids a(n);
    if (!std::cin.read(reinterpret_cast<char *>(a.data()), sizeof(int) * n) ||
            std::any_of(a.begin(), a.end(), [limit](int x) { return x < 0 || x >= limit; })) {
        throw std::runtime_error("Invalid replay input");
    }
    return a;
}

// One next-use ticket per key. With mandatory staging, protect the entire active set before inserting it.
struct reference {
    const ids & seq;
    ids first, next, oracle;

    explicit reference(const ids & seq) : seq(seq), first(n_keys), next(seq.size()) {
        std::iota(first.begin(), first.end(), int(seq.size()));
        for (int i = int(seq.size()) - 1; i >= 0; --i) {
            next[i] = first[seq[i]];
            first[seq[i]] = i;
        }
        for (int i = 0; i < int(seq.size()); ++i) {
            if (first[seq[i]] == i) {
                oracle.push_back(seq[i]);
            }
        }
    }

    int minimum(int capacity, const ids & initial, int seeds, bool bypass = false) const {
        std::set<int> tickets;
        for (int i = 0; i < std::min(seeds, int(initial.size())); ++i) {
            tickets.insert(first[initial[i]]);
        }
        const int stride = bypass ? 1 : top;
        int misses = 0;
        for (int i = 0; i < int(seq.size()); i += stride) {
            for (int j = i; j < i + stride; ++j) {
                misses += !tickets.erase(j);
            }
            if (!bypass) {
                while (int(tickets.size()) > capacity - top) {
                    tickets.erase(std::prev(tickets.end()));
                }
            }
            for (int j = i; j < i + stride; ++j) {
                tickets.insert(next[j]);
            }
            if (int(tickets.size()) > capacity) {
                tickets.erase(std::prev(tickets.end()));
            }
        }
        return misses;
    }

    int lru(int capacity, const ids & initial) const {
        std::list<int> stack(initial.begin(), initial.end());
        std::vector<std::list<int>::iterator> pos(n_keys, stack.end());
        for (auto it = stack.begin(); it != stack.end(); ++it) {
            pos[*it] = it;
        }
        int misses = 0;
        for (int k : seq) {
            if (pos[k] != stack.end()) {
                stack.erase(pos[k]);
            } else {
                ++misses;
                if (int(stack.size()) == capacity) {
                    pos[stack.back()] = stack.end();
                    stack.pop_back();
                }
            }
            stack.push_front(k);
            pos[k] = stack.begin();
        }
        return misses;
    }

    int first_capacity(double target_mb, int seeds) const {
        int lo = top - 1;
        int hi = layers * width + 1;
        while (lo + 1 < hi) {
            const int k = (lo + hi) / 2;
            const int m = minimum(k, oracle, std::min(k, seeds));
            if (m * 3.342336 <= target_mb * (seq.size() / routes)) {
                hi = k;
            } else {
                lo = k;
            }
        }
        return hi;
    }
};

struct cache : n24_cache {
    std::vector<float> values = std::vector<float>(n_keys);
    std::vector<double> scores = std::vector<double>(n_keys);
    ids scored = ids(n_keys, -1);
    ids evicted = ids(n_keys);
    int step = 0;
    int hand = 0;
    int rejected = 0;
    enum rule { ANCHOR, LEASE, RECENT, STABLE, RULES };
    rule active = ANCHOR;
    bool admission = true;
    bool sampled = false;

    using n24_cache::n24_cache;

    // Each metadata shadow must own its directory, state and callback pointers.
    cache(const cache & source) : n24_cache(source) {
        for (int l = 0; l < 40; ++l) {
            lru.slot_map[l] = slots.data() + l * width;
        }
        lru.victim_ctx = &reuse;
    }

    void seed(int key, bool gpu) {
        const int layer = lru.key_layer(key);
        reuse.seed_key(key, 0, 1);
        if (gpu) {
            const int slot = lru.n_filled++;
            slots[key] = slot;
            lru.key_of[slot] = key;
            lru.crf[key] = 1;
            lru.last_use[key] = 0;
            lru.move(slot, lru.class_of(key));
        } else {
            n24_cache::reserve(layer, key);
        }
    }

    double loss(int key) {
        if (active == LEASE) {
            return values[key];
        }
        const int age = int(lru.clock[lru.key_layer(key)] - reuse.state[key].last);
        if (active == RECENT) {
            return -age;
        }
        if (active == STABLE) {
            return (0.25 + reuse.slow_ema[key] * std::exp2(-age / 128.0)) / std::sqrt(16 + age);
        }
        // Horizon weights can change at other layers. Only cache legacy scores.
        const int t = int(lru.clock[lru.key_layer(key)]);
        if (reuse.horizon || reuse.sentinel || scored[key] != t) {
            scored[key] = t;
            scores[key] = -reuse.host_eviction_score(lru, key);
        }
        return scores[key];
    }

    void reserve(int layer, int key) override {
        if (!free_slots.empty()) {
            n24_cache::reserve(layer, key);
            return;
        }
        const int size = int(keys.size());
        const bool rotate = sampled || active != ANCHOR;
        const int count = reuse.sentinel ? llama_nemo_sentinel::probes : reuse.horizon ? llama_nemo_horizon::probes : 128;
        const int probes = rotate ? std::min(size, count) : size;
        int dst = -1;
        double worst = 0;
        for (int i = 0; i < probes; ++i) {
            const int slot = rotate ? hand : i;
            if (rotate && ++hand == size) {
                hand = 0;
            }
            if (!lru.is_selected(layer, keys[slot])) {
                const double cost = loss(keys[slot]);
                if (dst == -1 || cost < worst) {
                    worst = cost;
                    dst = slot;
                }
            }
        }
        if (dst == -1) {
            throw std::runtime_error("No host victim");
        }
        const bool bypass = reuse.sentinel && !lru.is_selected(layer, key) && loss(key) <= worst;
        if (bypass || (active != ANCHOR && admission && loss(key) < worst)) {
            ++rejected;
            return;
        }
        const int old = keys[dst];
        if (reuse.horizon) {
            reuse.horizon->evict(old);
        }
        if (slots[old] == gpu_slots) {
            evicted[old] = step;
        }
        directory[old] = -1;
        directory[key] = dst;
        keys[dst] = key;
    }
};

// Compare actual completed windows. Change the ranking, never copy shadow residency.
struct tournament {
    std::array<std::unique_ptr<cache>, cache::RULES> bank;
    std::array<double, cache::RULES> debt{};
    std::array<int, cache::RULES> usage{};

    void init(const cache & source) {
        for (int i = 0; i < cache::RULES; ++i) {
            bank[i] = std::make_unique<cache>(source);
            bank[i]->active = cache::rule(i);
        }
    }

    void select(cache & current, int capacity) {
        for (int i = 0; i < cache::RULES; ++i) {
            debt[i] = std::exp2(-32.0 / 128) * debt[i] + bank[i]->reads;
            bank[i]->reads = 0;
            bank[i]->seq.clear();
        }
        const int best = int(std::min_element(debt.begin(), debt.end()) - debt.begin());
        if (debt[current.active] - debt[best] > capacity / 200.0) {
            current.active = cache::rule(best);
        }
    }
};

// One extra landing slot per independent scenario. No speculative entry changes residency.
struct delivery {
    static constexpr double service = 3.342336 / 1.60;
    static constexpr double stage = 31.0 / layers;
    static constexpr double overlap = 0.30;
    std::vector<std::array<int, top>> last = std::vector<std::array<int, top>>(n_keys);
    ids sources = ids(layers, -1);
    int pending = -1;
    int deadline = -1;
    int issued = 0;
    int useful = 0;
    int blocked = 0;
    double now = 0;
    double busy = 0;
    double baseline = 0;

    void step(int index, int horizon, int layer, const ids & row, const ids & missing, const cache & c) {
        const int source = layer * width + row[0];
        const int past = sources[index % horizon];
        sources[index % horizon] = source;
        int demand = int(missing.size());
        baseline += stage + std::max(0.0, demand * service - overlap);
        if (deadline == index) {
            if (std::find(missing.begin(), missing.end(), pending) != missing.end()) {
                ++useful;
                --demand;
            }
            pending = -1;
        }
        if (demand) {
            blocked += busy > now;
            busy = std::max(busy, now) + demand * service;
            now = busy - overlap;
        }
        if (past >= 0) {
            for (int i = 0; i < top; ++i) {
                last[past][i] = layer * width + row[i];
            }
        }
        if (pending < 0 && last[source][0] != 0) {
            for (int key : last[source]) {
                if (c.slots[key] == gpu_slots && c.directory[key] == -1) {
                    pending = key;
                    deadline = index + horizon;
                    busy = std::max(now, busy) + service;
                    ++issued;
                    break;
                }
            }
        }
        now += stage;
    }
};

static void run(const char * fit, const std::string & mode, bool detail, bool ranked) {
    const std::set<std::string> modes = { "atlas", "delivery", "lease", "static", "solo", "always", "sample", "n11", "n24", "n25", "horizon", "sentinel" };
    if (!modes.count(mode)) {
        throw std::runtime_error("Unknown replay policy");
    }
    const auto config = read_ids(4, 20000);
    const int capacity = config[0];
    const int seeds = std::min(config[1], capacity);
    const int batches = config[2];
    const int steps = config[3];
    const auto blocks = read_ids(layers, 40);
    const auto prior = read_ids(layers * width, 1000000);
    if (std::set<int>(blocks.begin(), blocks.end()).size() != layers || capacity < gpu_slots + width ||
            capacity > layers * width || steps < 1 || steps > 2048 || batches > 2048 || (batches && seeds)) {
        throw std::runtime_error("Invalid replay dimensions");
    }
    cache c(fit, capacity - gpu_slots);
    const bool delivery_test = mode == "delivery";
    const bool compete = mode == "atlas" || delivery_test;
    if (compete && c.reuse.slow_ema.empty()) {
        throw std::runtime_error("Expected slow EMA state (use n26_atlas.py)");
    }
    for (int b = 0; b < batches; ++b) {
        const int n = read_ids(1, 33)[0];
        if (n == 0) {
            throw std::runtime_error("Empty batch");
        }
        for (int layer : blocks) {
            c.access(layer, read_ids(top * n, width).data(), n);
        }
    }
    ids order(prior.size());
    std::iota(order.begin(), order.end(), 0);
    std::stable_sort(order.begin(), order.end(), [&](int a, int b) { return prior[a] > prior[b]; });
    for (int i = 0; i < seeds; ++i) {
        const int k = order[i];
        c.seed(blocks[k / width] * width + k % width, i < gpu_slots);
    }
    if (const char * path = std::getenv("N35_REPLAY_SAVED")) {
        if (batches || seeds || capacity < gpu_slots + 3202) {
            throw std::runtime_error("Saved placement needs an empty prefix and at least 3202 host slots");
        }
        std::unique_ptr<FILE, int (*)(FILE *)> file(std::fopen(path, "rb"), fclose);
        if (!file) throw std::runtime_error("Cannot open BEL_EXP1");
        n33::seed(file.get(), c);
    } else if (!batches) {
        for (int layer : blocks) {
            c.reuse.seed_epoch(layer, 0);
        }
    }
    ids initial;
    for (int k : c.lru.key_of) {
        if (k >= 0) {
            initial.push_back(k);
        }
    }
    const int on_gpu = int(initial.size());
    for (int k : c.keys) {
        if (k >= 0 && c.slots[k] == gpu_slots) {
            initial.push_back(k);
        }
    }
    c.reads = c.uploads = c.saves = 0;
    ids last(n_keys, -1);
    for (int i = 0; i < int(c.seq.size()); ++i) {
        last[c.seq[i]] = i;
    }
    c.seq.clear();
    const auto past = c.seen;
    delivery cross, repeat;
    tournament match;
    if (compete) {
        match.init(c);
    } else if (mode == "lease" || mode == "static" || mode == "solo" || mode == "always") {
        c.active = cache::LEASE;
    }
    c.admission = mode != "always";
    c.sampled = mode == "sample" || mode == "horizon" || mode == "sentinel";
    if (mode == "sentinel") {
        if (!ranked || c.reuse.horizon) throw std::runtime_error("Sentinel needs raw router logits and no Horizon");
        auto & controller = c.reuse.sentinel.emplace(n_keys);
        for (int layer : blocks) {
            if (!std::cin.read(reinterpret_cast<char *>(controller.bias.data() + layer*width), width*sizeof(float))) {
                throw std::runtime_error("Truncated bias record");
            }
        }
    }
    if (mode == "horizon") {
        c.reuse.horizon.emplace(n_keys);
    }
    ids requested(n_keys), fetched(n_keys);
    int compulsory = 0, reread = 0, first16 = 0, first128 = 0;
    std::array<int, 7> gaps{};
    std::array<float, width> logits{};
    std::chrono::nanoseconds elapsed{};
    atlas policy(prior, mode != "solo", mode != "static");
    int first = 0;
    int cold_hits = 0;
    int cold_occupancy = 0;
    ids occupancy(layers), misses(layers);
    for (int t = 1; t <= steps; ++t) {
        c.step = t;
        ++match.usage[c.active];
        for (int l = 0; l < layers; ++l) {
            const int layer = blocks[l];
            auto row = read_ids(top, width);
            if (ranked && !std::cin.read(reinterpret_cast<char *>(logits.data()), sizeof(logits))) {
                throw std::runtime_error("Truncated rank record");
            }
            const auto start = std::chrono::steady_clock::now();
            if (ranked) {
                c.reuse.observe_logits(layer, c.lru.clock[layer] + 1, logits.data(), width);
            }
            if (compete || c.active == cache::LEASE) {
                policy.observe(t, l, row.data(), &c.values[layer * width]);
            }
            if (compete) {
                std::copy_n(&c.values[layer * width], width, &match.bank[cache::LEASE]->values[layer * width]);
                for (auto & shadow : match.bank) {
                    shadow->access(layer, row.data(), 1);
                }
            }
            ids missing;
            for (int e : row) {
                const int k = layer * width + e;
                if (detail) {
                    if (c.slots[k] == gpu_slots && c.directory[k] < 0) {
                        compulsory += !requested[k];
                        reread += fetched[k]++ > 0;
                        if (c.evicted[k]) {
                            const auto & windows = llama_nemo_horizon::windows;
                            ++gaps[std::lower_bound(windows.begin(), windows.end(), t - c.evicted[k]) - windows.begin()];
                        }
                    }
                    requested[k] = 1;
                    c.evicted[k] = 0;
                }
                if (c.slots[k] < gpu_slots) {
                    continue;
                }
                if (c.directory[k] >= 0) {
                    cold_hits += c.lru.clock[layer] - c.reuse.state[k].last >= 64;
                } else if (delivery_test) {
                    missing.push_back(k);
                }
            }
            const int before = c.reads;
            c.access(layer, row.data(), 1);
            elapsed += std::chrono::steady_clock::now() - start;
            misses[l] += c.reads - before;
            if (delivery_test) {
                if (c.reads - before != int(missing.size())) {
                    throw std::runtime_error("Demand accounting mismatch");
                }
                const int index = (t - 1) * layers + l;
                cross.step(index, 3, layer, row, missing, c);
                repeat.step(index, layers, layer, row, missing, c);
            }
        }
        if (compete && t % 32 == 0) {
            match.select(c, capacity);
        }
        if (t <= 16) {
            first16 = c.reads;
        }
        if (t <= 128) {
            first128 = c.reads;
        }
        if (t <= 127) {
            first = c.reads;
        }
        if (t > steps / 2) {
            for (int k : c.keys) {
                cold_occupancy += k >= 0 && c.lru.clock[c.lru.key_layer(k)] - c.reuse.state[k].last >= 64;
            }
            for (int l = 0; l < layers; ++l) {
                for (int e = 0; e < width; ++e) {
                    const int k = blocks[l] * width + e;
                    occupancy[l] += c.slots[k] < gpu_slots || c.directory[k] >= 0;
                }
            }
        }
    }
    if (std::cin.peek() != EOF || int(c.seq.size()) != steps * routes) {
        throw std::runtime_error("Excess data or duplicate route");
    }
    std::cout << c.reads << ' ' << c.uploads << ' ' << c.saves << ' ' << c.rejected << ' ' << first << ' ' << cold_hits << ' ' << cold_occupancy;
    for (int x : match.usage) {
        std::cout << ' ' << x;
    }
    for (int x : occupancy) {
        std::cout << ' ' << x;
    }
    for (int x : misses) {
        std::cout << ' ' << x;
    }
    std::cout << '\n';
    if (detail) {
        int occupied = c.lru.n_filled;
        for (int k : c.keys) {
            occupied += k >= 0 && c.slots[k] == gpu_slots;
        }
        if (occupied > capacity || std::accumulate(gaps.begin(), gaps.end(), 0) > c.reads || c.reads > c.uploads) {
            throw std::runtime_error("Inconsistent tier counters");
        }
        std::cout << first16 << ' ' << first128 << ' ' << compulsory << ' ' << reread << ' ' << occupied << ' ' << elapsed.count();
        for (int n : gaps) {
            std::cout << ' ' << n;
        }
        std::cout << '\n';
    }
    if (delivery_test) {
        for (auto * d : { &cross, &repeat }) {
            std::cout << d->issued << ' ' << d->useful << ' ' << d->blocked << ' ' << d->baseline / steps << ' ' << std::max(d->busy, d->now) / steps << '\n';
        }
    }
    if (mode == "atlas") {
        const reference ref(c.seq);
        int unseen = 0;
        for (int k : ref.oracle) {
            unseen += !past[k];
        }
        const int count = int(initial.size());
        const int fixed = ref.minimum(capacity, initial, count);
        const int gpu = ref.minimum(gpu_slots, initial, on_gpu);
        int cold = int(ref.oracle.size());
        for (int k : initial) {
            cold -= ref.first[k] < int(c.seq.size());
        }
        std::stable_sort(initial.begin(), initial.end(), [&](int a, int b) { return last[a] > last[b]; });
        if (fixed > c.reads || gpu > c.uploads) {
            throw std::runtime_error("Replay exceeds clairvoyant hit bound");
        }
        std::cout << count << ' ' << ref.minimum(capacity, {}, 0, true) << ' ' << ref.minimum(capacity, ref.oracle, capacity, true)
                  << ' ' << ref.minimum(capacity, {}, 0) << ' ' << ref.minimum(capacity, ref.oracle, capacity)
                  << ' ' << ref.minimum(capacity, ref.oracle, count) << ' ' << fixed << ' ' << gpu << ' ' << unseen << ' ' << cold << ' ' << ref.lru(capacity, initial);
        if (!detail && steps == 1023 && capacity == 5369) {
            for (double mb : {35.0, 25.0, 1.742 * 19, 1.742 * 9}) {
                std::cout << ' ' << ref.first_capacity(mb, layers * width) << ' ' << ref.first_capacity(mb, count);
            }
        }
        std::cout << '\n';
    }
}

static void self_test() {
    moe_cache_lru lru;
    lru.init(1, width, gpu_slots);
    llama_nemo_horizon learner(width);
    const std::vector<uint8_t> prior(width);
    const auto initial = learner.heads[0].weight;
    lru.uniq = { 4, 8 };
    for (int t = 1; t <= 4; ++t) {
        learner.rank(4, 10);
        learner.observe(lru, 0, prior, 2);
    }
    if (learner.heads[0].weight != initial) {
        throw std::runtime_error("Incomplete reuse window changed weights");
    }
    learner.evict(4);
    learner.observe(lru, 0, prior, 1);
    if (learner.heads[0].weight == initial || learner.keys[4].rescue != 1 || !std::isfinite(learner.score(4, 0, 1))) {
        throw std::runtime_error("Missing Horizon feedback");
    }
    const auto learned = learner.heads[0].weight;
    learner.prompt();
    learner.observe(lru, 0, prior, 2);
    if (learner.heads[0].weight != learned || learner.keys[4].rescue || learner.keys[4].ranked) {
        throw std::runtime_error("Reuse snapshot crossed prompt boundary");
    }

    atlas policy(ids(layers * width), true, true);
    std::array<float, width> values;
    std::array<int, top> row;
    for (int t = 1; t <= 2 * atlas::horizon; ++t) {
        std::iota(row.begin(), row.end(), t <= atlas::horizon ? 0 : top);
        for (int l = 0; l < layers; ++l) {
            policy.observe(t, l, row.data(), values.data());
        }
    }
    // The first cohort was hot at the snapshot but had zero hits in the label window.
    if (policy.model[0][0] != 0 || policy.state[0].snapshot[0] != 0 || policy.state[0].pending[0] == 0) {
        throw std::runtime_error("Misaligned feedback window");
    }
    policy.observe(2 * atlas::horizon + 1, 0, row.data(), values.data());
    if (!(policy.model[0][0] < 0)) {
        throw std::runtime_error("Stale cohort was not discounted");
    }
    ids seq(3 * top);
    std::iota(seq.begin(), seq.end(), 0);
    std::copy_n(seq.begin(), top, seq.begin() + 2 * top);
    const reference ref(seq);
    if (ref.minimum(top, {}, 0, true) != 20 || ref.minimum(top, {}, 0) != 30 ||
            ref.minimum(top, ref.oracle, top) != 20 || ref.minimum(2 * top, ref.oracle, 2 * top) != 0) {
        throw std::runtime_error("Bypass and protected MIN disagree with fixture");
    }
}

int main(int argc, char ** argv) try {
    if (argc == 2 && std::string(argv[1]) == "--self-test") {
        self_test();
        return 0;
    }
    const bool ranked = argc == 4 && std::string(argv[3]) == "--ranked";
    if (argc != 3 && !ranked && !(argc == 4 && std::string(argv[3]) == "--detail")) {
        throw std::runtime_error("Expected N11R file and policy name (use n26_atlas.py)");
    }
    std::ios::sync_with_stdio(false);
    run(argv[1], argv[2], argc == 4, ranked);
    return 0;
} catch (const std::exception & e) {
    std::cerr << e.what() << '\n';
    return 1;
}
