#pragma once

#include <cstdint>
#include <string>

namespace ink2oracle {

constexpr int ORACLE_H = 2304;
constexpr int ORACLE_NE = 128;
constexpr int ORACLE_NL = 6;
constexpr int ORACLE_TOPK = 8;
constexpr int ORACLE_PF_MAX = 32;

// Mapped pinned host memory shared between GPU tap/plan kernels and CPU workers.
struct OraclePlan {
    volatile uint32_t ready_seq;
    int32_t n_cand;
    float evict_bonus_floor;
    int32_t pad;
    uint16_t cand_key[ORACLE_PF_MAX];   // global expert key: layer * ORACLE_NE + expert
    float cand_prob[ORACLE_PF_MAX];
    float layer_bonus[ORACLE_NL * ORACLE_NE];
};

struct OracleHostIO {
    // GPU -> Host tap payloads
    uint16_t coda_h0[ORACLE_H];
    uint16_t coda_h1[ORACLE_H];
    uint8_t pre_ids_for_coda[ORACLE_NL][ORACLE_TOPK];
    uint32_t coda_res_bits[ORACLE_NL * 4];
    uint32_t coda_have_res;
    int32_t coda_pos;
    volatile uint32_t coda_seq;

    uint16_t pre_h[ORACLE_H];
    uint8_t coda_ids_hist[ORACLE_NL][ORACLE_TOPK];
    uint8_t pre_ids_hist[ORACLE_NL][ORACLE_TOPK];
    uint32_t pre_res_bits[ORACLE_NL * 4];
    uint32_t pre_have_res;
    int32_t pre_pos;
    volatile uint32_t pre_seq;

    // Host -> GPU prefetch plans
    OraclePlan plan_coda;
    OraclePlan plan_pre;
};

struct OracleConfig {
    bool enable_coda = true;
    bool enable_pre = true;
    float tau_pre = 0.22f;
    float tau_coda_nv = 0.22f;
    float tau_coda_mx = 0.22f;
    float evict_bonus_w = 2.0f;
    int coda_tap1 = 1; // 1 for tap0+1 (7.0 ms), 3 for tap0+3 (3.5 ms)
    size_t max_pre_bytes = 10ull * 4478976ull;
    size_t max_coda_bytes = 128ull << 20;
    int threads = 5;
    std::string coda_path = "/home/zyxciss/fluxaeros-data/phase2_oracle_data/best_coda_tap01_i8.bin";
    std::string pre_path = "/home/zyxciss/fluxaeros-data/phase2_oracle_data/best_pre_tap6_i8.bin";
};

struct OracleCpuStats {
    uint64_t coda_runs = 0;
    uint64_t pre_runs = 0;
    double coda_us_sum = 0.0;
    double pre_us_sum = 0.0;
    uint64_t coda_cand_sum = 0;
    uint64_t pre_cand_sum = 0;
    uint64_t coda_hist_useful = 0;
    uint64_t coda_hist_total = 0;
    uint64_t pre_hist_useful = 0;
    uint64_t pre_hist_total = 0;
    bool vnni_active = false;
    size_t weight_bytes = 0;
};

class ConveyorRuntime {
  public:
    ConveyorRuntime();
    ~ConveyorRuntime();

    bool init(const OracleConfig & cfg, OracleHostIO * io, const float * router_bias_12x128);
    void shutdown();

    void request_begin();
    void request_end();
    void reset_stats();
    OracleCpuStats get_stats() const;
    int coda_tap_index() const { return cfg_.coda_tap1; }
    bool coda_enabled() const;
    bool pre_enabled() const;

  private:
    struct Impl;
    Impl * impl_ = nullptr;
    OracleConfig cfg_;
};

} // namespace ink2oracle
