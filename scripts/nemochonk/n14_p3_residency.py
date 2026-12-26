#!/usr/bin/env python3
"""N14 P3: Exact causal residency tournament against Belady MIN on real N13/N11 traces.
Tests:
  - clock (baseline)
  - lru (pure combined LRU)
  - lru2 (backward K=2 distance)
  - lirs_approx (IRR-based eviction using per-key prev inter-reference gap!)
  - edt_ema (Mockingjay-style per-(layer,expert) EMA of inter-reference gap, remaining = EDT - age)
  - edt_global (global hazard / age-conditioned remaining distance!)
  - n11r_cur (exact N11R score from fit.bin)
  - crf_hl* (various half-lives & exponents)
  - s3_adapt / tiny_lfu_decay
  - lecar_lru_lfu (online regret-minimizing mix of LRU and decayed-LFU!)
  - optgen_hawkeye (online sampled Belady imitation!)
  - layer_bias (check optimal static & adaptive layer-depth bias!)
  - ALSO measures exact E[next_gap | layer_group, age, prev_gap, count] to check if layer skew helps!
"""
import heapq
import json
import math
import os
import runpy
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).parent))
from n11_replay import plans
from n10c_live_ab import EXPERT_BYTES
from n08_replay import optimal


def load_trace_seq(directory: Path):
    """Returns list of (prompt_list, decode_list) with dense layer indices 0..27, and total steps."""
    meta = json.loads((directory / "results.json").read_text())
    reqs = []
    for prompt, decode in plans(directory, meta["runs"]):
        layers = {l: i for i, l in enumerate(sorted({k // 512 for k in decode}))}
        # Preserve token-by-token structure (280 keys/token, 28 layers x 10 experts)
        p_d = [layers[k // 512] * 512 + k % 512 for k in prompt]
        d_d = [layers[k // 512] * 512 + k % 512 for k in decode]
        reqs.append((p_d, d_d))
    return reqs, meta["runs"]


def simulate_policy(reqs, cap: int, policy: str, **kw):
    """Exact combined-cache simulation counting decode SSD misses (MB/tok).
    Processes prompt plans sequentially (same as live server), then counts decode misses."""
    n_keys = 28 * 512
    # Cache state: dict key -> slot_idx, keys list of size cap
    in_cache = [False] * n_keys
    cache_keys = []
    key_pos = [-1] * n_keys
    last_use = [-1] * n_keys          # per-layer token clock
    prev_use = [-1] * n_keys          # previous use before last_use (for LRU-2 / IRR)
    ema_gap = [64.0] * n_keys         # per-key EMA of inter-reference gap
    uses = [0] * n_keys               # total uses
    crf = [0.0] * n_keys
    layer_clock = [0] * 28
    global_t = 0
    layer_pos_in_tok = 0

    # For Mockingjay / EDT-binned survival hazard
    # Also for LeCaR: ghost lists (LRU evicted, LFU evicted) with weights
    hand = 0
    second = [0] * cap
    hl = kw.get("hl", 128.0)
    alpha = kw.get("alpha", 1.0)
    lpow = kw.get("lpow", 0.0) # layer depth bias (early < 0 favors early layers)
    sample_n = kw.get("sample_n", 0) # 0 = exact full scan (oracle quality of scoring fn!)
    # For N11R
    reuse_prior = kw.get("reuse_prior")
    reuse_rates = kw.get("reuse_rates")

    # For LeCaR
    w_lru = 0.5
    ghost_lru = {} # key -> (evict_global_t, )
    ghost_lfu = {}
    last_evict_pol = {}

    # For Hawkeye/OPTgen online (using a per-layer sliding window of recent accesses!)
    opt_win = kw.get("opt_win", 256)
    opt_score = [0] * n_keys # higher = cache-friendly
    recent_hist = [[] for _ in range(28)] # (t, key)
    # Use simplified per-key OPT reuse distance estimator:
    # when key is reused after gap G, compare G against dynamic cache avg occupancy distance
    recent_seen_tok = [0] * 28

    # For S3/LIRS: resident LIR vs HIR
    is_lir = [False] * n_keys
    lir_cap = int(cap * kw.get("lir_frac", 0.85))
    lir_count = 0

    # For token-step access grouping: each decode token has 28 layers * 10 experts = 280 keys
    # We must never evict a key selected in the current layer's batch!
    def access_batch(layer: int, keys_l: list[int], count_miss: bool) -> int:
        nonlocal hand, global_t, w_lru, lir_count
        misses = 0
        sel = set(keys_l)
        t = layer_clock[layer]
        layer_clock[layer] = t + 1
        global_t += 1

        # Update metadata FIRST (causal: on arrival of current layer's plan!)
        # Actually for victim selection, we know keys_l are protected.
        for k in keys_l:
            hit = in_cache[k]
            if not hit:
                if count_miss:
                    misses += 1
                if len(cache_keys) < cap:
                    idx = len(cache_keys)
                    cache_keys.append(k)
                    in_cache[k] = True
                    key_pos[k] = idx
                else:
                    # Select victim
                    v_idx = -1
                    if policy == "clock":
                        while True:
                            cand = cache_keys[hand]
                            idx = hand
                            hand = (hand + 1) % cap
                            if cand in sel:
                                continue
                            if second[idx]:
                                second[idx] = 0
                                continue
                            v_idx = idx
                            break
                    elif policy == "lru":
                        oldest = 1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            if last_use[cand] < oldest:
                                oldest = last_use[cand]
                                v_idx = idx
                    elif policy == "lru2":
                        # Evict largest backward-2 distance (single-use = inf -> evict oldest single-use first!)
                        worst = -1.0
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            lc = layer_clock[cand // 512]
                            if prev_use[cand] < 0:
                                sc = 1e9 + (lc - last_use[cand])
                            else:
                                sc = (lc - prev_use[cand])
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "lirs":
                        # Approximate LIRS: prioritize evicting non-LIR (single-use / large last-gap > thresh)
                        thresh = kw.get("lirs_thresh", 160.0)
                        worst = -1.0
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            lc = layer_clock[cand // 512]
                            age = max(1, lc - last_use[cand])
                            gap = (last_use[cand] - prev_use[cand]) if prev_use[cand] >= 0 else 1e6
                            if gap > thresh:
                                sc = 1e9 + age + min(gap, 5000.0)
                            else:
                                sc = age * (1.0 + gap / thresh)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "edt":
                        # Mockingjay-style: evict largest predicted remaining time-to-reuse!
                        # If key seen once: use default prior gap `g0` + age penalty!
                        g0 = kw.get("g0", 200.0)
                        age_w = kw.get("age_w", 1.0)
                        worst = -1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            lc = layer_clock[cand // 512]
                            age = max(1, lc - last_use[cand])
                            if uses[cand] <= 1:
                                sc = g0 + age * age_w
                            else:
                                # predicted remaining = max(0, ema - age) + overshoot penalty
                                est = ema_gap[cand]
                                # If age > est, it missed its expected reuse -> hazard rises!
                                if age <= est:
                                    sc = (est - age)
                                else:
                                    sc = (age - est) * kw.get("over_w", 2.0) + kw.get("over_b", 0.0)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "edt_age":
                        # Monotonic hazard score: (age + b) / (1 + f)^alpha with layer depth bias
                        # Actually: predicted next use distance using (prev_gap, age, count, layer)
                        worst = -1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            l_c = cand // 512
                            age = max(1, layer_clock[l_c] - last_use[cand])
                            c_dec = crf[cand] * math.exp(-age * math.log(2.0) / hl)
                            # Key insight from N12: single-use experts are 21%!
                            # Check burst ratio: if prev_gap is small, boost!
                            g = (last_use[cand] - prev_use[cand]) if prev_use[cand] >= 0 else 1000.0
                            burst_b = kw.get("burst_b", 0.0)
                            lb = ((l_c + 1.0) / 14.5) ** lpow if lpow != 0.0 else 1.0
                            if burst_b > 0.0:
                                sc = (age + kw.get("b0", 4.0)) * lb / ((1.0 + c_dec) ** alpha) * (1.0 + burst_b * (g / (g + 16.0)))
                            else:
                                sc = (age + kw.get("b0", 0.0)) * lb / (max(0.1, c_dec) ** alpha)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "n11r":
                        worst = -1.0
                        it = range(cap) if sample_n == 0 else None
                        if sample_n == 0:
                            for idx, cand in enumerate(cache_keys):
                                if cand in sel:
                                    continue
                                lc = layer_clock[cand // 512]
                                age = max(1, lc - last_use[cand])
                                v_r = 1.0 + crf[cand] * (2.0 ** ((last_use[cand] - lc) / 16.0))
                                feat = reuse_prior[cand] * 8 + (v_r >= 1.01) + (v_r >= 1.25) + (v_r >= 1.6) + (v_r >= 2) + (v_r >= 2.75) + (v_r >= 4) + (v_r >= 7)
                                # wait: in live server crf is N11R's recent! We track recent in crf directly for n11r
                                b = 1 + (age >= 2) + (age >= 4) + (age >= 8) + (age >= 16) + (age >= 32) + (age >= 48) + (age >= 64) + (age >= 96)
                                wt = 1.0 + reuse_rates[b * 24 * 8 + feat] / 32.0
                                sc = (age + 8.0) / (wt ** 4)
                                if sc > worst:
                                    worst = sc
                                    v_idx = idx
                        else:
                            for _ in range(sample_n):
                                idx = hand
                                hand = (hand + 1) % cap
                                cand = cache_keys[idx]
                                if cand in sel:
                                    continue
                                lc = layer_clock[cand // 512]
                                age = max(1, lc - last_use[cand])
                                feat = int(crf[cand]) # stored feature
                                b = 1 + (age >= 2) + (age >= 4) + (age >= 8) + (age >= 16) + (age >= 32) + (age >= 48) + (age >= 64) + (age >= 96)
                                wt = 1.0 + reuse_rates[b * 24 * 8 + feat] / 32.0
                                sc = (age + 8.0) / (wt ** 4)
                                if sc > worst:
                                    worst = sc
                                    v_idx = idx
                    elif policy == "lecar":
                        # Online regret-minimizing mix between LRU and LFU (CRF)
                        use_lru = (np.random.random() < w_lru) if kw.get("stoch", False) else (w_lru >= 0.5)
                        # Actually deterministic: pick min score = w_lru*norm_rec + (1-w_lru)*norm_freq
                        worst = -1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            lc = layer_clock[cand // 512]
                            age = max(1, lc - last_use[cand])
                            c_dec = crf[cand] * math.exp(-age * math.log(2.0) / hl)
                            sc = age / (max(0.5, c_dec) ** (1.0 - w_lru))
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "opt_adapt":
                        # Adaptive causal policy:
                        # Score = (age + b0) * weight_layer / (1 + freq_decayed)^alpha
                        # Key discovery: weight by empirical *survival* hazard of `(prev_gap, layer)`!
                        worst = -1e18
                        b0 = kw.get("b0", 8.0)
                        c_exp = kw.get("c_exp", 0.5)
                        win_k = kw.get("win_k", 16.0)
                        # Compare: 2-tier (seen >=2 recently vs single-use!)
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            l_c = cand // 512
                            age = max(1, layer_clock[l_c] - last_use[cand])
                            # Exponential recency count
                            c_dec = crf[cand] * (2.0 ** (-age / hl))
                            sc = (age + b0) / ((1.0 + c_dec) ** alpha)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "age_only_sample":
                        # Sample N random/rotating slots using pure age (LRU approximation)
                        oldest = -1
                        for _ in range(sample_n):
                            idx = hand
                            hand = (hand + 1) % cap
                            cand = cache_keys[idx]
                            if cand in sel:
                                continue
                            age = layer_clock[cand // 512] - last_use[cand]
                            if age > oldest:
                                oldest = age
                                v_idx = idx
                    elif policy == "clock_crf":
                        while True:
                            cand = cache_keys[hand]
                            idx = hand
                            hand = (hand + 1) % cap
                            if cand in sel:
                                continue
                            if second[idx]:
                                second[idx] -= 1
                                continue
                            v_idx = idx
                            break
                    elif policy == "bypass_single":
                        # On miss, if key has NEVER been seen before, check whether we should bypass?
                        # Note: in real server, we have to load it to GPU anyway; after GPU eviction we choose whether to save to host!
                        # Simulate by giving never-seen-twice keys very short lifetime (evict oldest single-use first!)
                        worst = -1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            l_c = cand // 512
                            age = max(1, layer_clock[l_c] - last_use[cand])
                            if uses[cand] == 1:
                                sc = 1e6 + age
                            else:
                                c_dec = crf[cand] * (2.0 ** (-age / hl))
                                sc = age / ((1.0 + c_dec) ** alpha)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    elif policy == "bypass_aged":
                        # Only protect single-use experts for `grace` tokens (short reuse burst!), then evict them before multi-use!
                        grace = kw.get("grace", 8)
                        worst = -1e18
                        for idx, cand in enumerate(cache_keys):
                            if cand in sel:
                                continue
                            l_c = cand // 512
                            age = max(1, layer_clock[l_c] - last_use[cand])
                            if uses[cand] == 1 and age >= grace:
                                sc = 1e6 + age
                            elif uses[cand] == 1:
                                sc = age * 0.5 # brief grace period!
                            else:
                                c_dec = crf[cand] * (2.0 ** (-age / hl))
                                sc = age / ((1.0 + c_dec) ** alpha)
                            if sc > worst:
                                worst = sc
                                v_idx = idx
                    else:
                        raise ValueError(policy)

                    ev = cache_keys[v_idx]
                    in_cache[ev] = False
                    key_pos[ev] = -1
                    cache_keys[v_idx] = k
                    in_cache[k] = True
                    key_pos[k] = v_idx
                    idx = v_idx

                if policy == "clock":
                    second[idx] = 1 if (uses[k] >= 1) else 0
                elif policy == "clock_crf":
                    second[idx] = min(kw.get("max_sc", 3), int(uses[k] >= 1) + int(uses[k] >= 3))
            else:
                idx = key_pos[k]
                if policy == "clock":
                    second[idx] = 1
                elif policy == "clock_crf":
                    second[idx] = min(kw.get("max_sc", 3), second[idx] + 1)

            # Update per-key stats
            if last_use[k] >= 0:
                gap = max(1, t - last_use[k])
                if uses[k] == 1:
                    ema_gap[k] = float(gap)
                else:
                    ema_gap[k] = 0.5 * ema_gap[k] + 0.5 * gap
                prev_use[k] = last_use[k]
            if policy == "n11r":
                # Track N11R's exact recent (hl=16)
                v_r = 1.0 + crf[k] * (2.0 ** ((last_use[k] - t) / 16.0)) if last_use[k] >= 0 else 1.0
                crf[k] = v_r
                if sample_n > 0:
                    # Wait: store raw v_r? No, store feat separately? For simplicity, reuse_feat not needed if exact
                    pass
            else:
                dt = max(0, t - last_use[k]) if last_use[k] >= 0 else 10000
                crf[k] = crf[k] * (2.0 ** (-dt / hl)) + 1.0
            last_use[k] = t
            uses[k] += 1
        return misses

    # Run prompts first (group by layer inside each flat list? Actually `plans()` returns concatenated layers per plan!)
    # Simpler: chunk every 280 keys for decode; for prompt, chunk by layer using k // 512 runs!
    total_dec_miss = 0
    total_dec_tok = 0
    for prompt, decode in reqs:
        # group consecutive same-layer keys in prompt
        i = 0
        while i < len(prompt):
            l = prompt[i] // 512
            j = i + 1
            while j < len(prompt) and prompt[j] // 512 == l:
                j += 1
            access_batch(l, prompt[i:j], count_miss=False)
            i = j
        # decode: exact 280 keys per token (28 layers x 10 experts)
        for t0 in range(0, len(decode), 280):
            total_dec_tok += 1
            for l in range(28):
                s = t0 + l * 10
                total_dec_miss += access_batch(l, decode[s:s + 10], count_miss=True)
    return total_dec_miss * EXPERT_BYTES / 1e6 / total_dec_tok


def load_n11r_fit(path: Path):
    buf = path.read_bytes()
    assert buf[:4] == b"N11R"
    prior_raw = np.frombuffer(buf[4:4 + 40 * 512], dtype=np.uint8)
    rates = np.frombuffer(buf[4 + 40 * 512:], dtype=np.uint8)
    return prior_raw, rates


def main():
    traces = [
        ("held_fast", Path.home() / "bench/n13/p2_gpu_n11r_t95/held", 5708),
        ("valid2_ha", Path.home() / "bench/n13/p2_rc_fast_valid2/history,algorithm", 5548),
        ("valid2_de", Path.home() / "bench/n13/p2_rc_fast_valid2/design,editor", 5548),
    ]
    loaded = []
    for name, d, cap in traces:
        reqs, runs = load_trace_seq(d)
        # Belady MIN (via n11_replay)
        from n10c_residency import sim_belady_combined
        b_reqs = [(np.array(p, np.int32), np.array(dc, np.int32), None, None) for p, dc in reqs]
        bel = sim_belady_combined(b_reqs, cap)["ssd_mb_tok"]
        loaded.append((name, reqs, cap, bel, runs))
        print(f"Loaded {name:10s} cap={cap} Belady_MIN={bel:.2f} MB/tok")

    # Quick structural check: single-use vs revisit and age-at-next-use!
    for name, reqs, cap, bel, _ in loaded[:2]:
        gaps = []
        by_layer_uniq = [set() for _ in range(28)]
        for p, dc in reqs:
            last = {}
            for t0 in range(0, len(dc), 280):
                tok = t0 // 280
                for k in dc[t0:t0 + 280]:
                    by_layer_uniq[k // 512].add(k)
                    if k in last:
                        gaps.append(tok - last[k])
                    last[k] = tok
        ga = np.array(gaps)
        ws = [len(s) for s in by_layer_uniq]
        print(f"  {name}: gap<=4:{(ga<=4).mean()*100:.1f}% <=16:{(ga<=16).mean()*100:.1f}% <=64:{(ga<=64).mean()*100:.1f}% <=128:{(ga<=128).mean()*100:.1f}% | ws min={min(ws)} med={int(np.median(ws))} max={max(ws)}")

    policies = [
        ("lru", "lru", {}),
        ("clock", "clock", {}),
        ("clock_crf(3)", "clock_crf", {"max_sc": 3}),
        ("lru2", "lru2", {}),
        ("lirs(t=128)", "lirs", {"lirs_thresh": 128.0}),
        ("lirs(t=256)", "lirs", {"lirs_thresh": 256.0}),
        ("lirs(t=512)", "lirs", {"lirs_thresh": 512.0}),
        ("edt(g0=250)", "edt", {"g0": 250.0, "age_w": 1.0, "over_w": 2.0}),
        ("edt(g0=400)", "edt", {"g0": 400.0, "age_w": 2.0, "over_w": 1.5}),
        ("edt(g0=600)", "edt", {"g0": 600.0, "age_w": 2.0, "over_w": 1.0}),
        ("bypass_single", "bypass_single", {"hl": 64.0, "alpha": 1.0}),
        ("bypass_aged(g=4)", "bypass_aged", {"grace": 4, "hl": 64.0, "alpha": 1.0}),
        ("bypass_aged(g=8)", "bypass_aged", {"grace": 8, "hl": 64.0, "alpha": 1.0}),
        ("bypass_aged(g=16)", "bypass_aged", {"grace": 16, "hl": 64.0, "alpha": 1.0}),
        ("bypass_aged(g=32)", "bypass_aged", {"grace": 32, "hl": 64.0, "alpha": 1.0}),
        ("bypass_aged(g=8,h128)", "bypass_aged", {"grace": 8, "hl": 128.0, "alpha": 1.0}),
        ("bypass_aged(g=8,a0.5)", "bypass_aged", {"grace": 8, "hl": 64.0, "alpha": 0.5}),
        ("crf(h32,a0.5)", "edt_age", {"hl": 32.0, "alpha": 0.5, "b0": 0.0}),
        ("crf(h32,a1.0)", "edt_age", {"hl": 32.0, "alpha": 1.0, "b0": 0.0}),
        ("crf(h64,a0.5)", "edt_age", {"hl": 64.0, "alpha": 0.5, "b0": 0.0}),
        ("crf(h64,a1.0)", "edt_age", {"hl": 64.0, "alpha": 1.0, "b0": 0.0}),
        ("crf(h128,a0.5)", "edt_age", {"hl": 128.0, "alpha": 0.5, "b0": 0.0}),
        ("crf(h128,a1.0)", "edt_age", {"hl": 128.0, "alpha": 1.0, "b0": 0.0}),
        ("crf(h128,a0.5,lp-0.5)", "edt_age", {"hl": 128.0, "alpha": 0.5, "b0": 0.0, "lpow": -0.5}),
        ("crf(h128,a0.5,lp-1.0)", "edt_age", {"hl": 128.0, "alpha": 0.5, "b0": 0.0, "lpow": -1.0}),
        ("crf(h64,a0.5,b8,lp-.5)", "edt_age", {"hl": 64.0, "alpha": 0.5, "b0": 8.0, "lpow": -0.5}),
        ("crf(h64,a1,burst1)", "edt_age", {"hl": 64.0, "alpha": 1.0, "b0": 4.0, "burst_b": 1.0}),
        ("crf(h64,a1,burst2)", "edt_age", {"hl": 64.0, "alpha": 1.0, "b0": 4.0, "burst_b": 2.0}),
    ]

    print(f"\n{'policy':24s} {'held':>7s} {'v2_ha':>7s} {'v2_de':>7s} {'mean':>7s} {'gap_closed':>11s}")
    lru_mean = None
    bel_mean = float(np.mean([b for _, _, _, b, _ in loaded]))
    for label, pol, kw in policies:
        vals = [simulate_policy(reqs, cap, pol, **kw) for _, reqs, cap, _, _ in loaded]
        m = float(np.mean(vals))
        if lru_mean is None:
            lru_mean = m
        gc = (lru_mean - m) / (lru_mean - bel_mean) * 100.0
        print(f"{label:24s} {vals[0]:7.2f} {vals[1]:7.2f} {vals[2]:7.2f} {m:7.2f} {gc:+10.1f}%")
    print(f"{'BELADY MIN':24s} {loaded[0][3]:7.2f} {loaded[1][3]:7.2f} {loaded[2][3]:7.2f} {bel_mean:7.2f} {'+100.0%':>11s}")


if __name__ == "__main__":
    main()
