#!/usr/bin/env python3
"""N17 offline decode scheduler replay.

Extends n16_overlap.py with:
  1. Callback-only vs continuous SQ/CQ completion-driven submission.
  2. Late host-staging binding vs transient GPU staging pool (pre-staged H2D).
  3. Separate SSD-on-time vs H2D-on-time deadline accounting.
  4. Queue-slot separation (pending hints do not consume staging buffers).
  5. Realistic oracle-quality sweeps and explicit diagnostic-only labels.

Never injects future IDs into inference. All perfect/cross-token rows are
strictly labelled DIAGNOSTIC REPLAY and are not production performance.
"""

import argparse
import heapq
import json
import random
from collections import defaultdict
from pathlib import Path

from n10c_live_ab import EXPERT_BYTES
from n16_overlap import LAYERS, PAIR, SAVE, UP, calibrate, read_run

D2D_PAIR = PAIR / 360.0  # ~9.3 us per pair GPU-to-GPU promotion on RTX 3060


def replay_n17(
    requests,
    waits,
    horizon,
    recall,
    precision,
    host_slots=8,
    gpu_pf_slots=0,
    bandwidth=1.742,
    delay=0.06,
    cross=False,
    continuous_sq=True,
    separate_queue=True,
    callback_gap_ms=0.0,
    slack_guard_ms=0.0,
    queue_cap=32,
):
    """Simulate decode with explicit SQ/CQ, staging, H2D deadline, and queue constraints."""
    rng = random.Random(17)
    mean_k = sum(r[0] for req in requests for r in req) / max(1, sum(map(len, requests)))
    quantum = PAIR / (2.0 * bandwidth)
    h2d_half = UP / 2.0

    total_ms = 0.0
    waste_mb = 0.0
    issued_pairs = 0
    useful_pairs = 0
    ssd_ontime_pairs = 0
    h2d_ontime_pairs = 0
    partial_hits = 0
    dropped_queue = 0
    dropped_slack = 0
    exposed_h2d_ms = 0.0
    exposed_ssd_ms = 0.0
    sub_gaps_ms = 0.0

    for rows in requests:
        now = 0.0
        disk = 0.0
        dma_bus = 0.0
        # Heap items: (target_idx, -is_partial, seq, release_ms, correct, parts_done, ready_ms, h2d_ready_ms, in_gpu_pool)
        seq = 0
        pq = []
        # Staged entries by target layer idx: list of [correct, parts_done, ssd_ready_ms, h2d_ready_ms, in_gpu_pool]
        staged = defaultdict(list)
        host_used = 0
        gpu_used = 0

        def drain_spec(limit_ms, allow_until_layer_end=None):
            nonlocal seq, disk, dma_bus, host_used, gpu_used, issued_pairs, dropped_slack, sub_gaps_ms
            while pq:
                tgt, neg_part, _, rel, ok, p_done, p0_ready, p0_h2d, p0_gpu = pq[0]
                if not separate_queue and p_done == 0 and host_used >= host_slots:
                    break
                if separate_queue and p_done == 0 and host_used >= host_slots:
                    break
                start = max(disk, rel)
                if start >= limit_ms:
                    break
                if callback_gap_ms > 0.0 and not continuous_sq:
                    # Only one projection per callback boundary.
                    if start > disk and start < limit_ms:
                        sub_gaps_ms += start - disk
                    pass
                # Drop stale entries
                if tgt <= cur_i:
                    heapq.heappop(pq)
                    continue
                # Slack guard: skip starting new unbound pair if target already too close.
                if slack_guard_ms > 0.0 and p_done == 0 and allow_until_layer_end is not None:
                    est_deadline = now + (tgt - cur_i) * allow_until_layer_end
                    if start + quantum + slack_guard_ms > est_deadline:
                        heapq.heappop(pq)
                        dropped_slack += 1
                        continue
                heapq.heappop(pq)
                if p_done == 0:
                    host_used += 1
                    issued_pairs += 1
                    disk = start + quantum
                    if not separate_queue or p_done == 0:
                        pass
                    # Put into staged as 1-part; if continuous_sq, part 1 can immediately follow in pq!
                    entry = [ok, 1, disk, -1.0, False]
                    staged[tgt].append(entry)
                    # Pre-stage H2D into transient GPU pool if available.
                    if gpu_pf_slots > 0 and gpu_used < gpu_pf_slots:
                        h2d_start = max(dma_bus, disk)
                        dma_bus = h2d_start + h2d_half
                        entry[3] = dma_bus
                        entry[4] = True
                        gpu_used += 1
                    if continuous_sq:
                        seq += 1
                        heapq.heappush(pq, (tgt, -1, seq, disk, ok, 1, disk, entry[3], entry[4]))
                else:
                    # Complete part 1 of an already staged entry (matching ok and parts_done==1).
                    target_entry = None
                    for e in staged[tgt]:
                        if e[0] == ok and e[1] == 1:
                            target_entry = e
                            break
                    if target_entry is None:
                        continue
                    disk = start + quantum
                    target_entry[1] = 2
                    target_entry[2] = disk
                    if target_entry[4]:
                        h2d_start = max(dma_bus, disk)
                        dma_bus = h2d_start + h2d_half
                        target_entry[3] = dma_bus
                if not continuous_sq:
                    # Callback-only mode stops after a single unbound projection.
                    break

        for cur_i, (k, host, saves, window, post) in enumerate(rows):
            end = len(rows) if cross else (cur_i // LAYERS + 1) * LAYERS
            target = cur_i + horizon

            # Release predictions
            if cur_i == 0 and cross:
                for j in range(min(horizon, end)):
                    for _ in range(rows[j][0]):
                        seq += 1
                        heapq.heappush(pq, (j, 0, seq, 0.0, True, 0, -1.0, -1.0, False))
            elif not cross and cur_i % LAYERS == 0 and recall == 1.0:
                for j in range(cur_i + 1, min(cur_i + horizon, end)):
                    for _ in range(rows[j][0]):
                        seq += 1
                        heapq.heappush(pq, (j, 0, seq, now, True, 0, -1.0, -1.0, False))

            if horizon and target < end:
                hits = sum(rng.random() < recall for _ in range(rows[target][0]))
                rate = recall * (1.0 / precision - 1.0) * mean_k
                false = int(rate) + int(rng.random() < (rate % 1.0))
                batch = [True] * hits + [False] * false
                rng.shuffle(batch)
                for ok in batch:
                    if len(pq) >= queue_cap:
                        dropped_queue += 1
                        continue
                    seq += 1
                    heapq.heappush(pq, (target, 0, seq, now + delay, ok, 0, -1.0, -1.0, False))

            # Drop expired queued entries
            while pq and pq[0][0] <= cur_i:
                heapq.heappop(pq)

            # Bind staged entries for current layer cur_i
            bound = staged.pop(cur_i, [])
            for e in bound:
                host_used -= 1
                if e[4]:
                    gpu_used -= 1

            # In callback-only mode, also promote half-ready hits only at bind time (as N16 did).
            dma = max(now, dma_bus) if False else now
            dma_base = now + host * UP + saves * SAVE
            dma = dma_base
            remaining_parts = 2 * k
            pair_h2d_exposed = 0.0
            for ok, parts, ssd_ready, h2d_ready, in_gpu_pool in bound:
                if not ok:
                    waste_mb += parts * PAIR / 2.0
                    continue
                useful_pairs += 1
                if parts == 1:
                    partial_hits += 1
                if parts == 2 and ssd_ready <= now:
                    ssd_ontime_pairs += 1
                if parts == 2 and in_gpu_pool and h2d_ready <= now + window:
                    h2d_ontime_pairs += 1
                elif parts == 2 and not in_gpu_pool and ssd_ready + UP <= now + window:
                    # Late H2D still fits inside pre-consumer window only if dma_base doesn't push it past.
                    if max(dma, ssd_ready) + UP <= now + window:
                        h2d_ontime_pairs += 1
                remaining_parts -= parts
                if in_gpu_pool:
                    # Payload already in transient GPU slot: pay only fast D2D promotion (or 0 for direct read).
                    ready_on_gpu = max(now, h2d_ready)
                    prev_dma = dma
                    dma = max(dma, ready_on_gpu) + (parts / 2.0) * D2D_PAIR
                    if parts == 2 and h2d_ready > now:
                        pair_h2d_exposed += max(0.0, h2d_ready - now)
                else:
                    prev_dma = dma
                    dma = max(dma, ssd_ready) + parts * h2d_half
                    pair_h2d_exposed += parts * h2d_half

            exposed_h2d_ms += max(0.0, min(pair_h2d_exposed, dma - dma_base)) if bound else 0.0

            if remaining_parts > 0:
                pairs = (remaining_parts + 1) // 2
                service = waits.get(pairs, 0.265 + pairs * PAIR / 1.742)
                ssd_start = max(now, disk)
                disk = ssd_start + service - (remaining_parts % 2) * PAIR / (2.0 * 1.742)
                exposed_ssd_ms += max(0.0, disk - now)
                last = h2d_half if (pairs == 1 or remaining_parts % 2) else UP
                dma = max(dma + remaining_parts * h2d_half, disk + last)

            finish = max(now + window, dma) + post
            disk = max(now, disk)
            dma_bus = max(dma_bus, dma)
            avg_layer_ms = window + post
            # Service speculative queue until layer finish.
            # In callback-only mode, issue at most one projection right after layer start (if no demand).
            if continuous_sq:
                drain_spec(finish, avg_layer_ms)
            else:
                if remaining_parts == 0:
                    drain_spec(finish, avg_layer_ms)
            now = finish
        total_ms += now

    return {
        "total_ms": total_ms,
        "issued": issued_pairs,
        "useful": useful_pairs,
        "partial": partial_hits,
        "ssd_ontime": ssd_ontime_pairs,
        "h2d_ontime": h2d_ontime_pairs,
        "waste_mb": waste_mb,
        "exposed_h2d_ms": exposed_h2d_ms,
        "exposed_ssd_ms": exposed_ssd_ms,
        "dropped_queue": dropped_queue,
        "dropped_slack": dropped_slack,
    }


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("trace", type=Path)
    ap.add_argument("baseline", type=Path)
    source = ap.add_mutually_exclusive_group()
    source.add_argument("--last-request", action="store_true")
    source.add_argument("--profile-only", action="store_true")
    ap.add_argument("--slots", type=int, default=8)
    ap.add_argument("--gpu-pf-slots", type=int, default=0)
    ap.add_argument("--bandwidth", type=float, default=1.742)
    ap.add_argument("--delay-ms", type=float, default=0.06)
    ap.add_argument("--slack-guard-ms", type=float, default=0.0)
    ap.add_argument("--json-out", type=Path, default=None)
    args = ap.parse_args()

    windows, waits = calibrate(args.baseline)
    requests = []
    for first, block in read_run(args.trace, not args.profile_only, args.last_request):
        if first:
            requests.append([])
        for r in block:
            k = r["misses"] - r["host_hits"]
            requests[-1].append((k, r["host_hits"], r["saves"], *windows[r["il"]]))

    steps = sum(map(len, requests)) // LAYERS
    sum_k = sum(r[0] for req in requests for r in req)
    print(f"[DIAGNOSTIC NONCAUSAL REPLAY - NOT PRODUCTION PERFORMANCE]")
    print(f"steps={steps} nonresident={sum_k} MB/t={PAIR * sum_k / steps:.3f} bw={args.bandwidth:.3f} GB/s delay={args.delay_ms:.3f} ms host_slots={args.slots} gpu_pf_slots={args.gpu_pf_slots}")
    print(f"{'scenario':26s} {'ms/t':>7s} {'saved':>6s} {'tok/s':>6s} {'rec%':>6s} {'prec%':>6s} {'ssdOT%':>7s} {'h2dOT%':>7s} {'part':>5s} {'wMB/t':>6s} {'exH2D':>6s}")

    results = []

    def run(label, **kw):
        res = replay_n17(requests, waits, bandwidth=args.bandwidth, host_slots=args.slots, **kw)
        ms = res["total_ms"] / steps
        saved = base_ms - ms if label != "demand" else 0.0
        rec = 100.0 * res["useful"] / sum_k
        prec = 100.0 * res["useful"] / max(1, res["issued"])
        ssd_ot = 100.0 * res["ssd_ontime"] / sum_k
        h2d_ot = 100.0 * res["h2d_ontime"] / sum_k
        w_mb = res["waste_mb"] / steps
        ex_h = res["exposed_h2d_ms"] / steps
        print(f"{label:26s} {ms:7.3f} {saved:6.2f} {1000.0/ms:6.2f} {rec:6.2f} {prec:6.2f} {ssd_ot:7.2f} {h2d_ot:7.2f} {res['partial']:5d} {w_mb:6.3f} {ex_h:6.3f}")
        results.append({"label": label, "ms_t": round(ms, 3), "saved_ms_t": round(saved, 3), "tok_s": round(1000.0 / ms, 2), "recall_pct": round(rec, 2), "precision_pct": round(prec, 2), "ssd_ontime_pct": round(ssd_ot, 2), "h2d_ontime_pct": round(h2d_ot, 2), "partial_hits": res["partial"], "waste_mb_t": round(w_mb, 3), "exposed_h2d_ms_t": round(ex_h, 3)})
        return ms

    base_ms = run("demand", horizon=0, recall=0.0, precision=1.0, delay=0.0, continuous_sq=False)
    for label, kw in [
        ("n16_cb_only_15_85_h3", dict(horizon=3, recall=0.15, precision=0.85, delay=0.25, continuous_sq=False, gpu_pf_slots=0)),
        ("n17_cont_15_85_h3", dict(horizon=3, recall=0.15, precision=0.85, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=0)),
        ("n17_cont_gpool_15_85_h3", dict(horizon=3, recall=0.15, precision=0.85, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("n17_cont_25_85_h3", dict(horizon=3, recall=0.25, precision=0.85, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("n17_cont_30_85_h3", dict(horizon=3, recall=0.30, precision=0.85, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("n17_cont_50_90_h3", dict(horizon=3, recall=0.50, precision=0.90, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("n17_cont_80_95_h3", dict(horizon=3, recall=0.80, precision=0.95, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("n17_cont_80_95_h6", dict(horizon=6, recall=0.80, precision=0.95, delay=args.delay_ms, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("DIAG_perf_h3_late", dict(horizon=3, recall=1.0, precision=1.0, delay=0.0, continuous_sq=True, gpu_pf_slots=0)),
        ("DIAG_perf_h3_gpool", dict(horizon=3, recall=1.0, precision=1.0, delay=0.0, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("DIAG_perf_h4_gpool", dict(horizon=4, recall=1.0, precision=1.0, delay=0.0, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("DIAG_perf_h6_gpool", dict(horizon=6, recall=1.0, precision=1.0, delay=0.0, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("DIAG_perf_tok_gpool", dict(horizon=LAYERS, recall=1.0, precision=1.0, delay=0.0, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
        ("DIAG_cross_tok_late", dict(horizon=LAYERS, recall=1.0, precision=1.0, delay=0.0, cross=True, continuous_sq=True, gpu_pf_slots=0)),
        ("DIAG_cross_tok_gpool", dict(horizon=LAYERS, recall=1.0, precision=1.0, delay=0.0, cross=True, continuous_sq=True, gpu_pf_slots=args.gpu_pf_slots or 8)),
    ]:
        run(label, **kw)

    if args.json_out:
        args.json_out.parent.mkdir(parents=True, exist_ok=True)
        args.json_out.write_text(json.dumps({"steps": steps, "nonresident": sum_k, "bandwidth": args.bandwidth, "results": results}, indent=2))


if __name__ == "__main__":
    main()
