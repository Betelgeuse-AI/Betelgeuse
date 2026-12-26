#!/usr/bin/env python3
"""N15 sustained production benchmark and N07 reproduction harness.

Uses the real bel-server HTTP API (/v1/chat/completions with native chat template
and ignore_eos=False) to measure realistic multi-workload decode without forcing
repetitive generation. Also supports --n07-repro for controlled reproduction of
the historical N07 28.81 tok/s warm Sky 32 result.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import re
import signal
import subprocess
import time
from collections import Counter
from pathlib import Path

import numpy as np
import requests

from n08_bench import counters
from n10c_live_ab import EXPERT_BYTES, wait_health

MODEL_PATH = Path.home() / "Models/NemoChonk-Nano-95B-A7B.gguf"
NSS_PATH = Path.home() / "bench/n10c/nemochonk_experts.nss"
REUSE_PATH = Path.home() / "bench/n11/fit.bin"

# Realistic multi-domain prompts covering all six N15 categories and 4 cache states.
# State labels:
#   cold_empty        - fresh process, empty expert cache
#   warm_unrelated    - warm process, unrelated new prompt (cache_prompt=False)
#   warm_continuation - warm process, same-domain follow-up (cache_prompt=True)
#   multiturn_topic   - multi-turn conversation with topic changes (cache_prompt=True)

TOOLS_SCHEMA = [
    {
        "type": "function",
        "function": {
            "name": "read_file",
            "description": "Read a range of lines from a repository file.",
            "parameters": {
                "type": "object",
                "properties": {
                    "path": {"type": "string"},
                    "start_line": {"type": "integer"},
                    "end_line": {"type": "integer"},
                },
                "required": ["path"],
            },
        },
    },
    {
        "type": "function",
        "function": {
            "name": "run_command",
            "description": "Run a shell command in the repository root.",
            "parameters": {
                "type": "object",
                "properties": {
                    "command": {"type": "string"},
                },
                "required": ["command"],
            },
        },
    },
]

BUGGY_CODE_SNIPPET = """```cpp
struct slot_cache {
    std::vector<int> dir;     // key -> slot, -1 if absent
    std::vector<int> keys;    // slot -> key, -1 if free
    std::vector<int> free_q;
    int hand = 0;

    int insert_or_replace(int key, const std::vector<uint8_t> & pinned) {
        if (dir[key] >= 0) return dir[key];
        int slot = -1;
        if (!free_q.empty()) {
            slot = free_q.back();
            free_q.pop_back();
        } else {
            for (;;) {
                int cand = hand;
                hand = (hand + 1) % (int)keys.size();
                if (pinned[keys[cand]]) continue;
                slot = cand;
                break;
            }
            dir[keys[slot]] = -1;
        }
        keys[slot] = key;
        dir[key] = slot;
        return slot;
    }

    void evict_slot(int slot) {
        int old_key = keys[slot];
        keys[slot] = -1;
        if (old_key >= 0) dir[old_key] = -1;
        free_q.push_back(slot);
    }

    void swap_backing(int slot_a, int slot_b) {
        std::swap(keys[slot_a], keys[slot_b]);
        dir[keys[slot_a]] = slot_a;
        dir[keys[slot_b]] = slot_b;
    }
};
```"""


def build_prod_suite(include_2048: bool = True) -> list[dict]:
    reqs = [
        {
            "name": "cold_math_512",
            "category": "math_reasoning",
            "state": "cold_empty",
            "max_tokens": 512,
            "cache_prompt": False,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Prove that there are infinitely many prime numbers congruent to 3 mod 4. "
                        "Write a clear, complete proof, verify it on two small starting sets, and "
                        "briefly explain why the exact same argument fails for primes congruent to 1 mod 4."
                    ),
                }
            ],
        },
        {
            "name": "warm_repo_debug_1024",
            "category": "repo_coding_debug",
            "state": "warm_unrelated",
            "max_tokens": 1024,
            "cache_prompt": False,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Review this C++ expert-slot cache helper from our repository. "
                        "It occasionally crashes with an out-of-bounds write or loses track of a free slot "
                        "under eviction and swapping. Identify every bug, explain the broken invariant for each, "
                        "and provide a corrected implementation with concise unit tests.\n\n"
                        + BUGGY_CODE_SNIPPET
                    ),
                }
            ],
        },
        {
            "name": "warm_tech_write_1024",
            "category": "long_form_tech_writing",
            "state": "warm_unrelated",
            "max_tokens": 1024,
            "cache_prompt": False,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "Write a crisp, structured engineering design note describing how an io_uring O_DIRECT "
                        "paged weight cache moves MoE expert weights from NVMe to GPU VRAM on a 12 GB GPU with "
                        "16 GiB RAM. Cover 4 KiB alignment, DMA stream event fences, host-slot reuse without "
                        "double copies, single-expert QD=1 latency overhead, and concrete failure modes."
                    ),
                }
            ],
        },
        {
            "name": "warm_tech_cont_512",
            "category": "same_domain_continuation",
            "state": "warm_continuation",
            "max_tokens": 512,
            "cache_prompt": True,
            "follow_up_of": "warm_tech_write_1024",
            "follow_up_msg": {
                "role": "user",
                "content": (
                    "Building directly on that design note, outline a concrete validation plan on an RTX 3060 "
                    "12 GB with a PCIe Gen3 x4 NVMe SSD. Specify which OS vs internal counters to cross-check, "
                    "how to separate exposed SSD wait from GPU execution time, and three clear abort criteria."
                ),
            },
        },
        {
            "name": "mt_t1_general_512",
            "category": "general_conversation",
            "state": "multiturn_topic",
            "max_tokens": 512,
            "cache_prompt": False,
            "messages": [
                {
                    "role": "user",
                    "content": (
                        "I am visiting a coastal town for a quiet two-day weekend in autumn. "
                        "Suggest a balanced itinerary with outdoor walks, good local food, a rainy-afternoon backup, "
                        "and practical packing tips. Keep it grounded and concise."
                    ),
                }
            ],
        },
        {
            "name": "mt_t2_tool_switch_512",
            "category": "agentic_tool_use",
            "state": "multiturn_topic",
            "max_tokens": 512,
            "cache_prompt": True,
            "tools": TOOLS_SCHEMA,
            "follow_up_of": "mt_t1_general_512",
            "follow_up_msg": {
                "role": "user",
                "content": (
                    "Switching topics completely: in our repository, `test_pager_swap` started failing after "
                    "reducing `nss_depth` from 16 to 10 in `src/llama-nemo-pager.h`. "
                    "Call the appropriate tool to inspect `src/llama-nemo-pager.h` around line 180 to 250 first."
                ),
            },
        },
        {
            "name": "mt_t3_tool_reply_512",
            "category": "agentic_tool_use",
            "state": "multiturn_topic",
            "max_tokens": 512,
            "cache_prompt": True,
            "tools": TOOLS_SCHEMA,
            "follow_up_of": "mt_t2_tool_switch_512",
            "follow_up_msg": {
                "role": "user",
                "content": (
                    "Tool result for read_file(`src/llama-nemo-pager.h`, 180-210):\n"
                    "`nss_cap = std::max(10, std::min(nss_depth, std::atoi(nd_env)));`\n"
                    "`const size_t stage_bytes = (size_t(nss_total) + size_t(pf_cap)) * BEL_NEMO_EXPERT_BYTES;`\n"
                    "`for (int i = 0; i < nss_cap; ++i) exchange[i] = -1;`\n"
                    "Now what command should we run to verify both `test-llama-archs` and the pager swap test?"
                ),
            },
        },
    ]
    if include_2048:
        reqs.append(
            {
                "name": "warm_coding_2048",
                "category": "repo_coding_debug",
                "state": "warm_unrelated",
                "max_tokens": 2048,
                "cache_prompt": False,
                "messages": [
                    {
                        "role": "user",
                        "content": (
                            "Write a complete, clean Python module implementing a thread-safe byte-bounded LRU cache "
                            "with O(1) `get`, `put`, and `delete`, TTL expiration, hit/miss/eviction statistics, "
                            "and `unittest` tests covering eviction order, value updates exceeding capacity, "
                            "expiration, and multi-threaded contention. Keep the explanation concise after the code."
                        ),
                    }
                ],
            }
        )
    return reqs


def build_short_suite() -> list[dict]:
    """Faster 3-request subset (~1.5 min) for rapid P1/P2 A/B screening."""
    full = build_prod_suite(include_2048=False)
    by_name = {r["name"]: r for r in full}
    return [
        by_name["cold_math_512"],
        by_name["warm_repo_debug_1024"],
        by_name["warm_tech_write_1024"],
    ]


def ngram_rep_rate(items: list, n: int) -> float:
    if len(items) < n + 1:
        return 0.0
    total = len(items) - n + 1
    seen = set(tuple(items[i : i + n]) for i in range(total))
    return (total - len(seen)) / total


def longest_repeated_span(tokens: list[str], max_period: int = 64) -> int:
    """Detect contiguous periodic loops of length 1..max_period tokens."""
    best = 0
    n = len(tokens)
    for p in range(1, min(max_period + 1, n // 2 + 1)):
        run = 0
        for i in range(p, n):
            if tokens[i] == tokens[i - p]:
                run += 1
                if run + p > best and run >= p:
                    best = run + p
            else:
                run = 0
    return best


def rolling_tps(stamps: list[float], window: int = 128) -> dict:
    if len(stamps) <= window:
        return {"window": window, "count": 0, "min": None, "med": None, "max": None}
    rates = [window / (stamps[i + window] - stamps[i]) for i in range(len(stamps) - window)]
    return {
        "window": window,
        "count": len(rates),
        "min": round(float(np.min(rates)), 2),
        "med": round(float(np.median(rates)), 2),
        "max": round(float(np.max(rates)), 2),
    }


def analyze_quality(req: dict, finish: str, reasoning_text: str, content_text: str, tool_calls: list, token_chunks: list[str]) -> dict:
    combined = (reasoning_text or "") + "\n" + (content_text or "")
    words = re.findall(r"\S+", combined)
    word_dist = len(set(words)) / len(words) if words else 0.0
    rep4 = ngram_rep_rate(words, 4)
    rep8 = ngram_rep_rate(words, 8)
    rep16 = ngram_rep_rate(words, 16)
    loop_span = longest_repeated_span(words, max_period=48)
    tok_rep4 = ngram_rep_rate(token_chunks, 4) if len(token_chunks) >= 5 else 0.0
    # Detect degenerate reasoning/output loops
    degenerate_reasons = []
    if len(words) >= 64 and rep8 > 0.15:
        degenerate_reasons.append(f"high_word_rep8={rep8:.2f}")
    if len(words) >= 64 and rep4 > 0.30:
        degenerate_reasons.append(f"high_word_rep4={rep4:.2f}")
    if loop_span >= 40:
        degenerate_reasons.append(f"periodic_loop_words={loop_span}")
    if len(words) >= 64 and word_dist < 0.25:
        degenerate_reasons.append(f"low_word_distinct={word_dist:.2f}")
    if finish == "length" and not (content_text or "").strip() and not tool_calls:
        degenerate_reasons.append("truncated_in_reasoning_no_content")

    has_code = "```" in (content_text or "") or "def " in (content_text or "") or "struct " in (content_text or "")
    useful = bool((content_text or "").strip() or tool_calls)
    if finish == "length" and not useful:
        completion_status = "incomplete_reasoning_only"
    elif degenerate_reasons:
        completion_status = "degenerate_or_truncated"
    elif finish == "stop" and useful:
        completion_status = "complete"
    elif finish == "tool_calls" or (tool_calls and useful):
        completion_status = "complete_tool_call"
    elif useful:
        completion_status = "partial_with_content"
    else:
        completion_status = "empty"

    return {
        "finish": finish,
        "reasoning_chars": len(reasoning_text),
        "content_chars": len(content_text),
        "tool_calls_n": len(tool_calls),
        "has_code": has_code,
        "words": len(words),
        "word_distinct_ratio": round(word_dist, 3),
        "word_rep4": round(rep4, 3),
        "word_rep8": round(rep8, 3),
        "word_rep16": round(rep16, 3),
        "tok_rep4": round(tok_rep4, 3),
        "max_periodic_loop_words": loop_span,
        "is_degenerate": len(degenerate_reasons) > 0,
        "degenerate_reasons": degenerate_reasons,
        "completion_status": completion_status,
        "content_sha256": hashlib.sha256(combined.encode("utf-8", errors="replace")).hexdigest()[:16],
    }


def run_chat_request(pid: int, port: int, req: dict, history: dict[str, tuple[list[dict], str]]) -> tuple[dict, list[dict], str]:
    if "follow_up_of" in req:
        prev_msgs, prev_reply = history[req["follow_up_of"]]
        messages = list(prev_msgs) + [{"role": "assistant", "content": prev_reply}, req["follow_up_msg"]]
    else:
        messages = list(req["messages"])

    body = {
        "messages": messages,
        "reasoning_effort": req.get("reasoning_effort", "low"),
        "cache_prompt": req.get("cache_prompt", False),
        "temperature": 0.0,
        "seed": 42,
        "max_tokens": req["max_tokens"],
        "ignore_eos": False,
        "stream": True,
        "stream_options": {"include_usage": True},
    }
    if req.get("tools"):
        body["tools"] = req["tools"]

    dev0, proc0 = counters(pid, "nvme0n1")
    t0 = time.perf_counter()
    stamps: list[float] = []
    token_chunks: list[str] = []
    reasoning_parts: list[str] = []
    content_parts: list[str] = []
    tool_calls_acc: dict[int, dict] = {}
    timing: dict = {}
    finish = None
    first_io = None

    with requests.post(f"http://127.0.0.1:{port}/v1/chat/completions", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line or not line.startswith(b"data: "):
                continue
            payload = line[6:]
            if payload == b"[DONE]":
                break
            event = json.loads(payload)
            if event.get("timings"):
                timing = event["timings"]
            if not event.get("choices"):
                continue
            choice = event["choices"][0]
            if choice.get("finish_reason"):
                finish = choice["finish_reason"]
            delta = choice.get("delta") or {}
            emitted = False
            rc = delta.get("reasoning_content")
            if rc:
                reasoning_parts.append(rc)
                token_chunks.append(rc)
                emitted = True
            cc = delta.get("content")
            if cc:
                content_parts.append(cc)
                token_chunks.append(cc)
                emitted = True
            tcs = delta.get("tool_calls")
            if tcs:
                for tc in tcs:
                    idx = tc.get("index", 0)
                    entry = tool_calls_acc.setdefault(idx, {"id": tc.get("id", ""), "name": "", "arguments": ""})
                    fn = tc.get("function") or {}
                    if fn.get("name"):
                        entry["name"] += fn["name"]
                    if fn.get("arguments"):
                        entry["arguments"] += fn["arguments"]
                        token_chunks.append(fn["arguments"])
                emitted = True
            if emitted:
                now = time.perf_counter()
                if first_io is None:
                    first_io = counters(pid, "nvme0n1")
                stamps.append(now)

    wall_s = time.perf_counter() - t0
    dev1, proc1 = counters(pid, "nvme0n1")
    if first_io is None:
        first_io = (dev1, proc1)

    reasoning_text = "".join(reasoning_parts)
    content_text = "".join(content_parts)
    tool_calls = [tool_calls_acc[k] for k in sorted(tool_calls_acc)]
    assistant_reply = content_text if content_text else (
        json.dumps(tool_calls) if tool_calls else ""
    )

    pred_n = int(timing.get("predicted_n", len(stamps)))
    prompt_n = int(timing.get("prompt_n", 0))
    cache_n = int(timing.get("cache_n", 0))
    # Steps = decode evaluations (predicted_n - 1; first token is produced by prefill).
    steps = max(1, pred_n - 1) if pred_n > 1 else max(1, len(stamps) - 1)

    itl_ms = np.diff(stamps) * 1000.0 if len(stamps) > 1 else np.array([], dtype=np.float64)
    if len(itl_ms) > 0:
        itl_stats = {
            "med_ms": round(float(np.median(itl_ms)), 2),
            "p10_ms": round(float(np.percentile(itl_ms, 10)), 2),
            "p90_ms": round(float(np.percentile(itl_ms, 90)), 2),
            "p99_ms": round(float(np.percentile(itl_ms, 99)), 2),
            "med_tps": round(float(1000.0 / np.median(itl_ms)), 2),
            "p10_tps": round(float(1000.0 / np.percentile(itl_ms, 90)), 2),
            "p99_tps": round(float(1000.0 / np.percentile(itl_ms, 99)), 2),
        }
        client_tps = float((len(stamps) - 1) / (stamps[-1] - stamps[0])) if stamps[-1] > stamps[0] else 0.0
    else:
        itl_stats = {}
        client_tps = 0.0

    quality = analyze_quality(req, finish or "unknown", reasoning_text, content_text, tool_calls, token_chunks)
    roll128 = rolling_tps(stamps, window=128)

    result = {
        "name": req["name"],
        "category": req["category"],
        "state": req["state"],
        "max_tokens": req["max_tokens"],
        "cache_prompt": req["cache_prompt"],
        "prompt_n": prompt_n,
        "cache_n": cache_n,
        "prefill_ms": round(float(timing.get("prompt_ms", 0.0)), 1),
        "prefill_tps": round(float(timing.get("prompt_per_second", 0.0)), 2),
        "ttft_s": round(float(stamps[0] - t0), 3) if stamps else round(wall_s, 3),
        "decode_ms": round(float(timing.get("predicted_ms", 0.0)), 1),
        "decode_n": pred_n,
        "sse_events": len(stamps),
        "steps": steps,
        "server_tps": round(float(timing.get("predicted_per_second", 0.0)), 2),
        "client_tps": round(client_tps, 2),
        "e2e_s": round(wall_s, 3),
        "itl": itl_stats,
        "rolling_128": roll128,
        "io_os": {
            "pp_dev_mb": round((first_io[0] - dev0) / 1e6, 2),
            "pp_proc_mb": round((first_io[1] - proc0) / 1e6, 2),
            "tg_dev_mb_t": round((dev1 - first_io[0]) / steps / 1e6, 2),
            "tg_proc_mb_t": round((proc1 - first_io[1]) / steps / 1e6, 2),
        },
        "quality": quality,
        "raw_response": {
            "reasoning_content": reasoning_text,
            "content": content_text,
            "tool_calls": tool_calls,
        },
    }
    return result, messages, assistant_reply


def account_nemo_profile(profile: dict, results: list[dict], skip_init_layers: int = 28) -> dict:
    """Attribute BEL_NEMO_PROFILE lookup rows strictly to each request's prefill and decode steps."""
    rows = profile.get("lookups", [])
    summary = profile.get("summary", {})
    wait_arr = [r["wait_before_us"] for r in rows] + [summary.get("exposed_wait_ms", 0.0) * 1000.0]
    pf_arr = [0] + [r["pf_total_b"] for r in rows]

    pos = skip_init_layers
    if len(rows) < pos:
        return {"error": f"too few rows ({len(rows)})"}

    # Wait-by-n_ssd histogram across all attributed decode layers
    nssd_hist: dict[int, list[float]] = {}
    all_ok = True
    for r in results:
        rem = r["prompt_n"]
        pp_start = pos
        while rem > 0 and pos < len(rows):
            nt = rows[pos]["nt"]
            rem -= nt
            pos += 28
        pp_end = pos
        # Decode count in profile is predicted_n - 1 (last token doesn't re-enter graph)
        # Be robust when finish='stop' or predicted_n == 1: find exact contiguous nt==1 run.
        de_start = pos
        de_count_layers = 0
        while pos < len(rows) and rows[pos]["nt"] == 1:
            pos += 28
            de_count_layers += 28
        de_end = pos
        de = rows[de_start:de_end]
        de_steps = len(de) // 28
        if de_steps == 0:
            r["pager"] = {"steps_profiled": 0, "pp_rem": rem}
            continue
        if rem != 0:
            all_ok = False
        # Compute accurate per-layer wait delta (wait_before_us[i+1] - wait_before_us[i])
        n_ssd_sum = 0
        for idx in range(de_start, de_end):
            row = rows[idx]
            dw = wait_arr[idx + 1] - wait_arr[idx]
            k = int(round(row["read_b"] / EXPERT_BYTES))
            n_ssd_sum += k
            nssd_hist.setdefault(k, []).append(dw)

        hits = sum(x["hits"] for x in de)
        misses = sum(x["misses"] for x in de)
        host_hits = sum(x["host_hits"] for x in de)
        total_refs = hits + misses
        read_b = sum(x["read_b"] for x in de)
        h2d_b = sum(x["h2d_b"] for x in de)
        saves = sum(x["saves"] for x in de)
        wait_ms = (wait_arr[de_end] - wait_arr[de_start]) / 1000.0
        d2h_sync_ms = sum(x.get("d2h_sync_us", 0.0) for x in de) / 1000.0
        plan_ms = sum(x.get("plan_us", 0.0) for x in de) / 1000.0
        upload_ms = sum(x.get("upload_us", 0.0) for x in de) / 1000.0
        between_ms = sum(x.get("between_us", 0.0) for x in de) / 1000.0
        majflt = sum(x.get("majflt", 0) for x in de)
        minflt = sum(x.get("minflt", 0) for x in de)

        r["pager"] = {
            "steps_profiled": de_steps,
            "pp_rem": rem,
            "pp_demand_mb": round(sum(x["read_b"] for x in rows[pp_start:pp_end]) / 1e6, 2),
            "demand_mb_t": round(read_b / de_steps / 1e6, 2),
            "pf_mb_t": round((pf_arr[de_end] - pf_arr[de_start]) / de_steps / 1e6, 2),
            "gpu_hit_pct": round(100.0 * hits / total_refs, 2) if total_refs else 0.0,
            "host_hit_cond_pct": round(100.0 * host_hits / misses, 2) if misses else 100.0,
            "ssd_miss_pct": round(100.0 * n_ssd_sum / total_refs, 2) if total_refs else 0.0,
            "ram_or_gpu_hit_pct": round(100.0 * (hits + host_hits) / total_refs, 2) if total_refs else 0.0,
            "h2d_mb_t": round(h2d_b / de_steps / 1e6, 2),
            "d2h_mb_t": round(saves * EXPERT_BYTES / de_steps / 1e6, 2),
            "wait_ms_t": round(wait_ms / de_steps, 3),
            "d2h_sync_ms_t": round(d2h_sync_ms / de_steps, 3),
            "plan_ms_t": round(plan_ms / de_steps, 3),
            "upload_ms_t": round(upload_ms / de_steps, 3),
            "between_ms_t": round(between_ms / de_steps, 3),
            "gpu_slots_end": de[-1]["gpu_used"],
            "host_slots_end": de[-1]["host_used"],
            "duplicates_end": de[-1]["duplicates"],
            "majflt": majflt,
            "minflt": minflt,
        }

    hist_summary = {}
    tot_wait_us = sum(sum(v) for v in nssd_hist.values())
    tot_steps = sum(r.get("pager", {}).get("steps_profiled", 0) for r in results) or 1
    for k in sorted(nssd_hist):
        vals = nssd_hist[k]
        s = sum(vals)
        hist_summary[str(k)] = {
            "count": len(vals),
            "per_tok": round(len(vals) / tot_steps, 3),
            "mean_wait_us": round(s / len(vals), 1),
            "med_wait_us": round(float(np.median(vals)), 1),
            "p90_wait_us": round(float(np.percentile(vals, 90)), 1),
            "ms_per_tok": round(s / tot_steps / 1000.0, 3),
            "pct_of_wait": round(100.0 * s / tot_wait_us, 2) if tot_wait_us else 0.0,
        }

    return {
        "aligned_ok": all_ok and (pos == len(rows)),
        "unattributed_rows": len(rows) - pos,
        "direct_io": bool(summary.get("direct_io", False)),
        "uring_bytes": int(summary.get("uring_bytes", 0)),
        "pf_bytes": int(summary.get("pf_bytes", 0)),
        "pf_submitted": int(summary.get("pf_submitted", 0)),
        "pf_hits": int(summary.get("pf_hits", 0)),
        "pf_ontime": int(summary.get("pf_ontime", 0)),
        "pf_late": int(summary.get("pf_late", 0)),
        "pf_wasted": int(summary.get("pf_wasted", 0)),
        "nssd_wait_hist": hist_summary,
    }


def make_env_and_cmd(args, directory: Path) -> tuple[dict, list[str]]:
    env = {k: v for k, v in os.environ.items() if not k.startswith(("BEL_NEMO_", "N09_", "LLAMA_MOE_CACHE_TRACE"))}
    env["BEL_NEMO_PROFILE"] = str(directory / "profile.json")
    if args.trace:
        env["LLAMA_MOE_CACHE_TRACE"] = str(directory / "routes.mct")

    if args.mode == "n07":
        # Exact N07 historical configuration (N07.md line 57-62).
        env.update(
            BEL_NEMO_BF16_GEMV="1",
            BEL_NEMO_SHADOW="1",
            BEL_NEMO_SINGLE_PASS="1",
            BEL_NEMO_BF16_WINDOW="1",
            BEL_NEMO_BF16_DENSE="1",
            BEL_NEMO_VICTIM_MIB="10752",
            BEL_NEMO_EARLY_ROUTE="1",
        )
        cmd = [
            args.server, "-m", str(MODEL_PATH),
            "-ngl", "99", "--cpu-moe", "--moe-cache-mib", "4480",
            "-c", str(args.ctx), "-b", "32", "-ub", "32", "-np", "1", "-t", "6",
            "--no-webui", "--no-warmup", "--port", str(args.port), "-lv", "4",
        ]
    else:
        # N14 validated stack (strict-exact or fast).
        mxfp4_fast = "0" if args.mode == "strict" else "1"
        rtr_bf16 = "1" if args.mode == "fast_rtr1" else "2"
        moe_mib = args.moe_cache_mib
        if moe_mib is None:
            moe_mib = 5600 if args.mode == "fast_rtr1" else 5568
        env.update(
            BEL_NEMO_SINGLE_PASS="1",
            BEL_NEMO_VICTIM_MIB=str(args.victim_mib),
            BEL_NEMO_NO_SHADOW="1",
            BEL_NEMO_EARLY_ROUTE="1",
            BEL_NEMO_BF16_GEMV="1",
            BEL_NEMO_BF16_WINDOW="1",
            BEL_NEMO_BF16_DENSE="1",
            BEL_NEMO_BF16_EXACT="1",
            BEL_NEMO_BF16_PROJECTIONS="1",
            BEL_NEMO_BF16_C42="1",
            BEL_NEMO_BF16_ROW7="1",
            BEL_NEMO_BF16_ROWOFF="1",
            BEL_NEMO_BF16_768="1",
            BEL_NEMO_ROUTER_BF16=rtr_bf16,
            BEL_NEMO_MXFP4_FAST=mxfp4_fast,
            BEL_NEMO_ASYNC_EVENT="1",
            BEL_NEMO_SUBMIT_FIRST="1",
            BEL_NEMO_REUSE=str(REUSE_PATH),
            BEL_NEMO_REUSE_GPU="1",
            BEL_NEMO_REUSE_THRESH="95",
            BEL_NEMO_NO_PF_RESERVE="1",
            BEL_NEMO_NSS_DEPTH="10",
            BEL_NEMO_SPLIT2="1",
            BEL_NEMO_HOST_SAMPLE="0",
            BEL_NEMO_NSS=str(NSS_PATH),
        )
        cmd = [
            args.server, "-m", str(MODEL_PATH),
            "-ngl", "99", "--cpu-moe",
            "-ot", "^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU",
            "--moe-cache-mib", str(moe_mib),
            "-c", str(args.ctx), "-b", "32", "-ub", "32", "-np", "1", "-t", "6",
            "--no-webui", "--no-warmup", "--port", str(args.port), "-lv", "4",
        ]
        if args.prefill_min_tokens is not None:
            cmd.extend(["--prefill-min-tokens", str(args.prefill_min_tokens)])

    if args.cupti:
        env["CUDA_INJECTION64_PATH"] = str(args.cupti.resolve())
        env["INK2_CUPTI_TRACE"] = str(directory / "gpu.tsv")

    for kv in args.env:
        k, v = kv.split("=", 1)
        env[k] = v

    return env, cmd


def run_n07_repro(pid: int, port: int) -> list[dict]:
    """Exact N05/N06/N07 Sky 32 (+repeat) completion loop."""
    prompts = [
        ("sky_first", 32, "Why is the sky blue?"),
        ("sky_repeat", 32, "Why is the sky blue?"),
        ("code_first", 24, "Write Python to merge sorted lists:"),
        ("code_repeat", 24, "Write Python to merge sorted lists:"),
    ]
    results = []
    for name, count, prompt in prompts:
        body = dict(
            prompt=prompt, n_predict=count, stream=True, return_tokens=True,
            cache_prompt=False, temperature=0, seed=42, ignore_eos=True,
        )
        dev0, proc0 = counters(pid, "nvme0n1")
        t0 = time.perf_counter()
        tokens, stamps = [], []
        timing = {}
        first_io = None
        with requests.post(f"http://127.0.0.1:{port}/completion", json=body, stream=True, timeout=300) as r:
            r.raise_for_status()
            for line in r.iter_lines(chunk_size=1):
                if not line.startswith(b"data: {"):
                    continue
                ev = json.loads(line[6:])
                if ev.get("tokens"):
                    if first_io is None:
                        first_io = counters(pid, "nvme0n1")
                    stamps.append(time.perf_counter())
                    tokens.extend(ev["tokens"])
                if ev.get("stop"):
                    timing = ev.get("timings", {})
        wall = time.perf_counter() - t0
        dev1, proc1 = counters(pid, "nvme0n1")
        steps = max(1, len(tokens) - 1)
        itl_ms = np.diff(stamps) * 1000.0 if len(stamps) > 1 else np.array([0.0])
        results.append({
            "name": name,
            "prompt_n": int(timing.get("prompt_n", 0)),
            "decode_n": len(tokens),
            "steps": steps,
            "server_tps": round(float(timing.get("predicted_per_second", 0.0)), 2),
            "client_tps": round(float(steps / (stamps[-1] - stamps[0])), 2) if len(stamps) > 1 else 0.0,
            "prefill_ms": round(float(timing.get("prompt_ms", 0.0)), 1),
            "e2e_s": round(wall, 3),
            "itl_med_ms": round(float(np.median(itl_ms)), 2),
            "itl_p90_ms": round(float(np.percentile(itl_ms, 90)), 2),
            "io_os": {
                "tg_dev_mb_t": round((dev1 - first_io[0]) / steps / 1e6, 2),
                "tg_proc_mb_t": round((proc1 - first_io[1]) / steps / 1e6, 2),
            },
            "digest": hashlib.sha256(np.asarray(tokens, "<i4").tobytes()).hexdigest()[:16],
        })
    return results


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("directory", type=Path)
    ap.add_argument("--mode", choices=["strict", "fast", "fast_rtr1", "n07"], required=True)
    ap.add_argument("--suite", choices=["prod", "short", "n07_repro"], default="prod")
    ap.add_argument("--no-2048", action="store_true")
    ap.add_argument("--port", type=int, default=18351)
    ap.add_argument("--server", default="build-nemo/bin/bel-server")
    ap.add_argument("--moe-cache-mib", type=int, default=None)
    ap.add_argument("--victim-mib", type=int, default=12800)
    ap.add_argument("--prefill-min-tokens", type=int, default=None)
    ap.add_argument("--ctx", type=int, default=4096)
    ap.add_argument("--trace", action="store_true")
    ap.add_argument("--cupti", type=Path)
    ap.add_argument("--env", action="append", default=[])
    args = ap.parse_args()

    os.umask(0o077)
    directory = args.directory.resolve()
    directory.mkdir(parents=True, exist_ok=False)
    env, cmd = make_env_and_cmd(args, directory)

    print(f"=== N15 RUN: {directory.name} mode={args.mode} suite={args.suite} ===", flush=True)
    with (directory / "server.log").open("x") as log:
        dev_s0, _ = counters(os.getpid(), "nvme0n1")
        t_start = time.perf_counter()
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        try:
            wait_health(args.port, proc, timeout=180)
            startup_s = time.perf_counter() - t_start
            dev_s1, proc_s1 = counters(proc.pid, "nvme0n1")
            startup_dev_mb = (dev_s1 - dev_s0) / 1e6
            startup_proc_mb = proc_s1 / 1e6
            print(f"  ready in {startup_s:.2f}s (dev={startup_dev_mb:.1f} MB, proc={startup_proc_mb:.1f} MB)", flush=True)

            if args.suite == "n07_repro":
                results = run_n07_repro(proc.pid, args.port)
            else:
                suite = build_short_suite() if args.suite == "short" else build_prod_suite(include_2048=not args.no_2048)
                history: dict[str, tuple[list[dict], str]] = {}
                results = []
                for req in suite:
                    res, msgs, reply = run_chat_request(proc.pid, args.port, req, history)
                    history[req["name"]] = (msgs, reply)
                    # Save full response separately so summary JSON stays readable.
                    raw = res.pop("raw_response")
                    (directory / f"{req['name']}.response.json").write_text(json.dumps(raw, indent=2) + "\n")
                    q = res["quality"]
                    print(
                        f"  {res['name']:22s} n={res['decode_n']:4d} fin={q['finish']:10s} "
                        f"srv={res['server_tps']:5.2f} cli={res['client_tps']:5.2f} "
                        f"itl(m/90/99)={res['itl'].get('med_ms',0):5.1f}/{res['itl'].get('p90_ms',0):5.1f}/{res['itl'].get('p99_ms',0):5.1f}ms "
                        f"pp={res['prefill_ms']:6.0f}ms e2e={res['e2e_s']:5.1f}s "
                        f"rep4={q['word_rep4']:.2f} r/c={q['reasoning_chars']}/{q['content_chars']} st={q['completion_status']}",
                        flush=True,
                    )
                    results.append(res)
        finally:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait()

    if proc.returncode:
        raise RuntimeError(f"Server exited with {proc.returncode}")

    prof_path = directory / "profile.json"
    prof_info = {}
    if prof_path.exists():
        prof = json.loads(prof_path.read_text())
        prof_info = account_nemo_profile(prof, results)

    # Pooled summary (excluding any non-decode entries)
    tot_steps = sum(r.get("pager", {}).get("steps_profiled", r["steps"]) for r in results) or 1
    tot_decode_s = sum((r["decode_ms"] / 1000.0) for r in results if "decode_ms" in r)
    tot_server_n = sum(r.get("decode_n", 0) for r in results)
    agg = {
        "total_decode_tokens": tot_server_n,
        "total_profiled_steps": tot_steps,
        "pooled_server_tps": round(tot_server_n / tot_decode_s, 2) if tot_decode_s > 0 else 0.0,
    }
    if any("pager" in r and r["pager"].get("steps_profiled", 0) > 0 for r in results):
        pr = [r for r in results if r.get("pager", {}).get("steps_profiled", 0) > 0]
        pn = sum(r["pager"]["steps_profiled"] for r in pr)
        agg.update(
            demand_mb_t=round(sum(r["pager"]["demand_mb_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            phys_proc_mb_t=round(sum(r["io_os"]["tg_proc_mb_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            gpu_hit_pct=round(sum(r["pager"]["gpu_hit_pct"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            host_hit_cond_pct=round(sum(r["pager"]["host_hit_cond_pct"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            h2d_mb_t=round(sum(r["pager"]["h2d_mb_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            d2h_mb_t=round(sum(r["pager"]["d2h_mb_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 2),
            wait_ms_t=round(sum(r["pager"]["wait_ms_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 3),
            between_ms_t=round(sum(r["pager"]["between_ms_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 3),
            d2h_sync_ms_t=round(sum(r["pager"]["d2h_sync_ms_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 3),
            plan_ms_t=round(sum(r["pager"]["plan_ms_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 3),
            upload_ms_t=round(sum(r["pager"]["upload_ms_t"] * r["pager"]["steps_profiled"] for r in pr) / pn, 3),
            degenerate_count=sum(1 for r in results if r.get("quality", {}).get("is_degenerate")),
        )

    report = {
        "mode": args.mode,
        "suite": args.suite,
        "startup_s": round(startup_s, 3),
        "startup_dev_mb": round(startup_dev_mb, 2),
        "startup_proc_mb": round(startup_proc_mb, 2),
        "env": {k: v for k, v in env.items() if k.startswith("BEL_NEMO_")},
        "cmd": cmd,
        "agg": agg,
        "profile_summary": prof_info,
        "runs": results,
    }
    (directory / "results.json").write_text(json.dumps(report, indent=2) + "\n")
    print(f"  AGG: {json.dumps(agg)}", flush=True)
    if args.suite == "n07_repro":
        for r in results:
            print(f"  {r['name']:12s} n={r['decode_n']:2d} srv={r['server_tps']:5.2f} cli={r['client_tps']:5.2f} pp={r['prefill_ms']:6.1f}ms e2e={r['e2e_s']:.2f}s proc_mb/t={r['io_os']['tg_proc_mb_t']:.2f} hash={r['digest']}", flush=True)


if __name__ == "__main__":
    main()
