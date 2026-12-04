#!/usr/bin/env python3
"""Diverse ChatML Qwen4 prompt generator with SHA-256 deduplication and sealed exclusion."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Iterator

DOMAINS = ("code_cpp", "math_reasoning", "systems_prose", "python_ml", "agentic_tool", "algorithms_sql")


@dataclass(frozen=True)
class PromptSpec:
    prompt_id: str
    domain: str
    prompt_sha256: str
    text: str
    is_sealed: bool = False


def sha256_text(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()


def wrap_qwen4_chat(system_msg: str, user_msg: str, empty_think: bool = False) -> str:
    assist = "<|im_start|>assistant\n" + ("<think></think>" if empty_think else "")
    return (
        f"<|im_start|>system\n{system_msg}<|im_end|>\n"
        f"<|im_start|>user\n{user_msg}<|im_end|>\n"
        f"{assist}"
    )


def collect_existing_prompt_keys(data_dir: Path) -> tuple[set[str], set[str]]:
    """Collect prompt IDs and SHA-256 hashes from existing train/eval/sealed sidecars."""
    seen_ids: set[str] = set()
    seen_hashes: set[str] = set()
    for sub in ("shards_train", "shards_eval", "shards_sealed"):
        d = data_dir / sub
        if not d.exists():
            continue
        for jf in d.glob("*.json"):
            try:
                m = json.loads(jf.read_text(encoding="utf-8"))
                for rec in m.get("prompts", []):
                    if rec.get("prompt_id"):
                        seen_ids.add(str(rec["prompt_id"]))
                    if rec.get("prompt_sha256"):
                        seen_hashes.add(str(rec["prompt_sha256"]))
            except Exception:
                pass
    return seen_ids, seen_hashes


_TOPICS = {
    "code_cpp": [
        "lock-free SPSC ring buffer with cache-line padding and acquire/release atomics",
        "SIMD AVX-VNNI INT8 dot product kernel with symmetric activation quantization",
        "POSIX flock advisory file locking wrapper with safe atomic rename semantics",
        "memory-mapped binary trace ring buffer with crash-safe header framing",
        "cudaHostAlloc pinned DMA staging ring with asynchronous stream event barriers",
        "bounded LRU expert slot table supporting zero-copy sentinel masking",
    ],
    "math_reasoning": [
        "Bayesian posterior updating across two correlated Gaussian sensors",
        "PCIe 4.0 x16 async overlap condition vs single-channel DDR4 bandwidth ceiling",
        "eigenvalue decay of a contractive rank-1 delta-rule transition matrix",
        "Pareto optimal trade-off between LRU cache capacity and prefetch lead time k",
        "amortized expected accepted tokens per round for speculative depth d under Markov rejection",
        "cache eviction miss probability under Zipfian-like heavy-tailed expert frequencies",
    ],
    "systems_prose": [
        "hybrid Gated DeltaNet and sparse top-k attention memory scaling toward 1M tokens",
        "OS page-cache eviction interactions when 40 GiB model weights compete on 16 GiB RAM",
        "direct unbuffered NVMe I/O versus OS mmap paging for sparse n-gram embedding tables",
        "trade-offs between static GPU expert layer splits and dynamic LRU expert caching",
        "why speculative multi-token verification amplifies routed expert misses on MoE models",
        "coordinating speculative rollback across recurrent SSM states and pooled indexers",
    ],
    "python_ml": [
        "PyTorch BF16 autocast training loop with straight-through INT8 weight quantization",
        "vectorized pairwise ranking loss emphasizing nonresident cold-miss experts",
        "mmap-backed multi-shard tensor store minimizing host RAM pressure under 16 GiB",
        "row-wise symmetric INT8 weight export matching C++ AVX-VNNI zp correction",
        "zstd-compressed resumable dataset pipeline with per-shard SHA-256 checksum verification",
        "calibrating speculative draft confidence thresholds using Platt scaling",
    ],
    "agentic_tool": [
        "design a structured JSON tool call schema to inspect nvme0n1 diskstats and CUDA VRAM headroom",
        "trace a multi-step debugging session checking build provenance and server health endpoints",
        "write a Python health-check parser validating OpenAI-compatible SSE completion timings",
        "plan an automated regression check suite across tokenizer, chat template, and server APIs",
    ],
    "algorithms_sql": [
        "implement a clocked second-chance page replacement simulator in Python and prove O(1) amortized step",
        "write a SQL window query aggregating per-layer cache hit rates and tail latency p99",
        "derive an online greedy knapsacking heuristic ranking expert prefetch utility per transferred byte",
        "design an interval tree tracking KV prefix checkpoints across speculative tree verification",
    ],
}


def iter_prompts(
    split: str = "train",
    seed: int = 42,
    start_idx: int = 0,
    exclude_hashes: set[str] | None = None,
) -> Iterator[PromptSpec]:
    """Deterministically yield diverse prompts partitioned cleanly across train/eval/sealed splits."""
    assert split in ("train", "eval", "sealed"), f"Unknown split: {split}"
    ex = exclude_hashes or set()
    sys_msg = (
        "You are a precise systems engineer and researcher. Provide direct, technically rigorous answers."
        if split != "math_reasoning" else "Solve carefully step by step."
    )
    i = start_idx
    while True:
        # Partition domain rotation cleanly so eval/sealed use disjoint phrasing + salt
        dom = DOMAINS[i % len(DOMAINS)]
        topics = _TOPICS[dom]
        topic = topics[(i // len(DOMAINS)) % len(topics)]
        variant = i // (len(DOMAINS) * len(topics))
        if split == "sealed":
            user_msg = (
                f"[SEALED-{seed}-{i}] Analyze {topic}. Focus specifically on invariant #{variant + 11}, "
                f"failure modes, byte budgets, and empirical verification steps."
            )
            empty_think = (i % 2 == 0)
        elif split == "eval":
            user_msg = (
                f"[EVAL-{seed}-{i}] Explain and implement {topic}, emphasizing constraint set #{variant + 3} "
                f"and edge-case boundary checks."
            )
            empty_think = (i % 3 != 0)
        else:
            user_msg = (
                f"[TRAIN-{seed}-{i}] Provide a concrete technical derivation or implementation for {topic} "
                f"(case variation {variant})."
            )
            empty_think = (i % 2 == 1)

        text = wrap_qwen4_chat(sys_msg, user_msg, empty_think=empty_think)
        h = sha256_text(text)
        i += 1
        if h in ex:
            continue
        yield PromptSpec(
            prompt_id=f"{split}_{seed}_{i - 1}",
            domain=dom,
            prompt_sha256=h,
            text=text,
            is_sealed=(split == "sealed"),
        )
