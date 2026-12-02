#!/usr/bin/env python3
"""Drive diag_probe to collect Section 3 multiplicity histograms and Section 5 divergence ablations."""
import json
import os
from pathlib import Path
import re
import subprocess
import time
from urllib.request import urlopen, Request

ROOT = Path(__file__).resolve().parents[3]
DIAG_BIN = ROOT / "build/dspark-ii4b-results/diag/diag_probe"
OUT_DIR = ROOT / "build/dspark-ii4b-results/diag"
MODEL = str(Path(os.environ.get("BETELGEUSE_MODEL_DIR", Path.home() / "Models")) / "Inkling-2-Mini")
DRAFT = str(Path(os.environ.get("BETELGEUSE_MODEL_DIR", Path.home() / "Models")) / "Inkling-2-Mini-dspark/mtp.safetensors")
FREQ = MODEL + "/inkling2-routes-best512.freq"

PROMPTS = {
    "lru_ttl": "Write a Python implementation of a thread-safe LRU cache with per-entry TTL. Explain how the implementation handles concurrent reads and expiration.",
    "rate_limiter": "Write a Redis-backed token bucket rate limiter with atomic updates. Include the Lua script and explain how to test the race conditions.",
    "serializability": "Compare serializable isolation and snapshot isolation. Use a short PostgreSQL write-skew example, then explain two ways to prevent it.",
    "directed_cycle": "Implement directed cycle detection in Python with an iterative depth-first search. Explain how you recover the cycle path and test it.",
    "race_condition": "Review the classic race between checking whether a file exists and opening it. Explain how to safely create it, with a Python example.",
}
HELD_OUT = {
    "intervals": "Explain how to find the minimum number of meeting rooms required for a list of half-open meeting intervals. Give a Python implementation and discuss equal endpoints.",
    "replication": "Explain what a read-after-write guarantee means for a replicated task queue. Describe a concrete failure and how a session token can prevent it.",
    "utf8": "Write tests for a parser that reads UTF-8 lines from arbitrary byte chunks. Cover split code points, invalid byte sequences, and a final line without a newline.",
}


def post(base, path, body):
    req = Request(base + path, json.dumps(body).encode(), {"Content-Type": "application/json"})
    with urlopen(req, timeout=120) as r:
        return json.load(r)


def get_tokens():
    tok_cache = OUT_DIR / "prompt_tokens.json"
    if tok_cache.is_file():
        return json.loads(tok_cache.read_text())
    port = 18499
    with subprocess.Popen(
        [str(ROOT / "build/bin/bel-server"), "-m", MODEL, "-c", "16896", "-t", "5", "--parallel", "1", "--host", "127.0.0.1", "--port", str(port)],
        stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
    ) as srv:
        try:
            base = f"http://127.0.0.1:{port}"
            while True:
                try:
                    with urlopen(base + "/health", timeout=1) as r:
                        if r.status == 200:
                            break
                except OSError:
                    time.sleep(0.25)
            toks = {}
            for k, txt in {**PROMPTS, **HELD_OUT}.items():
                toks[k] = post(base, "/tokenize", {"content": txt})["tokens"]
            files = [(n, (ROOT / "common/jinja" / n).read_text()) for n in ["lexer.cpp", "parser.cpp", "runtime.cpp", "value.cpp"]]
            source = "\n\n".join(f"--- {n} ---\n{c}" for n, c in files)
            ctx = post(base, "/tokenize", {"content": "Review the following C++ source excerpts for a Jinja template engine.\n\n" + source})["tokens"]
            suf = post(base, "/tokenize", {"content": "\n\nSummarize how lexical tokens reach the evaluator. Then describe three specific edge cases that should have regression tests.\n"})["tokens"]
            toks["source_review"] = ctx[: 16384 - len(suf)] + suf
            tok_cache.write_text(json.dumps(toks))
            return toks
        finally:
            srv.terminate()
            srv.wait()


def run_diag(toks, keys, width, env_extra, log_path, n_gen=128):
    args = [
        str(DIAG_BIN), "--model", MODEL, "--serve", "--max-context", "16896",
        "--chunk", "4096", "--graph", "1", "--tc", "1", "--kv", "i8r",
        "--vram-reserve-mib", "0", "--cpu-threads", "5", "--kv-grow", "1", "--kv-grow-step", "4096",
        "--spec", "1", "--draft-checkpoint", DRAFT, "--spec-draft-n-max", str(width),
        "--expert-frequencies", FREQ,
    ]
    env = dict(os.environ,
        STRATA_NUMA_POOL="0", INK2_CPU_ACT="int8", INK2_CPU_OPT="29",
        INK2_OFF_MARGIN_MIB="64", INK2_PIN_HOST_MIB="512", INK2_RING_EXTRA="0", INK2_GPU_FETCH="1",
        INK2_SPEC_DIAG="1", INK2_DSPARK_MARKOV="folded", INK2_DSPARK_VERIFY="batched",
        **env_extra,
    )
    cmds = ""
    for k in keys:
        ids_csv = ",".join(str(x) for x in toks[k])
        cmds += f"GEN {n_gen} temperature=0 seed=42 ignore_eos=1 cache_prompt=0 {ids_csv}\n"
    cmds += "QUIT\n"
    with open(log_path, "w") as lf:
        p = subprocess.run(args, input=cmds, text=True, stdout=lf, stderr=subprocess.STDOUT, env=env, check=True)
    return Path(log_path).read_text()


def main():
    toks = get_tokens()
    short_keys = list(PROMPTS.keys())
    audit_keys = list(PROMPTS.keys()) + list(HELD_OUT.keys())

    # 1. Exact multiplicity histograms for widths 1, 3, 7 on short, and 7 on 16K
    for w in (1, 3, 7):
        out = run_diag(toks, short_keys, w, {"DIAG_HIST": "1"}, OUT_DIR / f"hist_short_w{w}.log")
        print(f"=== HIST short width={w} ===")
        for line in out.splitlines():
            if line.startswith("DIAG_HIST"):
                print(" ", line)
    out = run_diag(toks, ["source_review"], 7, {"DIAG_HIST": "1"}, OUT_DIR / "hist_16k_w7.log", n_gen=128)
    print("=== HIST 16K width=7 ===")
    for line in out.splitlines():
        if line.startswith("DIAG_HIST"):
            print(" ", line)

    # 2. Layer-by-layer dump on ALL 8 audit prompts at width=7
    out = run_diag(toks, audit_keys, 7, {"INK2_VERIFY_AUDIT": "1", "DIAG_LAYERS": "1"}, OUT_DIR / "audit_layers_baseline.log")
    print("=== AUDIT BASELINE (8 prompts) ===")
    for line in out.splitlines():
        if line.startswith(("INK2_VERIFY_AUDIT", "DIAG_LAYER_DIFF")):
            print(" ", line)

    # 3. Causal toggle ablations across all 8 audit prompts at width=7
    # toggle bits: 1=u2_moe (replace grp with decode nvfp4_u2/mxfp8), 2=conv_rn (__fmul_rn in kb_conv), 4=single_gemv (replace gemv_multi with decode gemv)
    for mask, label in [(1, "u2_moe"), (2, "conv_rn"), (4, "single_gemv"), (3, "u2_moe+conv_rn"), (5, "u2_moe+single_gemv"), (7, "u2_moe+conv_rn+single_gemv")]:
        out = run_diag(toks, audit_keys, 7, {"INK2_VERIFY_AUDIT": "1", "DIAG_TOGGLE": str(mask)}, OUT_DIR / f"audit_toggle_{mask}.log")
        audits = [l for l in out.splitlines() if l.startswith("INK2_VERIFY_AUDIT ")]
        routes = [l for l in out.splitlines() if l.startswith("INK2_VERIFY_AUDIT_ROUTES ")]
        tot_diffs = sum(int(re.search(r"argmax_diff=(\d+)", a).group(1)) for a in audits)
        max_abs = max(float(re.search(r"max_abs=([0-9.eE+-]+)", a).group(1)) for a in audits)
        tot_rows = sum(int(re.search(r"rows=(\d+)", a).group(1)) for a in audits)
        v5_diffs = sum(int(dict(t.split(":") for t in r.split()[1:])["5"]) for r in routes)
        v6_diffs = sum(int(dict(t.split(":") for t in r.split()[1:])["6"]) for r in routes)
        v47_diffs = sum(int(dict(t.split(":") for t in r.split()[1:])["47"]) for r in routes)
        print(f"=== TOGGLE {mask} ({label}): total_argmax_diff={tot_diffs}/{tot_rows} max_abs={max_abs:.6g} route_diffs(v5,v6,v47)=({v5_diffs},{v6_diffs},{v47_diffs}) ===")
        for a in audits:
            print(" ", a)


if __name__ == "__main__":
    main()
