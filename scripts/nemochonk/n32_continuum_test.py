#!/usr/bin/env python3
"""N32 Betelgeuse Continuum end-to-end validation and 128K checkpoint harness.

Run inside: systemd-run --user --scope -p MemoryMax=14G -p MemorySwapMax=0
Requires idle GPU (no other compute client).
"""

import argparse
import hashlib
import json
import os
import shutil
import subprocess
import sys
import threading
import time
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).parent))
import n19_prefill_test as n19
from n21_bench import REUSE_PATH, build_prompt_tokens, poll_proc_mem

DEFAULT_PORT = 18462


def gpu_free_check() -> None:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-compute-apps=pid", "--format=csv,noheader"]
    ).strip()
    if out:
        raise RuntimeError(f"GPU busy: {out.decode()}")


def gpu_mem_used_mib() -> int:
    out = subprocess.check_output(
        ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"]
    ).decode().strip()
    return int(out.splitlines()[0])


def make_env(host_mib: int, continuum_dir: Path, length: int, extra_env: dict, trace_path: Path | None = None) -> dict:
    env = {k: v for k, v in os.environ.items() if not k.startswith("BEL_NEMO_") and not k.startswith("BEL_CONTINUUM_")}
    for k in (
        "SINGLE_PASS NO_SHADOW EARLY_ROUTE BF16_GEMV BF16_WINDOW BF16_DENSE "
        "BF16_EXACT BF16_PROJECTIONS BF16_C42 BF16_ROW7 BF16_ROWOFF BF16_768 "
        "ASYNC_EVENT SUBMIT_FIRST REUSE_GPU NO_PF_RESERVE SPLIT2 LAYER_PREFILL "
        "BASINKV SCHED_MODE"
    ).split():
        env["BEL_NEMO_" + k] = "1"
    env.update(
        BEL_NEMO_NSS=n19.NSS,
        BEL_NEMO_REUSE=REUSE_PATH,
        BEL_NEMO_VICTIM_MIB=str(host_mib),
        BEL_NEMO_REUSE_THRESH="95",
        BEL_NEMO_ROUTER_BF16="2",
        BEL_NEMO_MXFP4_FAST="0",
        BEL_NEMO_NSS_DEPTH="10",
        BEL_NEMO_HOST_SAMPLE="0",
        BEL_NEMO_EXP_SEG_KB="256",
        BEL_PHASE_PREFILL="0",
        BEL_PREFILL_MIN_TOKENS="2097152",
        BEL_NEMO_PF_MIN="512",
        BEL_CONTINUUM_DIR=str(continuum_dir),
    )
    if length >= 512:
        env.update(
            BEL_NEMO_PF_CHUNK="65536",
            BEL_NEMO_PF_SLAB="32",
            BEL_NEMO_PF_TILE="1024",
            BEL_NEMO_PF_IO_QD="4",
            BEL_NEMO_PF_IO_MB="2",
            BEL_NEMO_PF_SEED_MODE="1",
            BEL_NEMO_PF_SEED_GPU="1",
            BEL_NEMO_PF_SEED_GPU_DIRECT="1",
            BEL_NEMO_PF_SEED_REUSE="1",
        )
    env.update(extra_env)
    if trace_path is not None:
        env["LLAMA_MOE_CACHE_TRACE"] = str(trace_path)
    return env


def start_server(binary: str, port: int, gpu_mib: int, ctx: int, batch: int, env: dict, log_path: Path):
    gpu_free_check()
    ot = "^blk[.][0-9]+[.](attn_(q|k|v|gate|output)|ffn_gate_inp)[.]weight$=CPU"
    cmd = [
        binary, "-m", n19.MODEL, "-ngl", "99", "--cpu-moe", "-ot", ot,
        "--moe-cache-mib", str(gpu_mib),
        "-c", str(ctx), "-b", str(batch), "-ub", "32",
        "-ctk", "f16", "-ctv", "f16",
        "-np", "1", "-t", "6", "--no-webui", "--no-warmup",
        "--ctx-checkpoints", "0", "--port", str(port),
    ]
    log_f = open(log_path, "w")
    proc = subprocess.Popen(cmd, env=env, stdout=log_f, stderr=subprocess.STDOUT)
    mem = {}
    stop = threading.Event()
    mon = threading.Thread(target=poll_proc_mem, args=(proc.pid, stop, mem), daemon=True)
    mon.start()
    n19.wait_health(port, proc, timeout=240)
    return proc, log_f, stop, mon, mem


def stop_server(proc, log_f, stop, mon):
    stop.set()
    mon.join(timeout=5)
    n19.stop_server(proc, log_f)


def tokenize(port: int, text: str, add_special: bool = True) -> list[int]:
    r = requests.post(f"http://127.0.0.1:{port}/tokenize", json={"content": text, "add_special": add_special}, timeout=120)
    r.raise_for_status()
    return r.json()["tokens"]


def complete(port: int, prompt, n_predict: int, temperature: float = 0.0, seed: int = 42, cache_prompt: bool = True) -> dict:
    body = {
        "prompt": prompt,
        "n_predict": n_predict,
        "temperature": temperature,
        "seed": seed,
        "cache_prompt": cache_prompt,
        "ignore_eos": True,
        "return_tokens": True,
        "stream": True,
    }
    t_req = time.monotonic()
    t_first = None
    times = []
    ids = []
    text = []
    timing = {}
    with requests.post(f"http://127.0.0.1:{port}/completion", json=body, stream=True, timeout=600) as r:
        r.raise_for_status()
        for line in r.iter_lines(chunk_size=1):
            if not line.startswith(b"data: "):
                continue
            d = json.loads(line[6:])
            if d.get("stop"):
                timing = d.get("timings", {})
                break
            now = time.monotonic()
            if t_first is None:
                t_first = now
            times.append(now)
            ids.extend(d.get("tokens", []))
            text.append(d.get("content", ""))
    return {
        "tokens": ids,
        "text": "".join(text),
        "digest": hashlib.sha256(json.dumps([ids, text]).encode()).hexdigest(),
        "timings": timing,
        "ttft_ms": (t_first - t_req) * 1000.0 if t_first else 0.0,
        "decode_ms": (times[-1] - times[0]) * 1000.0 if len(times) > 1 else 0.0,
        "tok_s": (len(times) - 1) / (times[-1] - times[0]) if len(times) > 1 else 0.0,
    }


def mct_payload_sha(path: Path) -> tuple[int, str]:
    if not path.exists():
        return 0, ""
    raw = path.read_bytes()
    # Skip 40-byte header if MCT1 format, otherwise hash entire payload.
    return len(raw), hashlib.sha256(raw).hexdigest()


def run_short_parity(args) -> dict:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cdir = out / "continuum"
    if cdir.exists():
        shutil.rmtree(cdir)
    results = {}

    extra = {"BEL_NEMO_REUSE_EPOCH": "1", "BEL_NEMO_REUSE_SLOW_PWR": "1.5", "BEL_NEMO_REUSE_SLOW_HL": "128"}
    prompt_text = (
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Explain how Raft consensus ensures leader completeness, "
        "including log matching and election restrictions, concisely.[/INST]"
    )
    ext_suffix = "\n\nNow summarize the safety invariant in one numbered list."
    alt_text = (
        "[MODEL_SETTINGS]{\"reasoning_effort\": \"high\"}[/MODEL_SETTINGS]"
        "[INST]Explain how Paxos differs from Raft consensus.[/INST]"
    )

    # 1. Control run: prefill -> generate 64 greedy -> also save checkpoint right after prefill (before gen)
    # To get exact uninterrupted control AFTER prefill: first run prefill + save + gen on same process!
    env1 = make_env(args.host, cdir, 0, extra, out / "ctrl.mct")
    p, lf, st, mon, mem1 = start_server(args.binary, args.port, args.gpu, 4096, 2048, env1, out / "ctrl.log")
    try:
        ptoks = tokenize(args.port, prompt_text)
        ext_toks = tokenize(args.port, ext_suffix, add_special=False)
        alt_toks = tokenize(args.port, alt_text)
        print(f"short prompt tokens={len(ptoks)} ext={len(ext_toks)} alt={len(alt_toks)}", flush=True)

        # Prefill prompt once (n_predict=0 saves exact post-prefill state with pending logits)
        # Wait: server handles n_predict=1 cleanly; let's prefill with n_predict=1 for control,
        # OR check: run prefill with n_predict=1 + save after? Wait: n_predict=1 adds 1 token to slot?
        # No! slot.prompt.tokens stays exact prompt tokens until sampled token is fed back on step 2!
        # Even cleaner: uninterrupted control runs n_predict=64 from cold prompt.
        ctrl = complete(args.port, ptoks, n_predict=64, temperature=0.0, seed=42, cache_prompt=True)
        print(f"CTRL greedy: cached={ctrl['timings'].get('cache_n')} proc={ctrl['timings'].get('prompt_n')} digest={ctrl['digest'][:16]}", flush=True)

        # Now prefill exact prompt on fresh slot via erase -> n_predict=1?
        # Check: in a fresh run below, we test save -> shutdown -> restart -> restore -> generate 64!
        # First let's erase slot and save exact post-prefill state (n_predict=0 leaves exact prompt).
        requests.post(f"http://127.0.0.1:{args.port}/slots/0?action=erase", timeout=30)
        # Also test stochastic control on exact same prompt with seed=1234, temp=0.8.
        ctrl_st = complete(args.port, ptoks, n_predict=32, temperature=0.8, seed=1234, cache_prompt=True)
        print(f"CTRL stoch: digest={ctrl_st['digest'][:16]}", flush=True)

        # Prefill exact prompt with n_predict=1; in server-context, slot.prompt.tokens = ptoks.
        pre1 = complete(args.port, ptoks, n_predict=1, temperature=0.0, seed=42, cache_prompt=False)
        sv = requests.post(
            f"http://127.0.0.1:{args.port}/continuum/save",
            json={"id_slot": 0, "name": "short_raft", "pin": True, "save_experts": True, "include_logits": True, "include_sampler": True},
            timeout=120,
        )
        sv.raise_for_status()
        svj = sv.json()
        print("SAVE:", json.dumps(svj), flush=True)
        results["save"] = svj
        results["pre1_first_tok"] = pre1["tokens"]

        # Test prompt extension on live server (append ext_toks to exact ptoks)
        ctrl_ext = complete(args.port, ptoks + ext_toks, n_predict=32, temperature=0.0, seed=42, cache_prompt=True)
        print(f"CTRL ext: cached={ctrl_ext['timings'].get('cache_n')} proc={ctrl_ext['timings'].get('prompt_n')} digest={ctrl_ext['digest'][:16]}", flush=True)
    finally:
        stop_server(p, lf, st, mon)

    # 2. Restart fresh process -> restore Mode A (empty) -> generate 64 greedy (0 prompt tokens reprocessed!)
    for mode in ("empty", "saved"):
        env_r = make_env(args.host, cdir, 0, extra, out / f"restore_{mode}.mct")
        p, lf, st, mon, mem_r = start_server(args.binary, args.port, args.gpu, 4096, 2048, env_r, out / f"restore_{mode}.log")
        try:
            rj = requests.post(
                f"http://127.0.0.1:{args.port}/continuum/restore",
                json={"name": "short_raft", "id_slot": 0, "expert_mode": mode, "verify_checksums": True, "return_logits_sha256": True},
                timeout=120,
            )
            rj.raise_for_status()
            rest = rj.json()
            print(f"RESTORE[{mode}]:", json.dumps(rest), flush=True)

            # Generate 64 greedy tokens without reprocessing prompt
            gen = complete(args.port, ptoks, n_predict=64, temperature=0.0, seed=42, cache_prompt=True)
            match = (gen["tokens"] == ctrl["tokens"])
            print(f"GEN[{mode}]: cached={gen['timings'].get('cache_n')} proc={gen['timings'].get('prompt_n')} match_ctrl={match} digest={gen['digest'][:16]} ttft_ms={gen['ttft_ms']:.1f}", flush=True)

            # Prefix lookup tests
            pl_exact = requests.post(f"http://127.0.0.1:{args.port}/continuum/prefix-lookup", json={"tokens": ptoks + ext_toks}, timeout=30).json()
            pl_alt = requests.post(f"http://127.0.0.1:{args.port}/continuum/prefix-lookup", json={"tokens": alt_toks}, timeout=30).json()
            print(f"PREFIX[{mode}]: exact_ext={pl_exact.get('found')}/{pl_exact.get('match_len')} alt={pl_alt.get('found')}/{pl_alt.get('match_len')}", flush=True)

            results[f"restore_{mode}"] = rest
            results[f"gen_{mode}"] = {
                "match_ctrl": match,
                "digest": gen["digest"],
                "ctrl_digest": ctrl["digest"],
                "cache_n": gen["timings"].get("cache_n"),
                "prompt_n": gen["timings"].get("prompt_n"),
                "ttft_ms": gen["ttft_ms"],
                "tok_s": gen["tok_s"],
                "peak_mem": mem_r,
            }
            if mode == "empty":
                # Also verify prompt extension after fresh restore
                rj2 = requests.post(
                    f"http://127.0.0.1:{args.port}/continuum/restore",
                    json={"name": "short_raft", "id_slot": 0, "expert_mode": "preserve", "verify_checksums": True, "return_logits_sha256": True},
                    timeout=120,
                )
                rj2.raise_for_status()
                ext = complete(args.port, ptoks + ext_toks, n_predict=32, temperature=0.0, seed=42, cache_prompt=True)
                ext_match = (ext["tokens"] == ctrl_ext["tokens"])
                print(f"EXT[preserve]: cached={ext['timings'].get('cache_n')} proc={ext['timings'].get('prompt_n')} match_ctrl_ext={ext_match} digest={ext['digest'][:16]}", flush=True)
                results["ext_preserve"] = {
                    "match_ctrl_ext": ext_match,
                    "cache_n": ext["timings"].get("cache_n"),
                    "prompt_n": ext["timings"].get("prompt_n"),
                    "digest": ext["digest"],
                    "ctrl_ext_digest": ctrl_ext["digest"],
                }

                # Deterministic stochastic continuation test
                rj3 = requests.post(
                    f"http://127.0.0.1:{args.port}/continuum/restore",
                    json={"name": "short_raft", "id_slot": 0, "expert_mode": "empty", "verify_checksums": True},
                    timeout=120,
                )
                rj3.raise_for_status()
                gen_st = complete(args.port, ptoks, n_predict=32, temperature=0.8, seed=1234, cache_prompt=True)
                st_match = (gen_st["tokens"] == ctrl_st["tokens"])
                print(f"STOCH[empty]: match={st_match} digest={gen_st['digest'][:16]} ctrl={ctrl_st['digest'][:16]}", flush=True)
                results["stoch_empty"] = {"match": st_match, "digest": gen_st["digest"], "ctrl": ctrl_st["digest"]}

                # Fault injection: verify missing/corrupt blob fails closed!
                blobs = list((cdir / "blobs").rglob("*.blob"))
                target_blob = blobs[0]
                orig_bytes = target_blob.read_bytes()
                try:
                    mut = bytearray(orig_bytes)
                    mut[0] ^= 0xFF
                    target_blob.write_bytes(bytes(mut))
                    bad_r = requests.post(
                        f"http://127.0.0.1:{args.port}/continuum/restore",
                        json={"name": "short_raft", "id_slot": 0, "expert_mode": "empty", "verify_checksums": True},
                        timeout=60,
                    )
                    print(f"CORRUPT_BLOB status={bad_r.status_code} body={bad_r.text[:160]}", flush=True)
                    results["corrupt_blob_status"] = bad_r.status_code
                finally:
                    target_blob.write_bytes(orig_bytes)

                # Test truncated blob
                try:
                    target_blob.write_bytes(orig_bytes[:-1] if len(orig_bytes) > 1 else b"")
                    bad_t = requests.post(
                        f"http://127.0.0.1:{args.port}/continuum/restore",
                        json={"name": "short_raft", "id_slot": 0, "expert_mode": "empty", "verify_checksums": True},
                        timeout=60,
                    )
                    print(f"TRUNC_BLOB status={bad_t.status_code} body={bad_t.text[:160]}", flush=True)
                    results["trunc_blob_status"] = bad_t.status_code
                finally:
                    target_blob.write_bytes(orig_bytes)

                # Test GET /continuum & inspect
                st_info = requests.get(f"http://127.0.0.1:{args.port}/continuum", timeout=30).json()
                insp = requests.post(f"http://127.0.0.1:{args.port}/continuum/inspect", json={"name": "short_raft", "verify": True}, timeout=60).json()
                results["status_api"] = st_info
                results["inspect_verified"] = insp.get("verified")
        finally:
            stop_server(p, lf, st, mon)

    (out / "short_results.json").write_text(json.dumps(results, indent=2))
    return results


def run_long_canonical(args) -> dict:
    out = args.out
    out.mkdir(parents=True, exist_ok=True)
    cdir = Path(args.continuum_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    extra = {
        "BEL_NEMO_REUSE_EPOCH": "1",
        "BEL_NEMO_REUSE_SLOW_PWR": "1.5",
        "BEL_NEMO_REUSE_SLOW_HL": "128",
        "BEL_NEMO_PF_RING": "12",
        "BEL_NEMO_BASINKV_RAM_MIB": str(args.bkv_ram),
        "BEL_NEMO_BASINKV_SSD": str(out / "bkv_scratch.bin"),
    }
    length = args.length
    ctx = length + 4096
    results = {}

    # Single authorized prefill -> save canonical pinned checkpoint -> generate 128 greedy control
    env1 = make_env(args.host, cdir, length, extra, out / "prefill.mct")
    p, lf, st, mon, mem1 = start_server(args.binary, args.port, args.gpu, ctx, 65536, env1, out / "prefill.log")
    try:
        ptoks = build_prompt_tokens(args.port, length, "analysis")
        print(f"LONG canonical length={len(ptoks)}", flush=True)
        t0 = time.monotonic()
        pre = complete(args.port, ptoks, n_predict=1, temperature=0.0, seed=42, cache_prompt=False)
        t_prefill = time.monotonic() - t0
        print(f"LONG prefill done in {t_prefill:.2f}s first_tok={pre['tokens']} timings={pre['timings']}", flush=True)

        sv = requests.post(
            f"http://127.0.0.1:{args.port}/continuum/save",
            json={
                "id_slot": 0, "name": args.name, "pin": True,
                "save_experts": True, "include_logits": True, "include_sampler": True,
            },
            timeout=300,
        )
        sv.raise_for_status()
        svj = sv.json()
        print("LONG SAVE:", json.dumps(svj), flush=True)
        results["prefill_s"] = t_prefill
        results["prefill_timings"] = pre["timings"]
        results["save"] = svj

        # Generate 128 tokens directly as uninterrupted reference
        ctrl = complete(args.port, ptoks, n_predict=args.gen, temperature=0.0, seed=42, cache_prompt=True)
        print(f"LONG CTRL gen={args.gen}: cached={ctrl['timings'].get('cache_n')} proc={ctrl['timings'].get('prompt_n')} tok_s={ctrl['tok_s']:.2f} digest={ctrl['digest'][:16]}", flush=True)
        results["ctrl"] = {
            "digest": ctrl["digest"],
            "tokens": ctrl["tokens"],
            "tok_s": ctrl["tok_s"],
            "timings": ctrl["timings"],
            "peak_mem": mem1,
            "vram_used_mib": gpu_mem_used_mib(),
        }
    finally:
        stop_server(p, lf, st, mon)

    # Restart fresh process and restore canonical checkpoint (Mode A empty + Mode C saved)!
    for mode in ("empty", "saved"):
        env_r = make_env(args.host, cdir, length, extra, out / f"restore_{mode}.mct")
        p, lf, st, mon, mem_r = start_server(args.binary, args.port, args.gpu, ctx, 65536, env_r, out / f"restore_{mode}.log")
        try:
            t_r0 = time.monotonic()
            rj = requests.post(
                f"http://127.0.0.1:{args.port}/continuum/restore",
                json={
                    "name": args.name, "id_slot": 0, "expert_mode": mode,
                    "verify_checksums": True, "restore_logits": True, "return_logits_sha256": True,
                },
                timeout=300,
            )
            rj.raise_for_status()
            rest = rj.json()
            t_r_wall = (time.monotonic() - t_r0) * 1000.0
            vram = gpu_mem_used_mib()
            print(f"LONG RESTORE[{mode}] wall={t_r_wall:.1f}ms vram={vram}MiB:", json.dumps(rest), flush=True)

            gen = complete(args.port, ptoks, n_predict=args.gen, temperature=0.0, seed=42, cache_prompt=True)
            match = (gen["tokens"] == ctrl["tokens"])
            print(
                f"LONG GEN[{mode}]: match={match} cached={gen['timings'].get('cache_n')} "
                f"proc={gen['timings'].get('prompt_n')} ttft_ms={gen['ttft_ms']:.1f} "
                f"tok_s={gen['tok_s']:.2f} digest={gen['digest'][:16]}",
                flush=True,
            )
            results[f"restore_{mode}"] = rest
            results[f"restore_{mode}_wall_ms"] = t_r_wall
            results[f"restore_{mode}_vram_mib"] = vram
            results[f"gen_{mode}"] = {
                "match_ctrl": match,
                "digest": gen["digest"],
                "cache_n": gen["timings"].get("cache_n"),
                "prompt_n": gen["timings"].get("prompt_n"),
                "ttft_ms": gen["ttft_ms"],
                "tok_s": gen["tok_s"],
                "peak_mem": mem_r,
            }
        finally:
            stop_server(p, lf, st, mon)

    (out / f"long_{args.name}_results.json").write_text(json.dumps(results, indent=2))
    return results


def main():
    ap = argparse.ArgumentParser(description=__doc__)
    sub = ap.add_subparsers(dest="cmd", required=True)

    p_short = sub.add_parser("short")
    p_short.add_argument("out", type=Path)
    p_short.add_argument("--binary", default=n19.BIN)
    p_short.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_short.add_argument("--gpu", type=int, default=5376)
    p_short.add_argument("--host", type=int, default=10240)

    p_long = sub.add_parser("long")
    p_long.add_argument("out", type=Path)
    p_long.add_argument("--continuum-dir", default=str(Path.home() / ".cache/betelgeuse/continuum"))
    p_long.add_argument("--name", default="nemo_128k_analysis_v1")
    p_long.add_argument("--length", type=int, default=131072)
    p_long.add_argument("--gen", type=int, default=128)
    p_long.add_argument("--bkv-ram", type=int, default=1056)
    p_long.add_argument("--binary", default=n19.BIN)
    p_long.add_argument("--port", type=int, default=DEFAULT_PORT)
    p_long.add_argument("--gpu", type=int, default=5376)
    p_long.add_argument("--host", type=int, default=11776)

    args = ap.parse_args()
    os.umask(0o077)
    if args.cmd == "short":
        run_short_parity(args)
    else:
        run_long_canonical(args)


if __name__ == "__main__":
    main()
