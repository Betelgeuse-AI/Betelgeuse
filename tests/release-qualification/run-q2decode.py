#!/usr/bin/env python3
"""Matched A/B/C Q2 decode reproduction, adapted from qwen4_q2_3v/final_ab.py.

Reduced token budget: spec = 3 prompts x 48 tok + warm 12 per config;
ordinary = short-code x 128 tok + warm 12 per config. Original was
5 prompts x 128 (spec) / 4 prompts x 768 (ordinary w=0)."""
import json, os, re, socket, subprocess, sys, time
from pathlib import Path
from urllib.request import Request, urlopen

HOME = Path.home()
OUT = Path('/tmp/opencode/q2decode')
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
TOKENS_FILE = Path('/tmp/opencode/q2decode-tokens.txt')

def add_tokens(n):
    cur = int(TOKENS_FILE.read_text()) if TOKENS_FILE.exists() else 0
    TOKENS_FILE.write_text(str(cur + n) + '\n')
    print(f'[tokens] +{n} total={cur+n}', flush=True)

def swap_io():
    vm = dict(re.findall(r'^(pswpin|pswpout)\s+(\d+)', Path('/proc/vmstat').read_text(), re.M))
    return int(vm.get('pswpin', 0)), int(vm.get('pswpout', 0))

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
        return json.load(r)

def proc_mem(pid):
    rss = anon = swap = 0
    try:
        for line in Path(f"/proc/{pid}/smaps_rollup").read_text().splitlines():
            if line.startswith("Rss:"): rss = int(line.split()[1])
            elif line.startswith("Swap:"): swap = int(line.split()[1])
            elif line.startswith("Anonymous:"): anon = int(line.split()[1])
    except OSError: pass
    return rss/1024.0, anon/1024.0, swap/1024.0

def run_pass(tag, server, spec, prompts, n_predict, extra_env):
    OUT.mkdir(parents=True, exist_ok=True)
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [server, "-m", str(TARGET), "--ple", str(PLE),
           "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
           "-c", "4096", "-b", "512", "-ub", "512", "-np", "1",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0",
           "--no-warmup", "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2800", "--moe-cache-cpu-share", "0"]
    if spec:
        cmd += ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
                "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
    env = os.environ.copy()
    for k in list(env):
        if k.startswith(('BEL_QSA', 'INK2_ORACLE')) or k in ('BEL_PREFILL_MIN_TOKENS', 'GGML_CUDA_DISABLE_GRAPHS'):
            del env[k]
    if spec:
        env.update(BEL_EXPERIMENTAL_DFLASH2_BATCH="1", BEL_CANONICAL_ARITHMETIC="0",
                   BEL_ADAPTIVE_TRACE="2", BEL_CUDA_GRAPH_MIN_FREE_MIB="96")
    env.update(extra_env)
    logp = OUT / f"{tag}.log"
    si0, so0 = swap_io()
    tot_tok = 0; per_prompt = []
    peak_rss = peak_anon = peak_swap = 0.0
    with logp.open("w") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
        try:
            ok = False
            for _ in range(1500):
                if proc.poll() is not None: break
                try:
                    if req(port, "health", None, 5)["status"] == "ok": ok = True; break
                except OSError: pass
                time.sleep(0.2)
            if not ok: raise RuntimeError(f"{tag}: server exited rc={proc.poll()}")
            wp = req(port, "apply-template", {
                "messages": [{"role": "user", "content": "Count 1 to 10."}],
                "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
            r0 = req(port, "completion", {"prompt": wp, "n_predict": 12, "temperature": 0, "stream": False})
            tot_tok += r0["timings"]["predicted_n"]; add_tokens(r0["timings"]["predicted_n"])
            for name, txt in prompts:
                pr = req(port, "apply-template", {
                    "messages": [{"role": "user", "content": txt}],
                    "chat_template_kwargs": {"enable_thinking": True}})["prompt"]
                ids = req(port, "tokenize", {"content": pr})["tokens"]
                t0 = time.monotonic()
                res = req(port, "completion", {
                    "prompt": ids, "n_predict": n_predict, "temperature": 0, "top_k": 1,
                    "seed": 42, "stream": False, "cache_prompt": False})
                wall = time.monotonic() - t0
                t = res["timings"]
                add_tokens(t["predicted_n"]); tot_tok += t["predicted_n"]
                rss, anon, sw = proc_mem(proc.pid)
                peak_rss = max(peak_rss, rss); peak_anon = max(peak_anon, anon); peak_swap = max(peak_swap, sw)
                per_prompt.append({"name": name, "prompt_tokens": len(ids), "n": t["predicted_n"],
                                   "ms": t["predicted_ms"], "tps": t["predicted_per_second"],
                                   "prompt_tps": t.get("prompt_per_second", 0),
                                   "draft_n": t.get("draft_n", 0), "acc": t.get("draft_n_accepted", 0),
                                   "wall_s": wall})
                print(f"[{tag}] {name:12s} ptok={len(ids)} n={t['predicted_n']} tps={t['predicted_per_second']:.2f} draft={t.get('draft_n',0)} acc={t.get('draft_n_accepted',0)}", flush=True)
        finally:
            proc.terminate()
            try: proc.wait(timeout=20)
            except subprocess.TimeoutExpired: proc.kill(); proc.wait()
    si1, so1 = swap_io()
    txt = logp.read_text()
    rds = []
    widths = {}
    for l in txt.splitlines():
        if l.startswith("ADROUND "):
            p = l.split()
            if int(p[1]) == 0: continue
            d_ms = int(p[7]) / 1000.0 if int(p[3]) else 0.0
            r_ms = int(p[8]) / 1000.0
            rds.append((int(p[6]), d_ms, r_ms, d_ms + r_ms))
            widths[int(p[1])] = widths.get(int(p[1]), 0) + 1
    http_tok = sum(x["n"] for x in per_prompt); http_ms = sum(x["ms"] for x in per_prompt)
    out = {"tag": tag, "server": server, "spec": spec, "extra_env": extra_env,
           "tok_total": tot_tok, "http_tok": http_tok, "http_tps": 1000.0*http_tok/http_ms if http_ms else 0,
           "prompts": per_prompt, "peak_rss_mib": peak_rss, "peak_anon_mib": peak_anon, "peak_swap_mib": peak_swap,
           "swapin_pages_delta": si1-si0, "swapout_pages_delta": so1-so0}
    if rds:
        tgt = sorted(r[2] for r in rds); rnd = sorted(r[3] for r in rds); n = len(rds)
        out.update({"rounds": n, "al": sum(r[0] for r in rds)/n,
                    "draft_ms": sum(r[1] for r in rds)/n, "tgt_ms": sum(tgt)/n,
                    "tgt_p90_ms": tgt[int(0.9*(n-1))], "round_ms": sum(rnd)/n,
                    "round_p90_ms": rnd[int(0.9*(n-1))],
                    "pooled_tps": 1000.0*sum(r[0] for r in rds)/sum(rnd),
                    "widths": widths})
    (OUT / f"{tag}.json").write_text(json.dumps(out, indent=2) + '\n')
    print(f"==> [{tag}] http_tps={out['http_tps']:.2f} pooled={out.get('pooled_tps',0):.2f} AL={out.get('al',0):.3f} "
          f"tgt={out.get('tgt_ms',0):.3f}ms draft={out.get('draft_ms',0):.3f}ms round={out.get('round_ms',0):.3f}ms "
          f"rounds={out.get('rounds',0)} swapIOin={si1-si0} out={so1-so0} peakSwap={peak_swap:.1f}MiB", flush=True)
    return out

def main():
    meta = json.loads((HOME / "fluxaeros-data/qwen4_q2_3e/prompts.json").read_text())
    by_name = {m["name"]: m["prompt"] for m in meta}
    by_name["short-code"] = ("Write only one short fenced Python implementation of chunks(items, size): "
        "accept any iterable, yield tuples up to size, and reject nonpositive size. Use itertools.islice. No tests or prose.")
    spec_prompts = [(n, by_name[n]) for n in ("copy-a", "novel-a", "short-code")]
    ord_prompts = [("short-code", by_name["short-code"])]
    A = str(HOME / "Betelgeuse/build/bin/bel-server")
    B = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build/bin/bel-server"))
    which = sys.argv[1] if len(sys.argv) > 1 else "all"
    res = []
    if which in ("all", "A"):
        res.append(run_pass("A-spec", A, True, spec_prompts, 48, {}))
        res.append(run_pass("A-ord", A, False, ord_prompts, 128, {}))
    if which in ("all", "B"):
        res.append(run_pass("B-spec", B, True, spec_prompts, 48, {}))
        res.append(run_pass("B-ord", B, False, ord_prompts, 128, {}))
    if which in ("all", "C"):
        res.append(run_pass("C-spec", B, True, spec_prompts, 48,
                            {"BEL_QSA_HOST_MIB": "256", "BEL_QSA_KV_FORMAT": "nvfp4"}))
        res.append(run_pass("C-ord", B, False, ord_prompts, 128,
                            {"BEL_QSA_HOST_MIB": "256", "BEL_QSA_KV_FORMAT": "nvfp4"}))
    print("TOTAL_TOKENS_FILE:", TOKENS_FILE.read_text().strip() if TOKENS_FILE.exists() else 0)

if __name__ == "__main__":
    main()
