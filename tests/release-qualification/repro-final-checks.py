#!/usr/bin/env python3
"""Final release checks: streaming tool deltas, thinking-off retention,
regeneration, older-divergent fallback, spec+snapshot, cancellation."""
import json, os, socket, subprocess, time
from pathlib import Path
from urllib.request import Request, urlopen, HTTPError
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
DRAFT = HOME / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
OUT = Path('/tmp/opencode/resident')

def start(extra, env_extra, logname, ctx="32768"):
    with socket.socket() as s:
        s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", ctx, "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-kvu", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"] + extra
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="1024", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
    env.update(env_extra)
    proc = subprocess.Popen(cmd, stdout=(OUT / logname).open("w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(2500):
        if proc.poll() is not None: break
        try:
            if req(port, "health", None, 3)[0] == 200: break
        except Exception: pass
        time.sleep(0.2)
    assert proc.poll() is None, f"start failed {logname} rc={proc.poll()}"
    return proc, port

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

def req(port, path, body=None, timeout=600):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
            return r.status, json.load(r)
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

def stream_chat(port, body, max_chunks=None):
    data = json.dumps(body).encode()
    r = Request(f"http://127.0.0.1:{port}/v1/chat/completions", data, {'Content-Type': 'application/json'})
    chunks = []
    with urlopen(r, timeout=300) as resp:
        for line in resp:
            line = line.decode().strip()
            if line.startswith("data:"):
                payload = line[5:].strip()
                if payload == "[DONE]": break
                try: chunks.append(json.loads(payload))
                except Exception: pass
                if max_chunks and len(chunks) >= max_chunks: break
    return chunks

R = {}
# ---------- ordinary server: streaming tools, thinking-off retention, cancellation ----------
proc, port = start([], {}, "final-ordinary.log")
try:
    tools = [{"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
              "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}}]
    chunks = stream_chat(port, {"messages": [{"role": "user", "content": "Read the file /tmp/opencode/mock-config.txt using the tool."}],
                                "tools": tools, "tool_choice": "auto", "max_tokens": 96, "stream": True,
                                "chat_template_kwargs": {"enable_thinking": False}})
    assembled = {}
    finish = None
    for c in chunks:
        ch = c["choices"][0] if c.get("choices") else {}
        finish = ch.get("finish_reason") or finish
        for tc in (ch.get("delta") or {}).get("tool_calls") or []:
            idx = tc.get("index", 0)
            a = assembled.setdefault(idx, {"id": "", "name": "", "arguments": ""})
            a["id"] += tc.get("id") or ""
            fn = tc.get("function") or {}
            a["name"] += fn.get("name") or ""
            a["arguments"] += fn.get("arguments") or ""
    R["stream_tool"] = {"n_chunks": len(chunks), "finish": finish, "assembled": assembled}
    print("STREAM TOOL:", json.dumps(R["stream_tool"])[:300], flush=True)
    # thinking-off multi-turn retention (long user text >8192 tokens? use 9000-token user msg via repetition)
    long_user = "Describe the northern wall survey in detail. " * 350
    st, c1 = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": long_user}],
                                              "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
    m1 = c1["choices"][0]["message"]
    st, c2 = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": long_user},
                                                            {"role": "assistant", "content": m1.get("content") or ""},
                                                            {"role": "user", "content": "Continue with one more sentence."}],
                                              "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
    u1, u2 = c1.get("usage", {}), c2.get("usage", {})
    R["thinkoff_turns"] = {"t1_prompt": u1.get("prompt_tokens"), "t1_cached": (u1.get("prompt_tokens_details") or {}).get("cached_tokens"),
                           "t2_prompt": u2.get("prompt_tokens"), "t2_cached": (u2.get("prompt_tokens_details") or {}).get("cached_tokens"),
                           "t2_content": (c2["choices"][0]["message"].get("content") or "")[:60]}
    print("THINKOFF:", R["thinkoff_turns"], flush=True)
    # regeneration: resend turn1 only
    st, c3 = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": long_user}],
                                              "max_tokens": 32, "chat_template_kwargs": {"enable_thinking": False}})
    u3 = c3.get("usage", {})
    R["regen"] = {"prompt": u3.get("prompt_tokens"), "cached": (u3.get("prompt_tokens_details") or {}).get("cached_tokens"),
                  "content": (c3["choices"][0]["message"].get("content") or "")[:60],
                  "matches_turn1": (c3["choices"][0]["message"].get("content") or "") == (m1.get("content") or "")}
    print("REGEN:", R["regen"], flush=True)
    # cancellation: start stream, break after 1 chunk, then health + new request
    try:
        stream_chat(port, {"messages": [{"role": "user", "content": "Write a long story about a wall."}],
                           "max_tokens": 512, "stream": True}, max_chunks=1)
        R["cancel"] = "client-disconnect-ok"
    except Exception as e:
        R["cancel"] = f"client-disconnect ({type(e).__name__})"
    time.sleep(1.0)
    st, h = req(port, "health")
    st, again = req(port, "completion", {"prompt": "The capital of France is", "n_predict": 4, "temperature": 0})
    R["after_cancel"] = {"health": st, "completion": again.get("content", "")[:40]}
    print("CANCEL:", R["cancel"], R["after_cancel"], flush=True)
    # older divergent (edit at 1000 in 20000-token prompt -> outside snapshot window)
    base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})[1]["tokens"]
    def prompt(n, off=0):
        ids = []
        while len(ids) < n + off: ids += base
        return ids[off:off+n]
    p1 = prompt(20000)
    r1 = req(port, "completion", {"prompt": p1, "n_predict": 8, "temperature": 0, "cache_prompt": True})[1]
    p_old = p1[:1000] + prompt(60, off=500)[:60] + p1[1060:]
    r_old = req(port, "completion", {"prompt": p_old, "n_predict": 8, "temperature": 0, "cache_prompt": True})[1]
    R["older_divergent"] = {"newly": r_old["timings"]["prompt_n"], "total": len(p_old),
                            "content": r_old["content"][:40]}
    print("OLDER-DIVERGENT:", R["older_divergent"], flush=True)
finally:
    stop(proc)

# ---------- spec server: snapshot restore after speculative decoding + rejection-heavy prompt ----------
spec_args = ["--spec-type", "draft-dflash2", "-md", str(DRAFT), "-ngld", "99",
             "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
             "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
proc, port = start(spec_args, {"BEL_CANONICAL_ARITHMETIC": "0"}, "final-spec.log")
try:
    base = req(port, "tokenize", {"content": "The history of the northern wall begins with a survey party. " * 8})[1]["tokens"]
    def prompt(n, off=0):
        ids = []
        while len(ids) < n + off: ids += base
        return ids[off:off+n]
    p1 = prompt(20000)
    r1 = req(port, "completion", {"prompt": p1, "n_predict": 32, "temperature": 0, "cache_prompt": True})[1]
    alt = req(port, "tokenize", {"content": "A completely different caravan route was charted instead. " * 4})[1]["tokens"]
    p2 = p1[:15000] + alt[:8] + p1[15008:]
    r2 = req(port, "completion", {"prompt": p2, "n_predict": 32, "temperature": 0, "cache_prompt": True})[1]
    R["spec_snapshot"] = {"turn2_newly": r2["timings"]["prompt_n"], "draft_acc": r2["timings"].get("draft_n_accepted"),
                          "content": r2["content"][:50]}
    print("SPEC-SNAPSHOT:", R["spec_snapshot"], flush=True)
    # rejection-heavy: random-ish token salad prompt (low draft acceptance expected)
    salad = req(port, "tokenize", {"content": "zebra quantum flux capacitor underwhelming vexillology jambalaya quasar nimbus fjord glycol xvii waltz kernel nebula onyx penguin quartz vortex umbra zenith " * 30})[1]["tokens"]
    rr = req(port, "completion", {"prompt": salad, "n_predict": 32, "temperature": 0})[1]
    R["spec_reject_heavy"] = {"draft": rr["timings"].get("draft_n"), "acc": rr["timings"].get("draft_n_accepted"),
                              "content": rr["content"][:50]}
    print("SPEC-REJECT:", R["spec_reject_heavy"], flush=True)
    # stochastic smoke (temperature 0.8): coherence + no crash (contract by construction)
    rs = req(port, "completion", {"prompt": salad[:200], "n_predict": 32, "temperature": 0.8, "seed": 7})[1]
    R["spec_stochastic"] = {"acc": rs["timings"].get("draft_n_accepted"), "content": rs["content"][:60]}
    print("SPEC-STOCHASTIC:", R["spec_stochastic"], flush=True)
finally:
    stop(proc)

Path("/tmp/opencode/resident/final-checks.json").write_text(json.dumps(R, indent=1, default=str))
print("FINAL CHECKS DONE")
