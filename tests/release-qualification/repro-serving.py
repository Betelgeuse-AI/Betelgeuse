#!/usr/bin/env python3
"""Template / tool-calling / multimodal / API smoke tests (bounded generation)."""
import base64, json, os, socket, struct, subprocess, time, zlib
from pathlib import Path
from urllib.request import Request, urlopen, HTTPError
HOME = Path.home()
SERVER = os.environ.get("BEL_SERVER", str(Path(__file__).resolve().parents[2] / "build-final/bin/bel-server"))
TARGET = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
PLE = HOME / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
MMPROJ = HOME / "Models/Qwen4-35B-A3B-GGUF/mmproj-F16.gguf"
OUT = Path('/tmp/opencode/resident')

def req(port, path, body=None, timeout=300):
    data = None if body is None else json.dumps(body).encode()
    try:
        with urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {'Content-Type': 'application/json'}), timeout=timeout) as r:
            return r.status, json.load(r)
    except HTTPError as e:
        return e.code, json.loads(e.read() or b"{}")

def make_png(path, rgb, size=32):
    raw = b""
    for y in range(size):
        raw += b"\x00" + bytes(rgb) * size
    def chunk(typ, data):
        c = struct.pack(">I", len(data)) + typ + data
        return c + struct.pack(">I", zlib.crc32(typ + data) & 0xffffffff)
    png = b"\x89PNG\r\n\x1a\n"
    png += chunk(b"IHDR", struct.pack(">IIBBBBB", size, size, 8, 2, 0, 0, 0))
    png += chunk(b"IDAT", zlib.compress(raw))
    png += chunk(b"IEND", b"")
    Path(path).write_bytes(png)
    return base64.b64encode(png).decode()

def start(port, extra, logname):
    cmd = [SERVER, "-m", str(TARGET), "--ple", str(PLE), "--host", "127.0.0.1", "--port", str(port),
           "-c", "16384", "-b", "512", "-ub", "512", "-np", "1", "-ngl", "99",
           "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
           "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup",
           "--n-cpu-moe", "25",
           "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
           "--moe-cache-mib", "2048", "--moe-cache-cpu-share", "0"] + extra
    env = os.environ.copy()
    for k in list(env):
        if k.startswith('BEL_') or k.startswith('INK2'): del env[k]
    env.update(BEL_QSA_HOST_MIB="512", BEL_QSA_KV_FORMAT="nvfp4", BEL_QSA_HOT_MIB="16")
    logp = OUT / logname
    proc = subprocess.Popen(cmd, stdout=logp.open("w"), stderr=subprocess.STDOUT, env=env)
    for _ in range(2000):
        if proc.poll() is not None: break
        try:
            st, _ = req(port, "health", None, 3)
            if st == 200: break
        except Exception: pass
        time.sleep(0.2)
    return proc

def stop(proc):
    if proc.poll() is None:
        proc.terminate()
        try: proc.wait(timeout=15)
        except subprocess.TimeoutExpired: proc.kill(); proc.wait()

with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port = s.getsockname()[1]
proc = start(port, [], "serving.log")
assert proc.poll() is None, "server failed to start"
results = {}
try:
    # --- templates ---
    msgs = [{"role": "system", "content": "You are helpful."},
            {"role": "user", "content": "Hello"},
            {"role": "assistant", "content": "Hi there."},
            {"role": "user", "content": "Ünïcodé テスト question?"}]
    st, r = req(port, "apply-template", {"messages": msgs})
    results["template_render"] = r.get("prompt", "")[:400]
    print("template status", st, repr(results["template_render"][:200]), flush=True)
    st, r2 = req(port, "apply-template", {"messages": msgs, "chat_template_kwargs": {"enable_thinking": False}})
    results["template_nothink"] = r2.get("prompt", "")[:400]
    print("template-nothink differs:", results["template_nothink"] != results["template_render"], flush=True)
    # tokenize roundtrip
    st, tk = req(port, "tokenize", {"content": "Héllo wörld — テスト"})
    st, dt = req(port, "detokenize", {"tokens": tk["tokens"]})
    results["tokenize_roundtrip"] = dt.get("content")
    print("tokenize roundtrip:", repr(results["tokenize_roundtrip"]), flush=True)
    # models + health
    st, models = req(port, "v1/models")
    results["models"] = [m.get("id") for m in models.get("data", [])]
    print("models:", results["models"], flush=True)
    # invalid param should be HTTP error, not crash
    st, bad = req(port, "completion", {"prompt": "x", "n_predict": 4, "temperature": 99})
    results["invalid_temperature_status"] = st
    print("invalid temperature status:", st, flush=True)
    # logprobs
    st, lp = req(port, "completion", {"prompt": "The capital of France is", "n_predict": 4, "temperature": 0, "logprobs": True})
    results["logprobs_keys"] = list(lp.keys())
    print("logprobs status:", st, "finish:", lp.get("finish_reason") or (lp.get("choices") or [{}])[0].get("finish_reason"), flush=True)
    # thinking disabled chat: content should be non-empty assistant text
    st, ch = req(port, "v1/chat/completions", {"messages": [{"role": "user", "content": "What is 2+2? Answer briefly."}],
                                              "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False}})
    msg = ch["choices"][0]["message"]
    results["chat_nothink"] = {k: (v[:80] if isinstance(v, str) else v) for k, v in msg.items()}
    print("chat-nothink:", results["chat_nothink"], flush=True)

    # --- tool calling agentic loop (mock tools) ---
    fixture = Path("/tmp/opencode/mock-config.txt")
    fixture.write_text("server_port=8080\ndebug=false\n")
    tools = [
        {"type": "function", "function": {"name": "read_file", "description": "Read a text file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}}, "required": ["path"]}}},
        {"type": "function", "function": {"name": "edit_file", "description": "Replace text in a file.",
            "parameters": {"type": "object", "properties": {"path": {"type": "string"}, "old": {"type": "string"}, "new": {"type": "string"}},
                           "required": ["path", "old", "new"]}}},
    ]
    def mock_call(name, args):
        if name == "read_file":
            return Path(args["path"]).read_text()
        if name == "edit_file":
            p = Path(args["path"]); t = p.read_text()
            assert args["old"] in t
            p.write_text(t.replace(args["old"], args["new"]))
            return "edited ok"
        return "unknown tool"
    conversation = [{"role": "user", "content": f"Please read {fixture} to find the server port, then change debug=false to debug=true in that file using the tools."}]
    tool_rounds = 0
    for rnd in range(4):
        st, resp = req(port, "v1/chat/completions",
                       {"messages": conversation, "tools": tools, "tool_choice": "auto",
                        "max_tokens": 256, "chat_template_kwargs": {"enable_thinking": False}})
        msg = resp["choices"][0]["message"]
        calls = msg.get("tool_calls") or []
        print(f"tool round {rnd}: finish={resp['choices'][0].get('finish_reason')} calls={[(c['function']['name'], c['function'].get('arguments','')[:60]) for c in calls]} content={msg.get('content','')[:60]!r}", flush=True)
        if not calls:
            results["tool_final_content"] = msg.get("content", "")[:200]
            break
        tool_rounds += 1
        conversation.append({"role": "assistant", "content": msg.get("content") or "", "tool_calls": calls})
        for c in calls:
            try:
                args = json.loads(c["function"]["arguments"])
            except Exception as e:
                args = {}
                print("  BAD JSON args:", c["function"]["arguments"][:100], e, flush=True)
            out = mock_call(c["function"]["name"], args)
            conversation.append({"role": "tool", "tool_call_id": c.get("id", ""), "name": c["function"]["name"], "content": out})
    results["tool_rounds"] = tool_rounds
    results["fixture_after"] = fixture.read_text()
    print("fixture after:", repr(results["fixture_after"]), flush=True)
    # tool_choice none must not emit tool calls
    st, resp = req(port, "v1/chat/completions",
                   {"messages": [{"role": "user", "content": "Read a file using tools please."}],
                    "tools": tools, "tool_choice": "none", "max_tokens": 48,
                    "chat_template_kwargs": {"enable_thinking": False}})
    msg = resp["choices"][0]["message"]
    results["tool_choice_none_calls"] = msg.get("tool_calls")
    print("tool_choice=none calls:", msg.get("tool_calls"), flush=True)
finally:
    stop(proc)

# --- multimodal attempt (separate launch with mmproj) ---
with socket.socket() as s:
    s.bind(("127.0.0.1", 0)); port2 = s.getsockname()[1]
proc = start(port2, ["--mmproj", str(MMPROJ)], "serving-mm.log")
results["mm_server_started"] = proc.poll() is None
if results["mm_server_started"]:
    try:
        b64 = make_png("/tmp/opencode/red.png", (255, 0, 0))
        b64b = make_png("/tmp/opencode/blue.png", (0, 0, 255))
        for tag, b in (("red", b64), ("blue", b64b)):
            st, resp = req(port2, "v1/chat/completions",
                           {"messages": [{"role": "user", "content": [
                               {"type": "text", "text": "What is the dominant color of this image? Answer with one word."},
                               {"type": "image_url", "image_url": {"url": f"data:image/png;base64,{b}"}}]}],
                            "max_tokens": 48, "chat_template_kwargs": {"enable_thinking": False}})
            content = ""
            try: content = resp["choices"][0]["message"]["content"]
            except Exception: content = str(resp)[:150]
            results[f"mm_{tag}_status"] = st
            results[f"mm_{tag}_content"] = content[:100]
            print(f"mm {tag}: status={st} content={content[:80]!r}", flush=True)
            time.sleep(0.5)
    finally:
        stop(proc)
else:
    print("mm server failed to start (see serving-mm.log)", flush=True)

Path("/tmp/opencode/resident/serving.json").write_text(json.dumps(results, indent=1, default=str))
print("SERVING DONE")
