#!/usr/bin/env python3
"""Measure warm Qwen4 server throughput, streaming TTFT, and Linux process I/O."""

import argparse
import json
from pathlib import Path
import socket
import subprocess
import time
from urllib.request import Request, urlopen


PROMPTS = {
    "chat": "Help me plan a rainy weekend with two children. Include free indoor options and ways to adapt if the weather clears.",
    "coding": "Implement a stable merge of two sorted iterables in Python. Explain how to test duplicates, empty inputs, and lazy consumption.",
    "reasoning": "A reservoir fills in 6 hours from one pipe and drains in 10 hours through another. Derive the time to fill with both open and check the units.",
    "agent": "A documentation build fails after a dependency update. Write a triage plan with concrete checks, evidence to collect, and a safe rollback decision.",
}

CONTEXT = """The city library is planning a temporary branch during renovations. Its survey asks about opening hours, language accessibility, bus connections, and access to quiet study space. The team needs to compare options without assuming every visitor has internet access. It will publish draft findings for feedback and use the results to select a temporary site. """


def request(port, path, payload=None):
    data = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request(f"http://127.0.0.1:{port}/{path}", data,
                           {"Content-Type": "application/json"}), timeout=900)


def proc_fields(pid, filename, keys):
    return {name: int(value.split()[0])
            for line in Path(f"/proc/{pid}/{filename}").read_text().splitlines()
            for name, _, value in [line.partition(":")] if name in keys}


def sample(pid):
    gpu = subprocess.check_output([
        "nvidia-smi", "--query-compute-apps=pid,used_gpu_memory",
        "--format=csv,noheader,nounits",
    ], text=True)
    return {
        "gpu_mib": sum(int(mib) for row in gpu.splitlines()
                       for owner, mib in [row.split(",")] if int(owner) == pid),
        "memory_kib": proc_fields(pid, "smaps_rollup", {
            "Rss", "Pss_Anon", "Pss_File", "Locked", "Swap",
        }),
        "status_kib": proc_fields(pid, "status", {"VmHWM", "VmPin"}),
    }


def complete(port, pid, prompt, count):
    read_keys = {"read_bytes"}
    before = proc_fields(pid, "io", read_keys)
    start = time.monotonic()
    first = None
    first_reads = None
    eos = None
    tokens = []
    content = []
    with request(port, "completion", {
        "prompt": prompt, "n_predict": count, "temperature": 0, "top_k": 1,
        "seed": 42, "stream": True, "cache_prompt": False, "return_tokens": True,
    }) as response:
        for line in response:
            if not line.startswith(b"data: ") or line.startswith(b"data: [DONE]"):
                continue
            event = json.loads(line[6:])
            if event.get("content") or event.get("tokens"):
                if first is None:
                    first = time.monotonic()
                    first_reads = proc_fields(pid, "io", read_keys)["read_bytes"]
                tokens.extend(event.get("tokens", []))
                content.append(event.get("content", ""))
            if event.get("stop"):
                eos = event
    if eos is None or first is None:
        raise RuntimeError("missing completion timing or first token")
    final_reads = proc_fields(pid, "io", read_keys)["read_bytes"]
    return {
        "ttft_s": first - start,
        "elapsed_s": time.monotonic() - start,
        "read_bytes": final_reads - before["read_bytes"],
        "read_bytes_to_first_token": first_reads - before["read_bytes"],
        "timings": eos["timings"],
        "tokens": tokens,
        "text": "".join(content),
    }


def launch(args, port):
    prefix = "Qwen4-35B-A3B-UD-IQ4_XS"
    cmd = [
        str(args.server), "-m", str(args.model_dir / f"{prefix}-00001-of-00002.gguf"),
        "--ple", str(args.model_dir / f"{prefix}-00002-of-00002.gguf"),
        "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
        "-c", str(max([4096, *(length + 256 for length in args.lengths)])),
        "-b", str(args.batch), "-ub", str(args.batch), "-np", "1",
        "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
        "--load-mode", "mmap", "--lazy-mode", "on", "--cache-ram", "0",
        "--no-warmup", "-lv", "4", "--n-cpu-moe", str(args.cpu_layers),
        "-ot", rf"blk\.{args.cpu_layers}\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
    ]
    if args.cpu_mask:
        cmd.extend(["-C", args.cpu_mask, "--cpu-strict", "1"])
    if args.cache_mib:
        cmd.extend(["--moe-cache-mib", str(args.cache_mib),
                    "--moe-cache-cpu-share", str(args.cpu_share)])
    if args.mtp:
        cmd.extend([
            "--spec-type", "draft-mtp", "--spec-draft-n-min", "0",
            "--spec-draft-n-max", str(args.mtp), "--spec-draft-p-min", str(args.p_min),
        ])
    return cmd


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model-dir", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--server", type=Path, default=Path("build/bin/bel-server"))
    parser.add_argument("--cpu-layers", type=int, default=25, choices=range(40))
    parser.add_argument("--cpu-mask")
    parser.add_argument("--cache-mib", type=int, default=0)
    parser.add_argument("--cpu-share", type=float, default=0)
    parser.add_argument("--mtp", type=int, default=0, choices=range(5))
    parser.add_argument("--p-min", type=float, default=0)
    parser.add_argument("--lengths", type=int, nargs="*", default=[])
    parser.add_argument("--context-file", type=Path, help="Text to tokenize for populated-context tests")
    parser.add_argument("--page-ledger", action="store_true", help="Inspect expert residency after the timed requests")
    parser.add_argument("--batch", type=int, default=512)
    parser.add_argument("--tokens", type=int, default=96)
    args = parser.parse_args()

    args.out.mkdir(parents=True, exist_ok=False)
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    cmd = launch(args, port)
    (args.out / "command.json").write_text(json.dumps(cmd, indent=2))
    with (args.out / "server.log").open("w") as log:
        server = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            deadline = time.monotonic() + 300
            while time.monotonic() < deadline and server.poll() is None:
                try:
                    with request(port, "health", None) as health:
                        if json.load(health)["status"] == "ok":
                            break
                except OSError:
                    time.sleep(0.25)
            else:
                raise RuntimeError("server did not start")
            complete(port, server.pid, "Describe a sustainable urban planning project.", 128)
            cases = dict(PROMPTS)
            if args.lengths:
                context = (args.context_file.read_text() if args.context_file else
                           CONTEXT * (max(args.lengths) // 50 + 1))
                with request(port, "tokenize", {"content": context}) as response:
                    corpus = json.load(response)["tokens"]
                for length in args.lengths:
                    if length > len(corpus):
                        raise RuntimeError("insufficient context tokens")
                    cases[f"prefill_{length}"] = corpus[:length]
            with (args.out / "runs.jsonl").open("w") as results:
                for name, prompt in cases.items():
                    result = complete(port, server.pid, prompt,
                                      args.tokens if isinstance(prompt, str) else 1)
                    result.update(name=name, **sample(server.pid))
                    results.write(json.dumps(result) + "\n")
                    results.flush()
            if args.page_ledger:
                from expert_pages import expert_pages

                ledger = expert_pages(server.pid, Path(cmd[2]), Path(cmd[4]), args.cpu_layers, args.mtp)
                (args.out / "expert-pages.json").write_text(json.dumps(ledger, indent=2))
        finally:
            server.terminate()
            try:
                server.wait(timeout=20)
            except subprocess.TimeoutExpired:
                server.kill()
                server.wait()


if __name__ == "__main__":
    main()
