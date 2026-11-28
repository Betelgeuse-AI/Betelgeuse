#!/usr/bin/env python3
"""Fresh matched bel-server validation for the v0.8.0 release.

Starts one server per configuration, sends a 16K prompt twice (cold and warm
full prefill) and five real short work items, samples process and GPU memory,
and records output hashes for oracle on/off parity checks.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import statistics
import subprocess
import threading
import time
import urllib.request
from pathlib import Path

HERE = Path(__file__).resolve().parent
PROMPTS = Path(__file__).resolve().parents[1] / "phase-aware-residency" / "prompts"
SHORT = ["lru_ttl", "directed_cycle", "race_condition", "rate_limiter", "serializability"]


def post(base: str, path: str, body: dict, timeout: int = 1800) -> dict:
    request = urllib.request.Request(
        base + path,
        data=json.dumps(body).encode(),
        headers={"Content-Type": "application/json"},
    )
    with urllib.request.urlopen(request, timeout=timeout) as response:
        return json.load(response)


def wait_health(base: str, proc: subprocess.Popen, timeout: float = 240.0) -> float:
    start = time.monotonic()
    while time.monotonic() - start < timeout:
        if proc.poll() is not None:
            raise SystemExit(f"server exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(base + "/health", timeout=2) as response:
                if response.status == 200:
                    return time.monotonic() - start
        except Exception:
            time.sleep(0.25)
    raise SystemExit("server did not become healthy in time")


class MemorySampler:
    def __init__(self, pid: int):
        self.pid = pid
        self.peak_rss_kib = 0
        self.peak_hwm_kib = 0
        self.peak_vram_mib = 0
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def start(self) -> None:
        self.thread.start()

    def finish(self) -> None:
        self.stop.set()
        self.thread.join(timeout=5)

    def _run(self) -> None:
        status = Path(f"/proc/{self.pid}/status")
        while not self.stop.is_set():
            try:
                text = status.read_text()
                for line in text.splitlines():
                    if line.startswith("VmRSS:"):
                        self.peak_rss_kib = max(self.peak_rss_kib, int(line.split()[1]))
                    elif line.startswith("VmHWM:"):
                        self.peak_hwm_kib = max(self.peak_hwm_kib, int(line.split()[1]))
            except OSError:
                pass
            try:
                out = subprocess.check_output(
                    ["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                    text=True,
                    timeout=5,
                )
                for line in out.splitlines():
                    parts = [part.strip() for part in line.split(",")]
                    if len(parts) >= 2 and parts[0] == str(self.pid):
                        self.peak_vram_mib = max(self.peak_vram_mib, int(float(parts[1])))
            except Exception:
                pass
            self.stop.wait(0.2)


def request(base: str, prompt: str, generated: int) -> dict:
    body = {
        "prompt": prompt,
        "max_tokens": generated,
        "temperature": 0.0,
        "top_k": 0,
        "top_p": 1.0,
        "min_p": 0.0,
        "ignore_eos": True,
        "cache_prompt": True,
        "stream": False,
    }
    wall_start = time.monotonic()
    result = post(base, "/v1/completions", body)
    wall_ms = (time.monotonic() - wall_start) * 1000.0
    timings = result["timings"]
    text = result["choices"][0]["text"]
    return {
        "prompt_n": timings["prompt_n"],
        "predicted_n": timings["predicted_n"],
        "prompt_ms": timings["prompt_ms"],
        "predicted_ms": timings["predicted_ms"],
        "pp_s": timings["prompt_per_second"],
        "tg_s": timings["predicted_per_second"],
        "cache_n": timings.get("cache_n", 0),
        "wall_ms": wall_ms,
        "output_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "output": text,
    }


def run_config(args: argparse.Namespace, config: str, port: int) -> dict:
    base = f"http://127.0.0.1:{port}"
    env = os.environ.copy()
    env["INK2_ORACLE"] = "1" if config == "oracle-on" else "0"
    if config == "oracle-on":
        env["INK2_ORACLE_CODA"] = str(args.oracle_dir / "best_coda_tap01_i8.bin")
        env["INK2_ORACLE_PRE"] = str(args.oracle_dir / "best_pre_tap6_i8.bin")
    else:
        env.pop("INK2_ORACLE_CODA", None)
        env.pop("INK2_ORACLE_PRE", None)
    cmd = [
        str(args.server), "-m", str(args.model), "-c", "16896", "-t", "5",
        "--host", "127.0.0.1", "--port", str(port), "--no-webui",
        "--cache-type-k", "q8_0", "--cache-type-v", "q4_0", "-fa", "on",
    ]
    log_path = args.out / f"{config}-server.log"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, env=env, stdout=log, stderr=subprocess.STDOUT)
        sampler = MemorySampler(proc.pid)
        sampler.start()
        try:
            startup_s = wait_health(base, proc)
            long_prompt = (PROMPTS / "source-review-prompt.txt").read_text()
            result = {
                "config": config,
                "port": port,
                "server_command": cmd,
                "oracle_env": {key: env.get(key) for key in ("INK2_ORACLE", "INK2_ORACLE_CODA", "INK2_ORACLE_PRE")},
                "startup_to_health_s": startup_s,
                "cold_16k": request(base, long_prompt, 128),
                "warm_16k": request(base, long_prompt, 128),
                "short": {},
            }
            for name in SHORT:
                result["short"][name] = request(base, (PROMPTS / f"task-{name}.txt").read_text(), 512)
                print(f"{config} {name}: {result['short'][name]['tg_s']:.2f} tok/s", flush=True)
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
            sampler.finish()
        result["memory"] = {
            "peak_rss_mib": round(sampler.peak_rss_kib / 1024, 1),
            "peak_hwm_mib": round(sampler.peak_hwm_kib / 1024, 1),
            "peak_vram_mib": sampler.peak_vram_mib,
        }
        return result


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--server", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--oracle-dir", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)

    results = [run_config(args, "oracle-on", 18082), run_config(args, "oracle-off", 18083)]

    def strip_output(value: dict) -> dict:
        return {key: (val if key != "output" else "<omitted>") for key, val in value.items()}

    saved = []
    for result in results:
        copy = dict(result)
        copy["cold_16k"] = strip_output(copy["cold_16k"])
        copy["warm_16k"] = strip_output(copy["warm_16k"])
        copy["short"] = {name: strip_output(row) for name, row in copy["short"].items()}
        saved.append(copy)
    (args.out / "results.json").write_text(json.dumps(saved, indent=2))

    for result in results:
        short = result["short"]
        rates = [short[name]["tg_s"] for name in SHORT]
        cold = result["cold_16k"]
        warm = result["warm_16k"]
        print(
            f"{result['config']}: startup={result['startup_to_health_s']:.1f}s "
            f"cold_16k={cold['pp_s']:.1f} pp/s / {cold['tg_s']:.2f} tok/s "
            f"({cold['wall_ms']/1000:.1f}s first request) "
            f"warm_16k={warm['pp_s']:.1f} pp/s / {warm['tg_s']:.2f} tok/s "
            f"short_median={statistics.median(rates):.2f} tok/s peak={max(rates):.2f} tok/s "
            f"memory={result['memory']}"
        )
    for name in ["source_review"] + SHORT:
        if name == "source_review":
            a = results[0]["cold_16k"]["output_sha256"]
            b = results[1]["cold_16k"]["output_sha256"]
        else:
            a = results[0]["short"][name]["output_sha256"]
            b = results[1]["short"][name]["output_sha256"]
        print(f"parity {name}: {'MATCH' if a == b else 'MISMATCH'} {a} / {b}")


if __name__ == "__main__":
    main()
