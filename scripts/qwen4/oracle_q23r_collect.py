#!/usr/bin/env python3
"""Prompt-split Q4T1 + MCT1 + ADROUND collector for Qwen4-35B-A3B adaptive speculation."""
from __future__ import annotations

import argparse
import collections
import hashlib
import json
import os
import socket
import struct
import subprocess
import sys
import time
from pathlib import Path
from urllib.request import Request, urlopen

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2]))
from scripts.qwen4.oracle_v1 import trace_format as tf

N_CLASS = 8
HALF_LIFE = 128.0


class ClassLRUSim:
    """Bit-accurate mirror of Q2.3N moe_cache_lru in src/llama-moe-cache.cpp."""
    def __init__(self, n_layer: int, n_expert: int, n_slots: int):
        import math
        self._math = math
        self.n_layer = n_layer
        self.n_expert = n_expert
        self.n_slots = n_slots
        self.empty = n_slots
        self.slot_map = [[n_slots] * n_expert for _ in range(n_layer)]
        self.key_of = [-1] * n_slots
        self.prev = [s - 1 for s in range(n_slots)]
        self.next = [s + 1 if s + 1 < n_slots else -1 for s in range(n_slots)]
        self.head = [-1] * N_CLASS
        self.tail = [-1] * N_CLASS
        self.head[0] = 0
        self.tail[0] = n_slots - 1
        self.list_of = [0] * n_slots
        self.crf = [0.0] * (n_layer * n_expert)
        self.last_use = [-1] * (n_layer * n_expert)
        self.clock = [0] * n_layer
        self.seen = [0] * n_expert
        self.seen_gen = 0

    def move(self, s: int, c: int) -> None:
        frm = self.list_of[s]
        if frm == c and s == self.tail[frm]:
            return
        p, n = self.prev[s], self.next[s]
        if p >= 0:
            self.next[p] = n
        else:
            self.head[frm] = n
        if n >= 0:
            self.prev[n] = p
        else:
            self.tail[frm] = p
        self.prev[s] = self.tail[c]
        self.next[s] = -1
        if self.tail[c] >= 0:
            self.next[self.tail[c]] = s
        else:
            self.head[c] = s
        self.tail[c] = s
        self.list_of[s] = c

    def candidate(self, c: int, il: int) -> int:
        s = self.head[c]
        ne = self.n_expert
        while s >= 0:
            k = self.key_of[s]
            if k < 0 or (k // ne != il) or self.seen[k % ne] != self.seen_gen:
                return s
            s = self.next[s]
        return -1

    def victim(self, il: int) -> int:
        res = -1
        res_score = -1.0
        ne = self.n_expert
        for c in range(N_CLASS):
            s = self.candidate(c, il)
            if s < 0:
                continue
            k = self.key_of[s]
            if k < 0:
                return s
            age = self.clock[k // ne] - self.last_use[k]
            score = self._math.ldexp(float(age), -c)
            if score > res_score:
                res = s
                res_score = score
        assert res >= 0
        return res

    def plan(self, il: int, ids: tuple[int, ...] | list[int], n_tokens: int) -> tuple[int, int, list[int]]:
        self.seen_gen += 1
        gen = self.seen_gen
        sm = self.slot_map[il]
        ne = self.n_expert
        uniq = []
        misses = []
        self.clock[il] += n_tokens
        for e in ids:
            if self.seen[e] != gen:
                self.seen[e] = gen
                uniq.append(e)
                if sm[e] == self.empty:
                    misses.append(e)
        misses.sort()
        for e in uniq:
            k = il * ne + e
            age = self.clock[il] - self.last_use[k]
            self.crf[k] = self.crf[k] * self._math.exp2(-age / HALF_LIFE) + 1.0
            self.last_use[k] = self.clock[il]
            c = min(N_CLASS - 1, int(self._math.log2(self.crf[k])))
            if sm[e] < self.n_slots:
                self.move(sm[e], c)
        for e in misses:
            s = self.victim(il)
            old_k = self.key_of[s]
            if old_k >= 0:
                self.slot_map[old_k // ne][old_k % ne] = self.empty
            k = il * ne + e
            self.key_of[s] = k
            sm[e] = s
            c = min(N_CLASS - 1, int(self._math.log2(self.crf[k])))
            self.move(s, c)
        return len(uniq), len(misses), misses


def _req(port: int, path: str, payload=None, timeout: int = 900):
    data = None if payload is None else json.dumps(payload).encode()
    return urlopen(Request(f"http://127.0.0.1:{port}/{path}", data, {"Content-Type": "application/json"}), timeout=timeout)


def build_split_arrays(sdir: Path, moe_cache_mib: int, keep_raw: bool = False, cached_taps_only: bool = False) -> None:
    q4t_path = sdir / "trace.q4t1"
    mct_path = sdir / "trace.mct1"
    log_path = sdir / "server.log"

    info = tf.inspect_q4t1(q4t_path)
    assert info.valid, f"Invalid Q4T1 in {sdir}: {info.error}"
    dt = tf.make_q4t1_dtype(info.n_taps, info.d_model)
    q = np.memmap(q4t_path, dtype=dt, mode="r", offset=tf.Q4T1_HDR_SIZE, shape=(info.n_records,))

    q_steps = []
    cur_seq = -1
    for i in range(info.n_records):
        ss = int(q["step_seq"][i])
        if ss != cur_seq:
            q_steps.append([ss, int(q["step_kind"][i]), int(q["batch_n"][i]), i, 1])
            cur_seq = ss
        else:
            q_steps[-1][4] += 1

    with mct_path.open("rb") as f:
        assert f.read(4) == b"MCT1"
        n_layer, topk, n_group = struct.unpack("<3I", f.read(12))
        dev, ne, nl = struct.unpack("<3I", f.read(12))
        struct.unpack(f"<{nl}I", f.read(4 * nl))
        split, split_sum, g_hb, d_hb, align, nt = struct.unpack("<2d3QI", f.read(44))
        tbytes = struct.unpack(f"<{nt}Q", f.read(8 * nt))
        budget = int(moe_cache_mib * 1024 * 1024 * split / split_sum * g_hb / d_hb)
        n_slots = 0
        while n_slots < nl * ne:
            sz = sum(((tb * (n_slots + 2) + align - 1) // align) * align for tb in tbytes)
            if sz <= budget:
                n_slots += 1
            else:
                break
        m_recs = []
        while True:
            hdr = f.read(12)
            if not hdr:
                break
            il, n_used, n_ids = struct.unpack("<3i", hdr)
            ids = struct.unpack(f"<{n_ids}i", f.read(4 * n_ids))
            m_recs.append((il, n_used, ids))

    sim = ClassLRUSim(n_layer, ne, n_slots)
    m_small = []
    for i in range(0, len(m_recs), nl):
        step = m_recs[i:i + nl]
        ntok = len(step[0][2]) // step[0][1]
        res_before = np.zeros((nl, ne), dtype=np.bool_)
        miss_union = np.zeros((nl, ne), dtype=np.bool_)
        miss_cnt = np.zeros((nl,), dtype=np.int16)
        for li, (il, _, ids) in enumerate(step):
            sm = sim.slot_map[il]
            for e in range(ne):
                if sm[e] < n_slots:
                    res_before[li, e] = True
            _, _, misses = sim.plan(il, ids, ntok)
            for e in misses:
                miss_union[li, e] = True
            miss_cnt[li] = len(misses)
        if ntok <= 8:
            m_small.append((ntok, res_before, miss_union, miss_cnt))

    assert len(m_small) == len(q_steps), f"Step mismatch: m_small={len(m_small)} q={len(q_steps)}"
    n_steps = len(q_steps)
    step_row_start = np.array([qs[3] for qs in q_steps], dtype=np.int32)
    step_row_cnt = np.array([qs[2] for qs in q_steps], dtype=np.uint8)

    ad_by_task = collections.OrderedDict()
    for line in log_path.open():
        if line.startswith("ADROUND "):
            p = list(map(int, line.split()[1:]))
            ad_by_task.setdefault(p[0], []).append(p)
    flat_ads = [a for ads in ad_by_task.values() for a in ads]

    ad_w = np.full(n_steps, -1, dtype=np.int8)
    ad_acc = np.full(n_steps, -1, dtype=np.int8)
    ai = 0
    for si in range(n_steps):
        if ai < len(flat_ads) and step_row_cnt[si] == flat_ads[ai][3] + 1:
            ad_w[si] = flat_ads[ai][3]
            ad_acc[si] = flat_ads[ai][4]
            ai += 1

    row_step_id = np.empty(info.n_records, dtype=np.int32)
    row_committed = np.ones(info.n_records, dtype=np.bool_)
    for si, (start, cnt) in enumerate(zip(step_row_start, step_row_cnt)):
        row_step_id[start:start + cnt] = si
        if ad_acc[si] >= 0:
            for bi in range(cnt):
                row_committed[start + bi] = (bi <= ad_acc[si])

    taps = np.array(q["taps_q8"][:, :25] if cached_taps_only else q["taps_q8"], dtype=np.int8)
    tsc  = np.array(q["tap_scale"][:, :25] if cached_taps_only else q["tap_scale"], dtype=np.float32)
    np.save(sdir / "taps_q8.npy", taps)
    np.save(sdir / "tap_scale.npy", tsc)
    np.save(sdir / "topk_ids.npy", np.array(q["topk_ids"], dtype=np.uint8))
    np.save(sdir / "topk_wts_f16.npy", np.array(q["topk_wts_f16"], dtype=np.uint16))
    np.save(sdir / "batch_idx.npy", np.array(q["batch_idx"], dtype=np.uint8))
    np.save(sdir / "batch_n.npy", np.array(q["batch_n"], dtype=np.uint8))
    np.save(sdir / "step_kind.npy", np.array(q["step_kind"], dtype=np.uint8))
    np.save(sdir / "pos.npy", np.array(q["pos"], dtype=np.int32))
    np.save(sdir / "res_before.npy", np.stack([ms[1] for ms in m_small], axis=0))
    np.save(sdir / "miss_union.npy", np.stack([ms[2] for ms in m_small], axis=0))
    np.save(sdir / "miss_cnt.npy", np.stack([ms[3] for ms in m_small], axis=0))
    np.save(sdir / "step_row_start.npy", step_row_start)
    np.save(sdir / "step_row_cnt.npy", step_row_cnt)
    np.save(sdir / "ad_w.npy", ad_w)
    np.save(sdir / "ad_acc.npy", ad_acc)
    np.save(sdir / "row_step_id.npy", row_step_id)
    np.save(sdir / "row_committed.npy", row_committed)
    meta = {
        "rows": int(info.n_records),
        "committed": int(row_committed.sum()),
        "rejected": int(info.n_records - row_committed.sum()),
        "steps": int(n_steps),
        "adround_matched": int(ai),
        "cached_layer_records": int(n_steps * nl),
        "all_layer_records": int(info.n_records * 40),
        "n_taps": int(taps.shape[1]),
    }
    (sdir / "split_meta.json").write_text(json.dumps(meta, indent=2))
    print(f"[{sdir.name}] saved {info.n_records} rows ({meta['committed']} comm, {meta['rejected']} rej), {n_steps} steps, ADROUND {ai}/{len(flat_ads)}")
    if not keep_raw:
        q4t_path.unlink(missing_ok=True)
        mct_path.unlink(missing_ok=True)


def merge_chunks(sdir: Path, chunk_dirs: list[Path]) -> None:
    if len(chunk_dirs) == 1:
        for f in chunk_dirs[0].glob("*.npy"):
            f.replace(sdir / f.name)
        (chunk_dirs[0] / "split_meta.json").replace(sdir / "split_meta.json")
        return
    names = [f.name for f in sorted(chunk_dirs[0].glob("*.npy"))]
    row_off = 0
    step_off = 0
    step_starts = []
    row_sids = []
    for cd in chunk_dirs:
        ss = np.load(cd / "step_row_start.npy")
        rs = np.load(cd / "row_step_id.npy")
        step_starts.append(ss + row_off)
        row_sids.append(rs + step_off)
        row_off += len(rs)
        step_off += len(ss)
    for nm in names:
        if nm == "step_row_start.npy":
            np.save(sdir / nm, np.concatenate(step_starts, axis=0))
        elif nm == "row_step_id.npy":
            np.save(sdir / nm, np.concatenate(row_sids, axis=0))
        else:
            np.save(sdir / nm, np.concatenate([np.load(cd / nm) for cd in chunk_dirs], axis=0))
    metas = [json.loads((cd / "split_meta.json").read_text()) for cd in chunk_dirs]
    merged = {k: sum(m[k] for m in metas) for k in ("rows", "committed", "rejected", "steps", "adround_matched", "cached_layer_records", "all_layer_records")}
    merged["n_taps"] = metas[0]["n_taps"]
    (sdir / "split_meta.json").write_text(json.dumps(merged, indent=2))


def main():
    home = Path.home()
    ap = argparse.ArgumentParser()
    ap.add_argument("--prompts-json", type=Path, required=True, help="JSON mapping train/val/test to list of prompt strings or {id,text}")
    ap.add_argument("--out-dir", type=Path, required=True)
    ap.add_argument("--n-predict", type=int, default=768)
    ap.add_argument("--moe-cache-mib", type=int, default=2800)
    ap.add_argument("--chunk-prompts", type=int, default=25, help="Prompts per bel-server session for crash-safe chunk resume")
    ap.add_argument("--resume", action="store_true", help="Skip completed chunks/splits and resume remaining work")
    ap.add_argument("--cached-taps-only", action="store_true", help="Store only taps 0..24 instead of 0..40 to save ~39%% disk space")
    ap.add_argument("--keep-raw", action="store_true")
    ap.add_argument("--server", type=Path, default=home / "Betelgeuse/build/bin/bel-server")
    ap.add_argument("--model", type=Path, default=home / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf")
    ap.add_argument("--ple", type=Path, default=home / "Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf")
    ap.add_argument("--draft", type=Path, default=home / "Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/Qwen4-35B-A3B-DFlash2-MXFP4.gguf")
    args = ap.parse_args()

    spec = json.loads(args.prompts_json.read_text())
    seen = set()
    for sp, items in spec.items():
        for it in items:
            txt = it["text"] if isinstance(it, dict) else str(it)
            h = hashlib.sha256(txt.encode()).hexdigest()
            assert h not in seen, f"Duplicate prompt across splits: {h}"
            seen.add(h)

    for sp in ("train", "val", "test"):
        if sp not in spec or not spec[sp]:
            continue
        sdir = args.out_dir / sp
        sdir.mkdir(parents=True, exist_ok=True)
        if args.resume and (sdir / "split_meta.json").exists() and (sdir / "taps_q8.npy").exists():
            print(f"[{sp}] already complete, skipping (--resume)")
            continue
        items = spec[sp]
        csize = max(1, args.chunk_prompts)
        chunk_dirs = []
        for ci, off in enumerate(range(0, len(items), csize)):
            cdir = sdir / f"chunk_{ci:04d}"
            cdir.mkdir(parents=True, exist_ok=True)
            chunk_dirs.append(cdir)
            if args.resume and (cdir / "done.ok").exists() and (cdir / "split_meta.json").exists():
                print(f"[{sp}] chunk {ci} already complete, skipping")
                continue
            chunk = items[off:off + csize]
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                port = sock.getsockname()[1]
            cmd = [str(args.server), "-m", str(args.model), "--ple", str(args.ple),
                   "--host", "127.0.0.1", "--port", str(port), "-ngl", "99",
                   "-c", "4096", "-b", "512", "-ub", "512", "-np", "1",
                   "-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0", "-t", "6",
                   "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0",
                   "--no-warmup", "--n-cpu-moe", "25",
                   "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
                   "--moe-cache-mib", str(args.moe_cache_mib), "--moe-cache-cpu-share", "0",
                   "--spec-type", "draft-dflash2", "-md", str(args.draft), "-ngld", "99",
                   "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                   "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0"]
            env = os.environ.copy()
            env["BEL_EXPERIMENTAL_DFLASH2_BATCH"] = "1"
            env["BEL_CANONICAL_ARITHMETIC"] = "0"
            env["BEL_ADAPTIVE_TRACE"] = "2"
            env["LLAMA_MOE_CACHE_TRACE"] = str(cdir / "trace.mct1")
            env["BEL_QWEN4_TRACE"] = str(cdir / "trace.q4t1")
            with (cdir / "server.log").open("w") as log:
                srv = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT, env=env)
                try:
                    deadline = time.monotonic() + 300
                    while time.monotonic() < deadline and srv.poll() is None:
                        try:
                            with _req(port, "health", None, 5) as h:
                                if json.load(h)["status"] == "ok":
                                    break
                        except OSError:
                            time.sleep(0.25)
                    for idx, it in enumerate(chunk):
                        txt = it["text"] if isinstance(it, dict) else str(it)
                        with _req(port, "apply-template", {"messages": [{"role": "user", "content": txt}], "chat_template_kwargs": {"enable_thinking": True}}) as r:
                            prompt = json.load(r)["prompt"]
                        with _req(port, "tokenize", {"content": prompt}) as r:
                            pids = json.load(r)["tokens"]
                        with _req(port, "completion", {"prompt": pids, "n_predict": args.n_predict, "temperature": 0, "top_k": 1, "seed": 42, "stream": False, "cache_prompt": False}) as r:
                            res = json.load(r)
                        t = res.get("timings", {})
                        print(f"[{sp} c{ci}] {idx+1}/{len(chunk)} gen={t.get('predicted_n',0)} tps={t.get('predicted_per_second',0):.2f}", flush=True)
                finally:
                    srv.terminate()
                    srv.wait(timeout=30)
            build_split_arrays(cdir, args.moe_cache_mib, keep_raw=args.keep_raw, cached_taps_only=args.cached_taps_only)
            (cdir / "done.ok").write_text("ok\n")
        merge_chunks(sdir, chunk_dirs)


if __name__ == "__main__":
    main()
