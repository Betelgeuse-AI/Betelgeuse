#!/usr/bin/env python3
"""Focused tests for the Betelgeuse user CLI."""

from __future__ import annotations

import argparse
import hashlib
import importlib.util
import io
import json
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from contextlib import redirect_stdout
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from unittest.mock import patch
from urllib.parse import urlsplit

CLI = Path(__file__).resolve().parents[1] / "betelgeuse.py"
spec = importlib.util.spec_from_file_location("betelgeuse_cli", CLI)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
sys.modules[spec.name] = module
spec.loader.exec_module(module)


class RangeHandler(BaseHTTPRequestHandler):
    payload = b""

    def do_GET(self):  # noqa: N802
        data = self.payload
        header = self.headers.get("Range", "")
        if header.startswith("bytes="):
            start = int(header.split("=", 1)[1].rstrip("-"))
            data = data[start:]
            self.send_response(206)
            self.send_header("Content-Range", f"bytes {start}-{len(self.payload)-1}/{len(self.payload)}")
        else:
            self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class DownloadResumeTest(unittest.TestCase):
    def test_resume_and_verify(self):
        payload = bytes(range(256)) * 4096
        digest = hashlib.sha256(payload).hexdigest()
        RangeHandler.payload = payload
        server = ThreadingHTTPServer(("127.0.0.1", 0), RangeHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        try:
            with tempfile.TemporaryDirectory() as folder:
                dest = Path(folder) / "file.bin"
                part = dest.with_name(dest.name + ".part")
                part.write_bytes(payload[: len(payload) // 2])
                url = f"http://127.0.0.1:{server.server_port}/file.bin"
                module.download(url, dest, len(payload), digest, "file.bin")
                self.assertEqual(dest.read_bytes(), payload)
                self.assertFalse(part.exists())
        finally:
            server.shutdown()
            server.server_close()


class HubHandler(BaseHTTPRequestHandler):
    payloads = {}
    requests = []
    commit = "0123456789abcdef0123456789abcdef01234567"

    def do_GET(self):  # noqa: N802
        HubHandler.requests.append((self.path, self.headers.get("Authorization")))
        parsed = urlsplit(self.path)
        if parsed.path.startswith("/api/models/"):
            siblings = []
            for name, payload in HubHandler.payloads.items():
                siblings.append({
                    "rfilename": name,
                    "size": len(payload),
                    "lfs": {"sha256": hashlib.sha256(payload).hexdigest()},
                })
            data = json.dumps({"sha": HubHandler.commit, "siblings": siblings}).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(data)))
            self.end_headers()
            self.wfile.write(data)
            return
        prefix = f"/org/repo/resolve/{HubHandler.commit}/"
        if not parsed.path.startswith(prefix):
            self.send_error(404)
            return
        name = parsed.path[len(prefix):]
        data = HubHandler.payloads.get(name)
        if data is None:
            self.send_error(404)
            return
        self.send_response(200)
        self.send_header("Content-Length", str(len(data)))
        self.end_headers()
        self.wfile.write(data)

    def log_message(self, *args):
        pass


class HubPullTest(unittest.TestCase):
    def test_nested_file_auth_revision_and_download(self):
        payloads = {
            "config.json": b'{"model_type":"inkling2"}',
            "tiktoken/tokenizer.model": b"small tokenizer fixture",
        }
        HubHandler.payloads = payloads
        HubHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        saved = {
            "HF": module.HF,
            "MODEL_REPO": module.MODEL_REPO,
            "MODEL_FILES": module.MODEL_FILES,
        }
        old_token = os.environ.get("HF_TOKEN")
        try:
            module.HF = f"http://127.0.0.1:{server.server_port}"
            module.MODEL_REPO = "org/repo"
            module.MODEL_FILES = [
                (name, hashlib.sha256(data).hexdigest()) for name, data in payloads.items()
            ]
            os.environ["HF_TOKEN"] = "test-token"
            with tempfile.TemporaryDirectory() as folder:
                module.cmd_pull(type("Args", (), {
                    "what": "inkling-2-mini",
                    "dir": folder,
                    "revision": "refs/pr/3",
                    "no_oracle": True,
                    "no_latent": True,
                    "no_dspark": True,
                })())
                self.assertEqual((Path(folder) / "config.json").read_bytes(), payloads["config.json"])
                self.assertEqual(
                    (Path(folder) / "tiktoken" / "tokenizer.model").read_bytes(),
                    payloads["tiktoken/tokenizer.model"],
                )
            self.assertTrue(any("revision/refs%2Fpr%2F3" in path for path, _ in HubHandler.requests))
            self.assertTrue(any("/resolve/" + HubHandler.commit + "/tiktoken/tokenizer.model" in path
                                for path, _ in HubHandler.requests))
            self.assertTrue(all(token == "Bearer test-token" for _, token in HubHandler.requests))
        finally:
            if old_token is None:
                os.environ.pop("HF_TOKEN", None)
            else:
                os.environ["HF_TOKEN"] = old_token
            module.HF = saved["HF"]
            module.MODEL_REPO = saved["MODEL_REPO"]
            module.MODEL_FILES = saved["MODEL_FILES"]
            server.shutdown()
            server.server_close()

    def test_checkpoint_discovery_uses_shard_index(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            (root / "config.json").write_text("{}")
            (root / "model.safetensors.index.json").write_text(
                json.dumps({"weight_map": {"a": "model-00001-of-00002.safetensors", "b": "model-00002-of-00002.safetensors"}})
            )
            self.assertFalse(module.has_checkpoint(root))
            (root / "model-00001-of-00002.safetensors").write_bytes(b"a")
            (root / "model-00002-of-00002.safetensors").write_bytes(b"b")
            self.assertTrue(module.has_checkpoint(root))

    def test_public_repository_needs_no_token(self):
        payload = b"public fixture"
        HubHandler.payloads = {"config.json": payload}
        HubHandler.requests = []
        server = ThreadingHTTPServer(("127.0.0.1", 0), HubHandler)
        thread = threading.Thread(target=server.serve_forever, daemon=True)
        thread.start()
        old_hf = module.HF
        old_tokens = {name: os.environ.pop(name, None) for name in ("HF_TOKEN", "HUGGING_FACE_HUB_TOKEN")}
        try:
            module.HF = f"http://127.0.0.1:{server.server_port}"
            resources = module.resolve_hf_snapshot(
                "org/repo", "main", [("config.json", hashlib.sha256(payload).hexdigest())]
            )
            self.assertEqual(resources["config.json"].size, len(payload))
            self.assertTrue(HubHandler.requests)
            self.assertTrue(all(token is None for _, token in HubHandler.requests))
        finally:
            module.HF = old_hf
            for name, value in old_tokens.items():
                if value is not None:
                    os.environ[name] = value
            server.shutdown()
            server.server_close()


class ConfigTest(unittest.TestCase):
    def test_context_and_threads(self):
        hw = {"gpu": {"vram_mib": 12288}, "ram_gib": 15.4, "cpu": {"physical": 6}}
        self.assertEqual(module.choose_context(hw, 0), 16896)
        self.assertEqual(module.choose_threads(hw, 0), 5)
        self.assertEqual(module.choose_context({**hw, "gpu": {"vram_mib": 24576}}, 0), 65536)
        self.assertEqual(module.choose_context({**hw, "ram_gib": 8}, 0), 8192)


class HardwareProbeTest(unittest.TestCase):
    def test_nvidia_smi_is_optional(self):
        with patch.object(module.subprocess, "run", side_effect=FileNotFoundError):
            self.assertEqual(module.nvidia_info(), {})


class Avx2GuardTest(unittest.TestCase):
    @staticmethod
    def hardware(avx2: bool) -> dict:
        return {
            "os": "Linux",
            "arch": "x86_64",
            "gpu": {"name": "NVIDIA GeForce RTX 3060", "compute_cap": "8.6", "driver": "580.65", "vram_mib": 12288},
            "ram_gib": 15.4,
            "cpu": {"avx2": avx2, "vnni": False, "physical": 6},
            "python": "3.12",
        }

    @staticmethod
    def config() -> dict:
        return {
            "context": 0,
            "threads": 0,
            "host": "127.0.0.1",
            "port": 8080,
            "oracle": True,
            "verbose": False,
            "model_dir": "",
            "overrides": {},
        }

    def test_run_refuses_without_avx2_on_prebuilt(self):
        with patch.object(module, "hardware", return_value=self.hardware(False)), \
                patch.object(module, "prebuilt_binaries", return_value=True), \
                patch.object(module, "load_config", return_value=self.config()), \
                patch.object(module, "resolve_target") as resolve, \
                patch.object(sys, "argv", ["betelgeuse", "run", "qwen4-35b-a3b"]), \
                patch.object(sys, "stderr", new_callable=io.StringIO) as stderr:
            with self.assertRaises(SystemExit) as raised:
                module.main()
        self.assertEqual(raised.exception.code, 4)
        resolve.assert_not_called()
        self.assertIn("AVX2", stderr.getvalue())

    def test_source_build_is_not_blocked(self):
        with patch.object(module, "prebuilt_binaries", return_value=False):
            module.require_avx2(self.hardware(False))

    def test_doctor_counts_missing_avx2_as_blocking(self):
        with patch.object(module, "hardware", return_value=self.hardware(False)), \
                patch.object(module, "prebuilt_binaries", return_value=True), \
                patch.object(module, "load_config", return_value=self.config()), \
                patch.object(module, "find_binary", return_value=Path("/bin/true")), \
                patch.object(module, "find_model", return_value=Path("/models/qwen4")), \
                patch.object(module, "oracle_state", return_value=(False, "test")), \
                redirect_stdout(io.StringIO()) as stdout:
            with self.assertRaises(SystemExit) as raised:
                module.cmd_doctor(argparse.Namespace(path=None))
        self.assertEqual(raised.exception.code, 1)
        self.assertIn("CPU AVX2: False", stdout.getvalue())
        self.assertIn("1 blocking issue", stdout.getvalue())


class CommandMappingTest(unittest.TestCase):
    def test_run_maps_to_bel_cli(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            bin_dir = root / "bin"
            bin_dir.mkdir()
            model = root / "model"
            model.mkdir()
            (model / "config.json").write_text("{}")
            (model / "model-00001-of-00001.safetensors").write_bytes(b"")
            capture = root / "args.txt"
            capture_env = root / "env.txt"
            script = bin_dir / "bel-cli"
            script.write_text(
                "#!/bin/sh\n"
                f"printf '%s\\n' \"$@\" > '{capture}'\n"
                f"env | grep '^INK2_ORACLE' > '{capture_env}'\n"
            )
            script.chmod(0o755)
            env = dict(os.environ)
            env.update({
                "BETELGEUSE_BIN": str(bin_dir),
                "XDG_DATA_HOME": str(root / "data"),
                "CAPTURE": str(capture),
            })
            result = subprocess.run(
                [sys.executable, str(CLI), "run", "inkling-2-mini", "--path", str(model),
                 "--prompt", "hello", "--one-shot", "--max-tokens", "8",
                 "--context", "1024", "--threads", "2", "--no-oracle"],
                text=True, capture_output=True, env=env,
            )
            self.assertEqual(result.returncode, 0, result.stderr + result.stdout)
            args = capture.read_text().splitlines()
            for expected in ("-m", str(model), "-c", "1024", "-t", "2", "-fa", "on",
                             "-ctk", "q8_0", "-ctv", "q4_0", "-p", "hello", "-st", "-n", "8"):
                self.assertIn(expected, args)
            self.assertIn("INK2_ORACLE=0", capture_env.read_text())


if __name__ == "__main__":
    unittest.main()
