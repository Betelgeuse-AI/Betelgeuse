#!/usr/bin/env python3
"""Focused tests for the Betelgeuse user CLI."""

from __future__ import annotations

import hashlib
import importlib.util
import os
import subprocess
import sys
import tempfile
import threading
import unittest
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

CLI = Path(__file__).resolve().parents[1] / "betelgeuse.py"
spec = importlib.util.spec_from_file_location("betelgeuse_cli", CLI)
module = importlib.util.module_from_spec(spec)
assert spec.loader is not None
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


class ConfigTest(unittest.TestCase):
    def test_context_and_threads(self):
        hw = {"gpu": {"vram_mib": 12288}, "ram_gib": 15.4, "cpu": {"physical": 6}}
        self.assertEqual(module.choose_context(hw, 0), 16896)
        self.assertEqual(module.choose_threads(hw, 0), 5)
        self.assertEqual(module.choose_context({**hw, "gpu": {"vram_mib": 24576}}, 0), 65536)
        self.assertEqual(module.choose_context({**hw, "ram_gib": 8}, 0), 8192)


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
