#!/usr/bin/env python3
"""Betelgeuse user CLI. Standard library only."""

from __future__ import annotations

import argparse
from dataclasses import dataclass
import hashlib
import json
import os
import platform
import re
import shutil
import subprocess
import sys
import threading
import time
import urllib.error
import urllib.parse
import urllib.request
from pathlib import Path

VERSION = "0.10.2"
TAG = "v0.10.2"
REPO = "Betelgeuse-AI/Betelgeuse"
MODEL_REPO = "thinkingmachines/Inkling-2-Mini"
ORACLE_REPO = "Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle"
MLA_REPO = "Betelgeuse-AI/Inkling-2-Mini-MLA"
DSPARK_REPO = "Betelgeuse-AI/Inkling-2-Mini-DSpark"
HF = "https://huggingface.co"
GH = "https://github.com"

MODEL_FILES = [
    ("config.json", "a7a349601f0984c4abf999c480ef775d8567d21f5f84b4e8a3e035b44f288dc2"),
    ("generation_config.json", "a08737c07a65a8fdf69f7cf086576210e5aad4b241437090b26d7b0c4f7905f7"),
    ("hf_quant_config.json", "7c656207d3ce37879c7be209a036b0dde43bf01f78159bff06880b868ed57143"),
    ("chat_template.jinja", "53a9035f3255945704b5857657cfb00c1165090c0641c4f782a0cbf268cc16dc"),
    ("processor_config.json", "d7350adce18c8be4b607f261c8f0f7eabbf720bb7aaf648a43d4f8372bbacc2d"),
    ("special_tokens_map.json", "c16f44b3594563d82743ddb0417a2be1bfe3e2000dfad2da4b8f32554593e1a0"),
    ("tokenizer_config.json", "bf09342d285139fd37ce10c70878af1d52cb390e9901e10248654293a80ee636"),
    ("tokenizer.json", "7f332727f9a3f093dd452a39cc978e6757627e5dad1b0673aa4e75174f236dd6"),
    ("tiktoken/tokenizer.model", "f170372dd655728909228220d77cf6b8104a59f38a91262a7d2c4027906ec0d8"),
    ("model.safetensors.index.json", "c1631065b7b00787993522dddc66a68b3abee869192977fb3dcb796e63bc5838"),
    ("model-00001-of-00001.safetensors", "65e60f51aa1284d4fb022584908c315270334d991828bb774af60584523539d1"),
    ("mtp.safetensors", "7c3b651317f01f73bcf4e1dceba66ef8b7e1a1eac6bc171e882e690a4b10a1d2"),
]
ORACLE_FILES = [
    ("best_coda_tap01_i8.bin", "6216a46913f684fbeafe39eb8571753e624a9031915c13207c102b0010ae58c7"),
    ("best_pre_tap6_i8.bin", "14852cc61cb3aa434635415278f75337c87a143c25a114c15b463bf40349def9"),
]
LATENT_FILES = [
    ("lat2_r512.bin", "f311b97832f26eb11ee90e19fe221bc8b6b6421c73dfe67c19ea8ca99148d609"),
]
DSPARK_FILES = [
    ("mtp.safetensors", "fe7eefe52aff44f17af89ff9fd995f9e3973d997203a465e9b81d9f185618f6f"),
]
SAGITTARIUS_REPO = "Betelgeuse-AI/sagittarius-a"
SAGITTARIUS_FILE = "Qwen4-35B-A3B-DFlash2-MXFP4.gguf"
SAGITTARIUS_SIZE = 221253280
SAGITTARIUS_SHA256 = "98f618f2a6a0483f091bf52c821af20cecca4f6077b85152c9fc5141f96dff68"
QWEN4_SHARD1 = "Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf"
QWEN4_SHARD2 = "Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf"
NEMO_ALIASES = {"nemochonk", "nemochonk-nano-95b-a7b"}
NEMO_FILE = "NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf"
QWEN4_ALIASES = {"qwen4-35b-a3b", "qwen4", "qwen4-35b"}
QWEN4_REPO = "unsloth/Qwen4-35B-A3B-GGUF"
QWEN4_REPO_FILES = [
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf",
    "UD-IQ4_XS/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf",
]
INKLING_ALIASES = {"inkling-2-mini", "inkling2", "inkling-2", "inkling"}

CONFIG_NAME = "config.json"


@dataclass(frozen=True)
class HubResource:
    path: str
    size: int
    digest: str
    revision: str
    url: str


def say(text: str = "") -> None:
    print(text, flush=True)


def warn(text: str) -> None:
    print(f"[!] {text}", file=sys.stderr, flush=True)


def fail(text: str, code: int = 1) -> None:
    print(f"betelgeuse: {text}", file=sys.stderr, flush=True)
    raise SystemExit(code)


def data_home() -> Path:
    return Path(os.environ.get("XDG_DATA_HOME", str(Path.home() / ".local/share"))) / "betelgeuse"


def config_home() -> Path:
    return Path(os.environ.get("XDG_CONFIG_HOME", str(Path.home() / ".config"))) / "betelgeuse"


def model_home() -> Path:
    return data_home() / "models" / "inkling-2-mini"


def oracle_home() -> Path:
    return data_home() / "oracle"


def latent_home() -> Path:
    return data_home() / "latent"


def dspark_home() -> Path:
    return data_home() / "dspark"


def install_root() -> Path:
    env = os.environ.get("BETELGEUSE_HOME")
    if env:
        return Path(env).expanduser().resolve()
    here = Path(__file__).resolve().parent
    for candidate in (here, here.parent, here.parent.parent / "build"):
        if (candidate / "bin" / "bel-server").is_file():
            return candidate
    return here.parent


def find_binary(name: str) -> Path:
    env = os.environ.get("BETELGEUSE_BIN")
    roots = []
    if env:
        roots.append(Path(env))
    roots.append(install_root() / "bin")
    roots += [Path(part) for part in os.environ.get("PATH", "").split(os.pathsep) if part]
    for root in roots:
        candidate = root / name
        if candidate.is_file() and os.access(candidate, os.X_OK):
            return candidate
    fail(f"cannot find {name}; install Betelgeuse or set BETELGEUSE_BIN to the bin directory", 5)


def sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        while True:
            chunk = stream.read(1024 * 1024)
            if not chunk:
                break
            digest.update(chunk)
    return digest.hexdigest()


def verified(path: Path, size: int, digest: str) -> bool:
    return path.is_file() and path.stat().st_size == size and sha256(path) == digest


def hf_token() -> str | None:
    return os.environ.get("HF_TOKEN") or os.environ.get("HUGGING_FACE_HUB_TOKEN")


def hf_headers(token: str | None = None) -> dict[str, str]:
    headers = {"User-Agent": f"betelgeuse/{VERSION}"}
    token = token or hf_token()
    if token:
        headers["Authorization"] = f"Bearer {token}"
    return headers


def _hf_json(url: str, token: str | None = None) -> dict:
    request = urllib.request.Request(url, headers=hf_headers(token))
    with urllib.request.urlopen(request, timeout=30) as response:
        return json.load(response)


def _safe_hf_path(path: str) -> bool:
    return bool(path) and not path.startswith("/") and "\\" not in path and all(
        part not in ("", ".", "..") for part in path.split("/")
    )


def resolve_hf_snapshot(
    repo: str,
    revision: str,
    files: list[tuple[str, str]],
    token: str | None = None,
) -> dict[str, HubResource]:
    """Resolve required files to one immutable Hub commit and its metadata."""
    if not revision.strip():
        raise ValueError("Hugging Face revision cannot be empty")
    if any(not _safe_hf_path(path) for path, _ in files):
        raise ValueError("unsafe Hugging Face file path in required file list")

    encoded_repo = "/".join(urllib.parse.quote(part, safe="") for part in repo.split("/"))
    encoded_revision = urllib.parse.quote(revision, safe="")
    api_url = f"{HF}/api/models/{encoded_repo}/revision/{encoded_revision}?blobs=true"
    snapshot = _hf_json(api_url, token)
    commit = snapshot.get("sha")
    siblings = snapshot.get("siblings")
    if not isinstance(commit, str) or not commit or not isinstance(siblings, list):
        raise ValueError(f"Hugging Face returned an invalid snapshot for {repo}@{revision}")

    by_path = {
        item.get("rfilename"): item
        for item in siblings
        if isinstance(item, dict) and isinstance(item.get("rfilename"), str)
    }
    result = {}
    for path, expected_digest in files:
        item = by_path.get(path)
        if item is None:
            raise ValueError(f"required file {path!r} is missing from {repo}@{revision}")
        try:
            size = int(item["size"])
        except (KeyError, TypeError, ValueError) as exc:
            raise ValueError(f"Hugging Face returned an invalid size for {path!r}") from exc
        if size < 0:
            raise ValueError(f"Hugging Face returned an invalid size for {path!r}")
        lfs = item.get("lfs") or {}
        remote_digest = lfs.get("sha256") if isinstance(lfs, dict) else None
        if remote_digest and remote_digest.lower() != expected_digest.lower():
            raise ValueError(
                f"pinned SHA-256 for {path!r} does not match {repo}@{commit}; "
                "review and update the trusted resource manifest"
            )
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in path.split("/"))
        url = f"{HF}/{encoded_repo}/resolve/{urllib.parse.quote(commit, safe='')}/{encoded_path}?download=true"
        result[path] = HubResource(path, size, expected_digest, commit, url)
    return result


def download(url: str, dest: Path, size: int, digest: str, label: str, headers: dict[str, str] | None = None) -> None:
    dest.parent.mkdir(parents=True, exist_ok=True)
    part = dest.with_name(dest.name + ".part")
    for attempt in range(3):
        start = part.stat().st_size if part.is_file() else 0
        if start > size:
            part.unlink()
            start = 0
        request_headers = hf_headers()
        if headers:
            request_headers.update(headers)
        if start:
            request_headers["Range"] = f"bytes={start}-"
        request = urllib.request.Request(url, headers=request_headers)
        try:
            with urllib.request.urlopen(request, timeout=60) as response:
                if start and response.status != 206:
                    part.unlink()
                    start = 0
                mode = "ab" if start else "wb"
                last = 0.0
                with part.open(mode) as output:
                    while True:
                        chunk = response.read(1024 * 1024)
                        if not chunk:
                            break
                        output.write(chunk)
                        now = time.monotonic()
                        if now - last > 0.2:
                            done = part.stat().st_size
                            pct = 100.0 * done / max(size, 1)
                            print(f"\r  {label}: {pct:5.1f}% ({done // (1024*1024)} / {size // (1024*1024)} MiB)", end="", flush=True)
                            last = now
            print(f"\r  {label}: 100.0% ({size // (1024*1024)} MiB)", flush=True)
            if part.stat().st_size != size or sha256(part) != digest:
                part.unlink()
                raise ValueError("download failed checksum verification")
            os.replace(part, dest)
            return
        except (urllib.error.URLError, TimeoutError, ValueError, OSError) as exc:
            warn(f"download attempt {attempt + 1} failed: {exc}; keeping partial file for resume")
            if attempt == 2:
                fail(f"could not download {label}")
            time.sleep(1)


def run_command(argv: list[str], check: bool = False) -> subprocess.CompletedProcess:
    try:
        return subprocess.run(argv, text=True, capture_output=True, check=check)
    except OSError as exc:
        fail(f"could not run {argv[0]}: {exc}")


def nvidia_info() -> dict:
    try:
        result = subprocess.run([
            "nvidia-smi",
            "--query-gpu=name,compute_cap,memory.total,driver_version",
            "--format=csv,noheader,nounits",
        ], text=True, capture_output=True)
    except OSError:
        return {}
    if result.returncode != 0:
        return {}
    line = result.stdout.splitlines()[0] if result.stdout.strip() else ""
    parts = [item.strip() for item in line.split(",")]
    if len(parts) < 4:
        return {}
    try:
        return {
            "name": parts[0],
            "compute_cap": parts[1],
            "vram_mib": int(float(parts[2])),
            "driver": parts[3],
        }
    except ValueError:
        return {}


def cpu_info() -> dict:
    flags = set()
    physical = set()
    logical = 0
    try:
        text = Path("/proc/cpuinfo").read_text()
        for block in text.split("\n\n"):
            fields = {}
            for line in block.splitlines():
                if ":" in line:
                    key, _, value = line.partition(":")
                    fields[key.strip()] = value.strip()
            if "processor" not in fields:
                continue
            logical += 1
            for flag in fields.get("flags", "").split():
                flags.add(flag)
            key = (fields.get("physical id", "0"), fields.get("core id", str(logical)))
            physical.add(key)
    except OSError:
        logical = os.cpu_count() or 1
        physical = {(str(index), str(index)) for index in range(logical)}
    return {
        "logical": logical or (os.cpu_count() or 1),
        "physical": len(physical) or 1,
        "avx2": "avx2" in flags,
        "vnni": "avx_vnni" in flags or "avxvnni" in flags,
    }


def system_ram_gib() -> float:
    try:
        for line in Path("/proc/meminfo").read_text().splitlines():
            if line.startswith("MemTotal:"):
                return int(line.split()[1]) / 1024 / 1024
    except OSError:
        pass
    if platform.system() == "Darwin":
        result = run_command(["sysctl", "-n", "hw.memsize"])
        if result.returncode == 0 and result.stdout.strip().isdigit():
            return int(result.stdout.strip()) / 1024 ** 3
    return 0.0


def hardware() -> dict:
    return {
        "os": platform.system(),
        "arch": platform.machine(),
        "gpu": nvidia_info(),
        "ram_gib": system_ram_gib(),
        "cpu": cpu_info(),
        "python": platform.python_version(),
    }


def load_config() -> dict:
    config = {
        "context": 0,
        "threads": 0,
        "host": "127.0.0.1",
        "port": 8080,
        "oracle": True,
        "verbose": False,
        "model_dir": "",
        "overrides": {},
    }
    path = config_home() / CONFIG_NAME
    if path.is_file():
        try:
            config.update(json.loads(path.read_text()))
        except (ValueError, OSError):
            warn(f"ignoring unreadable config at {path}")
    return config


def save_config(config: dict) -> None:
    path = config_home() / CONFIG_NAME
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(config, indent=2) + "\n")
    say(f"Saved configuration: {path}")


def has_checkpoint(candidate: Path) -> bool:
    if not (candidate / "config.json").is_file():
        return False
    index_path = candidate / "model.safetensors.index.json"
    if index_path.is_file():
        try:
            index = json.loads(index_path.read_text())
            weight_map = index.get("weight_map", {})
            weight_files = set(weight_map.values())
        except (AttributeError, OSError, ValueError):
            return False
        if not weight_files or any(not isinstance(name, str) or not _safe_hf_path(name) for name in weight_files):
            return False
        root = candidate.resolve()
        for name in weight_files:
            path = (candidate / name).resolve()
            try:
                path.relative_to(root)
            except ValueError:
                return False
            if not path.is_file():
                return False
        return True
    return (
        (candidate / "model.safetensors").is_file()
        or any(candidate.glob("model-*-of-*.safetensors"))
    )


def find_model(explicit: str | None, config: dict) -> Path | None:
    candidates = []
    if explicit:
        candidates.append(Path(explicit).expanduser())
    if config.get("model_dir"):
        candidates.append(Path(config["model_dir"]).expanduser())
    if os.environ.get("BETELGEUSE_MODEL"):
        candidates.append(Path(os.environ["BETELGEUSE_MODEL"]).expanduser())
    candidates += [
        model_home(),
        Path.home() / "Models" / "Inkling-2-Mini",
        Path.cwd() / "inkling-2-mini",
        Path.cwd(),
    ]
    for candidate in candidates:
        if has_checkpoint(candidate):
            return candidate.resolve()
    return None


def choose_context(hw: dict, requested: int) -> int:
    if requested:
        return requested
    vram = hw["gpu"].get("vram_mib", 0)
    ram = hw["ram_gib"]
    if ram and ram < 12:
        warn("system memory is below 12 GiB; using an 8192-token context")
        return 8192
    if vram >= 40000:
        return 131072
    if vram >= 24000:
        return 65536
    if vram >= 16000:
        return 32768
    return 16896


def choose_threads(hw: dict, requested: int) -> int:
    if requested:
        return requested
    physical = hw["cpu"]["physical"]
    return max(1, min(physical - 1, 8)) if physical > 1 else 1


def oracle_state(hw: dict, config: dict) -> tuple[bool, str]:
    if not config.get("oracle", True):
        return False, "disabled in configuration"
    if not hw["cpu"]["vnni"]:
        return False, "CPU lacks AVX-VNNI; using ordinary native decode"
    files = [(oracle_home() / name, digest) for name, digest in ORACLE_FILES]
    if not all(path.is_file() for path, _ in files):
        return False, "oracle files not installed; using ordinary native decode"
    bad = [path.name for path, digest in files if sha256(path) != digest]
    if bad:
        return False, f"oracle checksum mismatch ({', '.join(bad)}); using ordinary native decode"
    return True, "enabled (I2O2 INT8 pair verified)"


def runtime_env(hw: dict, config: dict, use_oracle: bool) -> dict:
    env = os.environ.copy()
    if use_oracle:
        env["INK2_ORACLE"] = "1"
        env["INK2_ORACLE_CODA"] = str(oracle_home() / ORACLE_FILES[0][0])
        env["INK2_ORACLE_PRE"] = str(oracle_home() / ORACLE_FILES[1][0])
    else:
        env["INK2_ORACLE"] = "0"
        env.pop("INK2_ORACLE_CODA", None)
        env.pop("INK2_ORACLE_PRE", None)
    overrides = config.get("overrides") or {}
    latent_path = latent_home() / LATENT_FILES[0][0]
    if latent_path.is_file() and sha256(latent_path) == LATENT_FILES[0][1] and "INK2_KV_LATENT" not in overrides:
        # Validated 262K mixed rank-512 FP8 profile; users no longer locate latent.bin by hand.
        env["INK2_KV_LATENT"] = str(latent_path)
        env.setdefault("INK2_LATENT_FMT", "fp8")
        env.setdefault("INK2_LATENT_DECODE", "tiled")
        env.setdefault("INK2_LATENT_MASK", "3f")
        env.setdefault("INK2_CISA", "4")
        env.setdefault("INK2_CISA_TOPK", "32")
        env.setdefault("INK2_CISA_WIN", "1024")
        env.setdefault("INK2_CISA_MASK", "3f")
    if overrides:
        env["INK2_ALLOW_TUNING_OVERRIDE"] = "1"
        for key, value in overrides.items():
            if key.startswith("INK2_") or key.startswith("STRATA_"):
                env[key] = str(value)
    return env


def qwen4_home() -> Path:
    return data_home() / "models" / "qwen4-35b-a3b"


def sagittarius_home() -> Path:
    return data_home() / "models" / "sagittarius-a"


def find_qwen4_shard() -> Path | None:
    candidates = [
        qwen4_home() / QWEN4_SHARD1,
        Path.home() / "Models/Qwen4-35B-A3B-GGUF" / QWEN4_SHARD1,
    ]
    for c in candidates:
        if c.is_file():
            return c
    gsq_dir = Path.home() / "Models/Qwen4-35B-A3B-GSQ-RCO-GGUF"
    if gsq_dir.is_dir():
        for c in sorted(gsq_dir.glob("Qwen4-35B-A3B-GSQ-RCO-*-00001-of-00002.gguf")):
            return c
    return None


def find_sagittarius() -> Path | None:
    for c in (sagittarius_home() / SAGITTARIUS_FILE,
              Path.home() / f"Models/Qwen4-35B-A3B-DFlash2-FP4-GGUF/{SAGITTARIUS_FILE}"):
        if c.is_file():
            return c
    return None


def pull_hf_files(repo: str, revision: str, paths: list[str], dest: Path) -> Path:
    """Download specific files from a HF repo (checksums taken from the snapshot metadata)."""
    encoded_repo = "/".join(urllib.parse.quote(part, safe="") for part in repo.split("/"))
    encoded_revision = urllib.parse.quote(revision, safe="")
    try:
        snapshot = _hf_json(f"{HF}/api/models/{encoded_repo}/revision/{encoded_revision}?blobs=true")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        fail(f"could not resolve Hugging Face repository {repo}@{revision}: {exc}")
    commit = snapshot.get("sha") or revision
    by_path = {item.get("rfilename"): item for item in snapshot.get("siblings") or [] if isinstance(item, dict)}
    dest.mkdir(parents=True, exist_ok=True)
    first = None
    for name in paths:
        item = by_path.get(name)
        if item is None:
            fail(f"required file {name!r} is missing from {repo}@{revision}")
        lfs = item.get("lfs") or {}
        digest = lfs.get("sha256") if isinstance(lfs, dict) else None
        if not digest:
            fail(f"{name} in {repo} has no LFS checksum; refusing unverified download")
        size = int(item.get("size") or 0)
        base = name.rsplit("/", 1)[-1]
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in name.split("/"))
        url = f"{HF}/{encoded_repo}/resolve/{urllib.parse.quote(commit, safe='')}/{encoded_path}?download=true"
        target = dest / base
        if verified(target, size, digest):
            say(f"  {base}: already present")
        else:
            say(f"  {base}:")
            download(url, target, size, digest, base)
        if first is None:
            first = target
    assert first is not None
    return first


def auto_config(hw: dict, model_path: Path) -> dict:
    """VRAM/RAM-based allocation for GGUF runs (validated on RTX 3060 12 GiB)."""
    gpu = hw.get("gpu") or {}
    vram = int(gpu.get("vram_mib") or 0)
    name = model_path.name.lower()
    if "ud-iq4_xs" in name:
        weights_est = 8000
    elif "gsq" in name:
        weights_est = 6100
    else:
        weights_est = 7000
    if vram:
        cache = max(0, min(4096, ((vram - weights_est - 1536) // 256) * 256))
    else:
        cache = 2800
    return {"vram_mib": vram, "weights_est_mib": weights_est, "expert_cache_mib": cache, "context": 4096}


def pull_sagittarius() -> Path | None:
    existing = find_sagittarius()
    if existing is not None and verified(existing, SAGITTARIUS_SIZE, SAGITTARIUS_SHA256):
        say(f"  {SAGITTARIUS_FILE}: already present")
        return existing
    try:
        resources = resolve_hf_snapshot(SAGITTARIUS_REPO, "main", [(SAGITTARIUS_FILE, SAGITTARIUS_SHA256)])
    except (OSError, ValueError, urllib.error.URLError) as exc:
        warn(f"could not resolve {SAGITTARIUS_REPO}: {exc}; continuing without the draft")
        return existing
    say("Pulling Sagittarius-A Qwen4 DFlash2 draft")
    sagittarius_home().mkdir(parents=True, exist_ok=True)
    for name, resource in resources.items():
        target = sagittarius_home() / name
        if not verified(target, resource.size, resource.digest):
            download(resource.url, target, resource.size, resource.digest, name)
    return find_sagittarius()


def download_gguf_repo(repo: str, revision: str, dest: Path) -> Path:
    """Download every .gguf (except mmproj) in a Hugging Face repo; return the main shard."""
    encoded_repo = "/".join(urllib.parse.quote(part, safe="") for part in repo.split("/"))
    encoded_revision = urllib.parse.quote(revision, safe="")
    try:
        snapshot = _hf_json(f"{HF}/api/models/{encoded_repo}/revision/{encoded_revision}?blobs=true")
    except (OSError, ValueError, urllib.error.URLError) as exc:
        fail(f"could not resolve Hugging Face repository {repo}@{revision}: {exc}")
    commit = snapshot.get("sha") or revision
    files = []
    for item in snapshot.get("siblings") or []:
        name = item.get("rfilename") or ""
        base = name.rsplit("/", 1)[-1]
        if name.endswith(".gguf") and not base.startswith("mmproj"):
            files.append(item)
    if not files:
        fail(f"no .gguf files found in {repo}@{revision}")
    dest.mkdir(parents=True, exist_ok=True)
    downloaded = []
    for item in files:
        name = item["rfilename"]
        base = name.rsplit("/", 1)[-1]
        lfs = item.get("lfs") or {}
        digest = lfs.get("sha256") if isinstance(lfs, dict) else None
        if not digest:
            fail(f"{name} in {repo} has no LFS checksum; refusing unverified download")
        size = int(item.get("size") or 0)
        encoded_path = "/".join(urllib.parse.quote(part, safe="") for part in name.split("/"))
        url = f"{HF}/{encoded_repo}/resolve/{urllib.parse.quote(commit, safe='')}/{encoded_path}?download=true"
        target = dest / base
        if verified(target, size, digest):
            say(f"  {base}: already present")
        else:
            say(f"  {base}:")
            download(url, target, size, digest, base)
        downloaded.append(target)
    downloaded.sort(key=lambda t: (0 if "00001-of-" in t.name else 1, t.name))
    return downloaded[0]


def find_nemochonk() -> Path | None:
    for root in (data_home() / "models" / "nemochonk", Path.home() / "Models"):
        if (root / NEMO_FILE).is_file():
            return root / NEMO_FILE
    return None


def nemo_profile(args: argparse.Namespace, model: Path) -> str | None:
    profile = getattr(args, "nemo_profile", None)
    if profile:
        return profile
    if model.name.lower().startswith("nemochonk-nano-95b-a7b") and "dflash" not in model.name.lower():
        return "auto"
    return None


def resolve_target(what: str, config: dict, path_arg: str | None = None) -> tuple[str, Path, Path | None]:
    """Resolve a model argument to (kind, model_path, draft_path)."""
    name = (what or "").strip()
    if name.lower() in NEMO_ALIASES:
        model = find_nemochonk()
        if not model:
            fail(f"Place {NEMO_FILE} in ~/Models or pass a local GGUF with --nemo-profile auto", 5)
        return ("nemochonk", model, None)
    if name.lower() in INKLING_ALIASES:
        model = find_model(path_arg, config)
        if model is None:
            fail("inkling-2-mini is not installed; run: betelgeuse pull inkling-2-mini", 5)
        return ("inkling", model, None)
    if name.lower() in QWEN4_ALIASES:
        shard = find_qwen4_shard()
        if shard is None:
            fail("qwen4-35b-a3b GGUF not found; run: betelgeuse pull qwen4-35b-a3b --repo <hf-repository> "
                 "or place UD-IQ4_XS shards in ~/Models/Qwen4-35B-A3B-GGUF", 5)
        return ("qwen4", shard, find_sagittarius())
    path = Path(name).expanduser()
    if path.is_file() and path.suffix == ".gguf":
        draft = find_sagittarius() if "qwen4" in path.name.lower() else None
        return ("gguf", path, draft)
    if path.is_dir():
        ggufs = sorted(path.glob("*.gguf"))
        ggufs = [g for g in ggufs if not g.name.startswith("mmproj")]
        if ggufs:
            ggufs.sort(key=lambda t: (0 if "00001-of-" in t.name else 1, t.name))
            return ("gguf", ggufs[0], find_sagittarius())
        model = find_model(str(path), config)
        if model is not None:
            return ("inkling", model, None)
        fail(f"no .gguf model found in {path}", 5)
    if "/" in name and " " not in name:
        dest = data_home() / "models" / name.rsplit("/", 1)[-1]
        main_shard = download_gguf_repo(name, "main", dest)
        return ("gguf", main_shard, find_sagittarius())
    fail(f"unknown model {what}; supported: qwen4-35b-a3b, inkling-2-mini, a local .gguf path, or <hf-repository>")


def cmd_pull_qwen4(args: argparse.Namespace) -> None:
    dest = Path(args.dir).expanduser() if getattr(args, "dir", None) else qwen4_home()
    repo = getattr(args, "repo", None)
    if repo:
        say(f"Pulling Qwen4 GGUF from {repo} into {dest}")
        if repo == QWEN4_REPO:
            pull_hf_files(repo, args.revision, QWEN4_REPO_FILES, dest)
        else:
            download_gguf_repo(repo, args.revision, dest)
    else:
        local = find_qwen4_shard()
        if local is not None and not str(local).startswith(str(dest)):
            say(f"Qwen4 GGUF already present at {local} (no download needed)")
        else:
            say(f"Pulling Qwen4-35B-A3B UD-IQ4_XS from {QWEN4_REPO} into {dest}")
            pull_hf_files(QWEN4_REPO, args.revision, QWEN4_REPO_FILES, dest)
    if not getattr(args, "no_draft", False):
        pull_sagittarius()
    say("Done. Run: betelgeuse run qwen4-35b-a3b")


def cmd_pull(args: argparse.Namespace) -> None:
    if (args.what or "").lower() in QWEN4_ALIASES or getattr(args, "repo", None):
        if (args.what or "").lower() in QWEN4_ALIASES:
            cmd_pull_qwen4(args)
            return
    if args.what != "inkling-2-mini":
        fail(f"unknown model {args.what}; supported: qwen4-35b-a3b, inkling-2-mini")
    destination = Path(args.dir).expanduser() if args.dir else model_home()
    destination.mkdir(parents=True, exist_ok=True)
    try:
        resources = resolve_hf_snapshot(MODEL_REPO, args.revision, MODEL_FILES)
    except (OSError, ValueError, urllib.error.URLError) as exc:
        fail(f"could not resolve Hugging Face repository {MODEL_REPO}@{args.revision}: {exc}")
    say(f"Pulling inkling-2-mini into {destination} (snapshot {next(iter(resources.values())).revision})")
    for name, resource in resources.items():
        target = destination / name
        if verified(target, resource.size, resource.digest):
            say(f"  {name}: already present")
            continue
        say(f"  {name}:")
        download(resource.url, target, resource.size, resource.digest, name)
    if not args.no_oracle:
        try:
            oracle_resources = resolve_hf_snapshot(ORACLE_REPO, "main", ORACLE_FILES)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            fail(f"could not resolve Hugging Face repository {ORACLE_REPO}: {exc}")
        say(f"Pulling routing oracle (snapshot {next(iter(oracle_resources.values())).revision})")
        for name, resource in oracle_resources.items():
            target = oracle_home() / name
            if verified(target, resource.size, resource.digest):
                say(f"  {name}: already present")
                continue
            download(resource.url, target, resource.size, resource.digest, name)
    if not getattr(args, "no_latent", False):
        try:
            latent_resources = resolve_hf_snapshot(MLA_REPO, "main", LATENT_FILES)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            fail(f"could not resolve Hugging Face repository {MLA_REPO}: {exc}")
        say(f"Pulling MLA latent projection (snapshot {next(iter(latent_resources.values())).revision})")
        latent_home().mkdir(parents=True, exist_ok=True)
        for name, resource in latent_resources.items():
            target = latent_home() / name
            if verified(target, resource.size, resource.digest):
                say(f"  {name}: already present")
                continue
            download(resource.url, target, resource.size, resource.digest, name)
    if not getattr(args, "no_dspark", False):
        try:
            dspark_resources = resolve_hf_snapshot(DSPARK_REPO, "main", DSPARK_FILES)
        except (OSError, ValueError, urllib.error.URLError) as exc:
            fail(f"could not resolve Hugging Face repository {DSPARK_REPO}: {exc}")
        say(f"Pulling low-bit DSpark drafter (snapshot {next(iter(dspark_resources.values())).revision})")
        dspark_home().mkdir(parents=True, exist_ok=True)
        for name, resource in dspark_resources.items():
            target = dspark_home() / name
            if verified(target, resource.size, resource.digest):
                say(f"  {name}: already present")
                continue
            download(resource.url, target, resource.size, resource.digest, name)
    say("Done. Run: betelgeuse run inkling-2-mini")


def cmd_list(args: argparse.Namespace) -> None:
    say(f"  nemochonk         Nano 95B-A7B RCO IQ2_XXS  {find_nemochonk() or 'not installed - see docs/guides/nemochonk.md'}")
    config = load_config()
    model = find_model(args.path, config)
    say("Models")
    if model:
        say(f"  inkling-2-mini  installed  {model}")
    else:
        say("  inkling-2-mini  not installed  (run: betelgeuse pull inkling-2-mini)")
    shard = find_qwen4_shard()
    if shard:
        say(f"  qwen4-35b-a3b  installed  {shard}")
    else:
        say("  qwen4-35b-a3b  not installed  (run: betelgeuse pull qwen4-35b-a3b --repo <hf-repository>)")
    draft = find_sagittarius()
    say(f"  sagittarius-a (Qwen4 DFlash2 draft)  {'installed  ' + str(draft) if draft else 'not installed  (run: betelgeuse pull qwen4-35b-a3b)'}")
    hw = hardware()
    enabled, reason = oracle_state(hw, config)
    say("Oracle")
    say(f"  routing oracle  {'ready' if enabled else 'not ready'}  {reason}")


def cmd_info(args: argparse.Namespace) -> None:
    if args.what.lower() in NEMO_ALIASES:
        say(f"NemoChonk Nano 95B-A7B | RCO IQ2_XXS local | {find_nemochonk() or 'not installed'}")
        say("Linux CUDA SM86, 12 GiB VRAM, 16 GiB RAM, NVMe. Profiles: auto, short, long, native (MXFP4 GGUF).")
        return
    if (args.what or "").lower() in QWEN4_ALIASES:
        hw = hardware()
        shard = find_qwen4_shard()
        draft = find_sagittarius()
        say("qwen4-35b-a3b")
        say(f"  Local path:    {shard or 'not installed (betelgeuse pull qwen4-35b-a3b --repo <hf-repository>)'}")
        say(f"  Draft:         {draft or 'not installed (Sagittarius-A, Betelgeuse-AI/sagittarius-a)'}")
        say("  Formats:       GGUF (UD-IQ4_XS validated; GSQ-RCO also runs)")
        say("  GPU:           " + hw['gpu'].get('name', 'none detected') + f" (SM {hw['gpu'].get('compute_cap', '?')})")
        say("  Context:       up to 524288 with BasinKV host-backed KV (validated); GPU-resident KV does not fit 512K on 12 GiB")
        say("  Acceleration:  DFlash2 draft (Sagittarius-A), NVFP4 host KV, phase-aware prefill")
        return
    if args.what != "inkling-2-mini":
        fail(f"unknown model {args.what}; supported: qwen4-35b-a3b, inkling-2-mini")
    config = load_config()
    hw = hardware()
    model = find_model(args.path, config)
    say("inkling-2-mini")
    say(f"  Source:        {HF}/{MODEL_REPO}")
    say(f"  Local path:    {model or 'not installed'}")
    say("  Weight bytes:  resolved from Hugging Face metadata during pull")
    say(f"  Files:         {len(MODEL_FILES)}")
    say(f"  Native repo:   {GH}/{REPO} {TAG}")
    say(f"  GPU:           {hw['gpu'].get('name', 'none detected')} (SM {hw['gpu'].get('compute_cap', '?')})")
    say(f"  Context range: 8192 - 131072 (release validated at 16896)")
    enabled, reason = oracle_state(hw, config)
    say(f"  Oracle:        {reason}")


def cmd_doctor(args: argparse.Namespace) -> None:
    config = load_config()
    hw = hardware()
    problems = 0

    def report(label: str, ok: bool, detail: str, hint: str = "") -> None:
        nonlocal problems
        status = "OK  " if ok else "WARN"
        say(f"  [{status}] {label}: {detail}")
        if not ok and hint:
            say(f"         -> {hint}")
        if not ok and label in ("binaries", "model", "GPU"):
            problems += 1

    say("Betelgeuse doctor")
    report("platform", hw["os"] == "Linux" and hw["arch"] == "x86_64", f"{hw['os']} {hw['arch']}", "Prebuilt binaries are Linux x86-64 SM86 only; build from source elsewhere")
    try:
        find_binary("bel-server")
        find_binary("bel-cli")
        report("binaries", True, str(install_root() / "bin"))
    except SystemExit:
        report("binaries", False, "not found", "Run the installer or set BETELGEUSE_BIN")
    model = find_model(args.path, config)
    report("model", model is not None, str(model) if model else "not found", "Run: betelgeuse pull inkling-2-mini")
    gpu = hw["gpu"]
    report("GPU", bool(gpu), gpu.get("name", "no NVIDIA GPU detected"), "Native Inkling execution requires NVIDIA CUDA")
    if gpu:
        report("compute capability", gpu["compute_cap"] == "8.6", gpu["compute_cap"], "Prebuilt binaries are SM86; build from source for other GPUs")
        report("driver", gpu["driver"] >= "580", gpu["driver"], "CUDA 13.3 needs driver 580 or newer")
        report("VRAM", gpu["vram_mib"] >= 10000, f"{gpu['vram_mib']} MiB", "At least 12 GB is validated")
    report("system RAM", hw["ram_gib"] >= 12, f"{hw['ram_gib']:.1f} GiB", "16 GB is validated")
    report("CPU AVX2", hw["cpu"]["avx2"], str(hw["cpu"]["avx2"]), "AVX2 is required for the packed kernels")
    enabled, reason = oracle_state(hw, config)
    report("oracle", True, reason)
    report("context", True, f"{choose_context(hw, config.get('context', 0))} tokens")
    report("threads", True, str(choose_threads(hw, config.get("threads", 0))))
    say(f"Result: {'ready' if problems == 0 else str(problems) + ' blocking issue(s)'}")
    if problems:
        raise SystemExit(1)


def cmd_run(args: argparse.Namespace, config: dict, hw: dict, use_oracle: bool, model: Path) -> None:
    ctx = choose_context(hw, args.context or config.get("context", 0))
    threads = choose_threads(hw, args.threads or config.get("threads", 0))
    argv = [
        str(find_binary("bel-cli")), "-m", str(model), "-c", str(ctx), "-t", str(threads),
        "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
    ]
    if args.prompt:
        argv += ["-p", args.prompt]
    if args.one_shot:
        argv += ["-st", "-n", str(args.max_tokens)]
    elif args.max_tokens:
        argv += ["-n", str(args.max_tokens)]
    if args.no_display_prompt:
        argv += ["--no-display-prompt"]
    if args.extra:
        argv += args.extra
    say(f"Model: {model.name}  Context: {ctx}  Threads: {threads}  Oracle: {'on' if use_oracle else 'off'}")
    raise SystemExit(subprocess.run(argv, env=runtime_env(hw, config, use_oracle)).returncode)


def filtered_server_line(line: str) -> bool:
    lowered = line.lower()
    return any(token in lowered for token in (
        "prompt eval time", "eval time", "tokens per second", "tok/s",
        "ready", "listening", "error", "failed", "model loaded",
    ))


def cmd_serve(args: argparse.Namespace, config: dict, hw: dict, use_oracle: bool, model: Path) -> None:
    ctx = choose_context(hw, args.context or config.get("context", 0))
    threads = choose_threads(hw, args.threads or config.get("threads", 0))
    host = args.host or config.get("host", "127.0.0.1")
    port = args.port or config.get("port", 8080)
    argv = [
        str(find_binary("bel-server")), "-m", str(model), "-c", str(ctx), "-t", str(threads),
        "--host", host, "--port", str(port), "-fa", "on", "-ctk", "q8_0", "-ctv", "q4_0",
    ]
    if args.no_webui:
        argv.append("--no-webui")
    if args.extra:
        argv += args.extra
    say(f"Model: {model.name}  Context: {ctx}  Threads: {threads}  Oracle: {'on' if use_oracle else 'off'}")
    say(f"Starting API on http://{host}:{port}/ ...")
    log_path = data_home() / "logs" / "server.log"
    log_path.parent.mkdir(parents=True, exist_ok=True)
    verbose = args.verbose or config.get("verbose", False)
    with log_path.open("w") as log:
        proc = subprocess.Popen(argv, env=runtime_env(hw, config, use_oracle), stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True)

        def reader() -> None:
            assert proc.stdout is not None
            for line in proc.stdout:
                log.write(line)
                log.flush()
                if verbose or filtered_server_line(line):
                    say(line.rstrip())

        thread = threading.Thread(target=reader, daemon=True)
        thread.start()
        url = f"http://127.0.0.1:{port}/health"
        start = time.monotonic()
        ready = False
        try:
            while time.monotonic() - start < 600:
                if proc.poll() is not None:
                    fail(f"server exited with code {proc.returncode}; see {log_path}", 6)
                try:
                    with urllib.request.urlopen(url, timeout=2) as response:
                        if response.status == 200:
                            ready = True
                            break
                except Exception:
                    time.sleep(1)
            if not ready:
                fail(f"server did not become ready in 600 s; see {log_path}", 6)
            say(f"Model loaded in {time.monotonic() - start:.0f} s")
            say(f"Web UI: http://{host}:{port}/")
            say(f"OpenAI API: http://{host}:{port}/v1/chat/completions")
            say("Press Ctrl-C to stop the server.")
            while proc.poll() is None:
                time.sleep(0.5)
        except KeyboardInterrupt:
            say("Stopping server...")
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=30)
            except subprocess.TimeoutExpired:
                proc.kill()
                proc.wait(timeout=10)
    say(f"Server log: {log_path}")


def cmd_models(args: argparse.Namespace) -> None:
    config = load_config()
    say("Supported models")
    say(f"  nemochonk         Nano 95B-A7B RCO IQ2_XXS  {find_nemochonk() or 'not installed - see docs/guides/nemochonk.md'}")
    model = find_model(None, config)
    say(f"  inkling-2-mini    native safetensors (bel-inkling2/bel-cli)  {'installed: ' + str(model) if model else 'not installed - betelgeuse pull inkling-2-mini'}")
    shard = find_qwen4_shard()
    say(f"  qwen4-35b-a3b     GGUF (bel-server/bel-cli, BasinKV + DFlash2)  {'installed: ' + str(shard) if shard else 'not installed - betelgeuse pull qwen4-35b-a3b --repo <hf-repository>'}")
    draft = find_sagittarius()
    say(f"  sagittarius-a     Qwen4 DFlash2 draft (Betelgeuse-AI/sagittarius-a)  {'installed: ' + str(draft) if draft else 'not installed'}")
    say("  <path.gguf>       any local GGUF via betelgeuse run/serve <path>")
    say("  <org/repo>        any Hugging Face GGUF repository via betelgeuse pull/run/serve <org/repo>")


def gguf_extra_args(model: Path, draft: Path | None, qwen4: bool, adaptive: bool = True) -> list[str]:
    argv: list[str] = []
    shard2_name = model.name.replace("00001-of-00002", "00002-of-00002")
    shard2 = model.with_name(shard2_name)
    if shard2.is_file() and shard2 != model:
        argv += ["--ple", str(shard2)]
    if qwen4 and draft is not None:
        argv += ["--spec-type", "draft-dflash2", "-md", str(draft), "-ngld", "99",
                 "-ctkd", "bf16", "-ctvd", "bf16", "--spec-draft-n-ubatch", "64",
                 "--spec-draft-n-max", "7", "--spec-draft-n-min", "1", "--spec-draft-p-min", "0",
                 "--spec-verify", "batched"]
        if adaptive:
            argv += ["--spec-draft-adaptive"]
    return argv


def cmd_run_gguf(args: argparse.Namespace, hw: dict, model: Path, draft: Path | None, qwen4: bool) -> None:
    profile = nemo_profile(args, model)
    plan = auto_config(hw, model)
    default_ctx = (131072 if profile == "long" else 4096) if profile else plan["context"]
    ctx = args.context or default_ctx
    threads = choose_threads(hw, args.threads or 0)
    argv = [str(find_binary("bel-cli")), "-m", str(model), "-c", str(ctx), "-t", str(threads)]
    if profile:
        qwen4, draft = False, None
        argv += ["--nemo-profile", profile]
    else:
        argv += ["-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]
    if qwen4:
        # best measured legacy profile (no BasinKV): large expert cache + phase ubatch 4096
        argv += ["-b", "512", "-ub", "512", "--moe-cache-mib", str(plan["expert_cache_mib"]),
                 "--moe-cache-cpu-share", "0", "--prefill-min-tokens", "4096", "--prefill-ubatch", "2048",
                 "--n-cpu-moe", "25", "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU"]
        say(f"Auto allocator: VRAM {plan['vram_mib']} MiB, weights est. {plan['weights_est_mib']} MiB -> expert cache {plan['expert_cache_mib']} MiB, ctx {ctx}")
    argv += gguf_extra_args(model, draft, qwen4, adaptive=False)
    if getattr(args, "prompt", None):
        argv += ["-p", args.prompt]
    if getattr(args, "one_shot", False):
        argv += ["-st", "-n", str(args.max_tokens or 512)]
    elif getattr(args, "max_tokens", 0):
        argv += ["-n", str(args.max_tokens)]
    if getattr(args, "no_display_prompt", False):
        argv += ["--no-display-prompt"]
    if getattr(args, "extra", None):
        argv += args.extra
    say(f"Model: {model.name}  Context: {ctx}  Threads: {threads}  Draft: {'Sagittarius-A' if draft else 'none'}")
    raise SystemExit(subprocess.run(argv).returncode)


def cmd_serve_gguf(args: argparse.Namespace, hw: dict, model: Path, draft: Path | None, qwen4: bool, config: dict) -> None:
    profile = nemo_profile(args, model)
    plan = auto_config(hw, model)
    default_ctx = (131072 if profile == "long" else 4096) if profile else (4096 if qwen4 else 8192)
    ctx = args.context or default_ctx
    threads = choose_threads(hw, args.threads or 0)
    host = getattr(args, "host", None) or config.get("host", "127.0.0.1")
    port = getattr(args, "port", 0) or config.get("port", 8080)
    argv = [str(find_binary("bel-server")), "-m", str(model), "-c", str(ctx), "-t", str(threads),
            "--host", host, "--port", str(port)]
    if profile:
        qwen4, draft = False, None
        argv += ["--nemo-profile", profile]
    else:
        argv += ["-fa", "on", "-ctk", "q4_0", "-ctv", "q4_0"]
    if qwen4:
        # best measured legacy profile (no BasinKV); see betelgeuse -dev for the 512K BasinKV launch
        argv += ["-b", "512", "-ub", "512", "--moe-cache-mib", str(plan["expert_cache_mib"]),
                 "--moe-cache-cpu-share", "0", "--prefill-min-tokens", "4096", "--prefill-ubatch", "2048",
                 "--n-cpu-moe", "25", "-ot", r"blk\.25\.ffn_(up|down)_exps\.weight=CPU,per_layer_token_embd\.weight=CPU",
                 "--load-mode", "none", "--lazy-mode", "on", "--cache-ram", "0", "--no-warmup"]
        say(f"Auto allocator: VRAM {plan['vram_mib']} MiB, weights est. {plan['weights_est_mib']} MiB -> expert cache {plan['expert_cache_mib']} MiB, ctx {ctx}")
    argv += gguf_extra_args(model, draft, qwen4)
    if getattr(args, "no_webui", False):
        argv.append("--no-webui")
    if getattr(args, "extra", None):
        argv += args.extra
    say(f"Model: {model.name}  Context: {ctx}  Threads: {threads}  Draft: {'Sagittarius-A' if draft else 'none'}")
    say(f"Starting API on http://{host}:{port}/ ... (Ctrl-C to stop)")
    raise SystemExit(subprocess.run(argv).returncode)


def cmd_launch(args: argparse.Namespace) -> None:
    hw = hardware()
    gpu = hw.get("gpu") or {}
    say("BETELGEUSE")
    say("Local inference engine")
    say("")
    say(f"GPU       {gpu.get('name', 'none detected')}")
    say(f"VRAM      {(gpu.get('vram_mib', 0) / 1024):.0f} GiB")
    say(f"RAM       {hw.get('ram_gib', 0):.0f} GiB")
    say(f"Backend   {'CUDA' if gpu else 'CPU'}")
    plan = auto_config(hw, Path(QWEN4_SHARD1))
    say(f"Auto      VRAM {plan['vram_mib']} MiB -> Qwen4 expert cache {plan['expert_cache_mib']} MiB, ctx {plan['context']}")
    config = load_config()

    def ask(prompt: str) -> str:
        try:
            return input(prompt).strip()
        except EOFError:
            fail("no input available (interactive terminal required)", 2)

    say("")
    say("Select a model")
    say("  1  Qwen4-35B-A3B            (validated on RTX 3060)")
    say("  2  Inkling 2 Mini")
    say("  3  Browse downloaded models")
    say("  4  Load a local GGUF")
    say("  5  Load from Hugging Face")
    say("  6  NemoChonk Nano 95B-A7B   (local RCO IQ2_XXS)")
    choice = ask("> ")
    what = ""
    if choice == "1":
        what = "qwen4-35b-a3b"
        kind, model_path, draft_path = resolve_target(what, config)
    elif choice == "2":
        what = "inkling-2-mini"
        kind, model_path, draft_path = resolve_target(what, config)
    elif choice == "3":
        found: list[Path] = []
        for root in (data_home() / "models", Path.home() / "Models"):
            if root.is_dir():
                found += sorted(root.rglob("*.gguf"))[:50]
        if not found:
            fail("no downloaded GGUF models found", 5)
        for i, f in enumerate(found, 1):
            say(f"  {i}  {f}")
        pick = ask("Model number> ")
        try:
            model_path = found[int(pick) - 1]
        except (ValueError, IndexError):
            fail(f"invalid selection {pick!r}", 2)
        draft_path = find_sagittarius()
        kind = "gguf"
        what = str(model_path)
    elif choice == "4":
        p = ask("Local GGUF path> ")
        kind, model_path, draft_path = resolve_target(p, config)
        what = p
    elif choice == "6":
        kind, model_path, draft_path = resolve_target("nemochonk", config)
    elif choice == "5":
        repo = ask("Hugging Face repository (org/name)> ")
        kind, model_path, draft_path = resolve_target(repo, config)
        what = repo
    else:
        fail(f"invalid selection {choice!r}", 2)

    say("")
    say("Mode")
    say("  1  Chat")
    say("  2  OpenAI-compatible server")
    mode = ask("> ")
    if kind == "inkling":
        ns = argparse.Namespace(command="run" if mode != "2" else "serve", what="inkling-2-mini", path=None,
                                prompt=None, one_shot=False, max_tokens=0, context=0, threads=0,
                                no_oracle=False, no_display_prompt=False, no_webui=False,
                                host=None, port=0, set_values=[], extra=[])
        use_oracle, reason = oracle_state(hw, config)
        say(f"Oracle: {reason}")
        if mode == "2":
            cmd_serve(ns, config, hw, use_oracle, model_path)
        else:
            cmd_run(ns, config, hw, use_oracle, model_path)
        return
    qwen4 = kind == "qwen4" or "qwen4" in model_path.name.lower()
    if mode == "2":
        ns = argparse.Namespace(context=0, threads=0, host=None, port=0, no_webui=False, extra=[])
        cmd_serve_gguf(ns, hw, model_path, draft_path, qwen4, config)
    else:
        ns = argparse.Namespace(context=0, threads=0, prompt=None, one_shot=False, max_tokens=0,
                                no_display_prompt=False, extra=[])
        cmd_run_gguf(ns, hw, model_path, draft_path, qwen4)


def cmd_update(args: argparse.Namespace) -> None:
    installer = install_root() / "install.sh"
    if installer.is_file():
        argv = ["sh", str(installer), "--prebuilt", "--latest"]
        if args.check:
            argv.append("--check")
        raise SystemExit(subprocess.run(argv).returncode)
    say(f" Betelgeuse {VERSION} is the current local release.")
    say(f"To update: curl -fsSL {GH}/{REPO}/releases/latest/download/install.sh -o install.sh && sh install.sh")


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="betelgeuse", description="Run Inkling 2 Mini locally.")
    parser.add_argument("--version", action="version", version=f"betelgeuse {VERSION}")
    parser.add_argument("--verbose", action="store_true", help="show full engine output")
    sub = parser.add_subparsers(dest="command", required=True)

    pull = sub.add_parser("pull", help="download a model and the routing oracle")
    pull.add_argument("what", nargs="?", default="inkling-2-mini")
    pull.add_argument("--dir", help="model directory (default: XDG data home)")
    pull.add_argument("--revision", default="main", help="Hugging Face revision to download (default: main)")
    pull.add_argument("--no-oracle", action="store_true")
    pull.add_argument("--no-latent", action="store_true", help="skip the MLA latent projection")
    pull.add_argument("--no-dspark", action="store_true", help="skip the low-bit DSpark drafter")
    pull.add_argument("--repo", help="Hugging Face repository for qwen4-35b-a3b (org/name)")
    pull.add_argument("--no-draft", action="store_true", help="skip the Sagittarius-A Qwen4 draft")
    pull.set_defaults(func=cmd_pull)

    listing = sub.add_parser("list", help="show installed models")
    listing.add_argument("--path", help="check a specific model directory")
    listing.set_defaults(func=cmd_list)

    info = sub.add_parser("info", help="show model details")
    info.add_argument("what", nargs="?", default="inkling-2-mini")
    info.add_argument("--path", help="check a specific model directory")
    info.set_defaults(func=cmd_info)

    doctor = sub.add_parser("doctor", help="check hardware and installation")
    doctor.add_argument("--path", help="check a specific model directory")
    doctor.set_defaults(func=cmd_doctor)

    run = sub.add_parser("run", help="interactive terminal chat (model alias, .gguf path, or HF repository)")
    run.add_argument("what", nargs="?", default="inkling-2-mini")
    run.add_argument("--path", help="model directory")
    run.add_argument("--prompt", help="start with this prompt")
    run.add_argument("--one-shot", action="store_true", help="answer once and exit")
    run.add_argument("--max-tokens", type=int, default=0)
    run.add_argument("--context", type=int, default=0)
    run.add_argument("--threads", type=int, default=0)
    run.add_argument("--no-oracle", action="store_true")
    run.add_argument("--no-display-prompt", action="store_true")
    run.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE")
    run.set_defaults(func=cmd_run)

    serve = sub.add_parser("serve", help="start the OpenAI-compatible API and web UI")
    serve.add_argument("what", nargs="?", default="inkling-2-mini")
    serve.add_argument("--path", help="model directory")
    serve.add_argument("--host")
    serve.add_argument("--port", type=int, default=0)
    serve.add_argument("--context", type=int, default=0)
    serve.add_argument("--threads", type=int, default=0)
    serve.add_argument("--no-oracle", action="store_true")
    serve.add_argument("--no-webui", action="store_true")
    serve.add_argument("--set", dest="set_values", action="append", default=[], metavar="KEY=VALUE")
    serve.set_defaults(func=cmd_serve)

    for command in (run, serve):
        command.add_argument("--nemo-profile", choices=("auto", "short", "long", "native"), help="NemoChonk GGUF allocation profile")

    models = sub.add_parser("models", help="list supported models and installed status")
    models.add_argument("--path", help="check a specific model directory")
    models.set_defaults(func=lambda a: cmd_models(a))

    launch = sub.add_parser("launch", help="interactive model selection")
    launch.set_defaults(func=lambda a: cmd_launch(a))

    update = sub.add_parser("update", help="update Betelgeuse to the latest release")
    update.add_argument("--check", action="store_true", help="only check for an update")
    update.set_defaults(func=cmd_update)
    return parser


def main() -> None:
    if len(sys.argv) > 1 and sys.argv[1] in ("-dev", "--dev"):
        binary = find_binary("bel-server")
        os.execv(str(binary), ["bel-server"] + sys.argv[2:])
    parser = build_parser()
    args, unknown = parser.parse_known_args()
    args.extra = unknown
    config = load_config()
    if getattr(args, "verbose", False):
        config["verbose"] = True
    for assignment in getattr(args, "set_values", []):
        if "=" not in assignment:
            fail(f"expected KEY=VALUE, got {assignment}")
        key, value = assignment.split("=", 1)
        (config.setdefault("overrides", {}))[key] = value
    if getattr(args, "set_values", []):
        save_config(config)
    if args.command in ("pull", "models", "list", "info", "doctor", "update", "launch"):
        args.func(args)
        return
    hw = hardware()
    kind, model_path, draft_path = resolve_target(getattr(args, "what", ""), config, getattr(args, "path", None))
    if kind != "inkling":
        qwen4 = kind == "qwen4" or "qwen4" in model_path.name.lower()
        if args.command == "serve":
            cmd_serve_gguf(args, hw, model_path, draft_path, qwen4, config)
        else:
            cmd_run_gguf(args, hw, model_path, draft_path, qwen4)
        return
    use_oracle, reason = oracle_state(hw, config)
    if getattr(args, "no_oracle", False):
        use_oracle = False
        reason = "disabled by --no-oracle"
    say(f"Oracle: {reason}")
    args.func(args, config, hw, use_oracle, model_path)


if __name__ == "__main__":
    main()
