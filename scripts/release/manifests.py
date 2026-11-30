#!/usr/bin/env python3
"""Generate release feeds and checksums from completed archives."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import subprocess


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--release-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--repository", default="Betelgeuse-AI/Betelgeuse")
    args = parser.parse_args()
    root = args.release_dir

    def sha256(path: Path) -> str:
        digest = hashlib.sha256()
        with path.open("rb") as stream:
            for chunk in iter(lambda: stream.read(1024 * 1024), b""):
                digest.update(chunk)
        return digest.hexdigest()

    artifacts = []
    for path in sorted(root.glob("betelgeuse-*")):
        if not path.is_file() or path.suffix not in (".gz", ".zip"):
            continue
        stem = path.name.removeprefix(f"betelgeuse-{args.version}-").removesuffix(".tar.gz").removesuffix(".zip")
        fields = stem.split("-")
        if len(fields) < 3:
            continue
        os_name, arch, backend = fields[0], fields[1], "-".join(fields[2:])
        digest = sha256(path)
        model_formats = ["GGUF"]
        if os_name == "linux" and backend == "cuda13":
            model_formats.insert(0, "native-inkling-safetensors")
        gpu_architectures = ["sm_86"] if backend.startswith("cuda") else []
        if os_name == "linux":
            minimum_runtime = "glibc 2.39+; NVIDIA driver 580+; CUDA 13 runtime libraries included; NVIDIA driver library required" if backend.startswith("cuda") else "OS runtime dependencies listed in package README"
        elif os_name == "windows":
            minimum_driver = "551.61" if backend == "cuda12" else "580.65.6"
            minimum_runtime = f"Windows 10/11 x64; NVIDIA display driver {minimum_driver}+; CUDA runtime DLLs included"
        else:
            minimum_runtime = "OS runtime dependencies listed in package README"
        cpu_requirements = "x86_64; AVX2; AVX-VNNI improves routing oracle" if arch == "x86_64" and os_name == "linux" else arch
        entry = {
            "schema_version": 1,
            "version": args.version,
            "commit": args.commit,
            "os": os_name,
            "architecture": arch,
            "backend": backend,
            "supported_gpu_architectures": gpu_architectures,
            "cpu_requirements": cpu_requirements,
            "archive": path.name,
            "archive_size": path.stat().st_size,
            "sha256": digest,
            "download_url": f"https://github.com/{args.repository}/releases/download/v{args.version}/{path.name}",
            "model_formats": model_formats,
            "features": ["embedded-dashboard", "bel-monitor", "live-telemetry", "ngram-mod"],
            "minimum_runtime": minimum_runtime,
            "validation": "runtime-validated on RTX 3060 12 GB" if os_name == "linux" and backend == "cuda13" else "compile-tested; GPU runtime validation not performed on GitHub-hosted runners",
        }
        artifacts.append(entry)

    latest = {"schema_version": 1, "version": args.version, "commit": args.commit, "artifacts": artifacts}
    (root / "latest.json").write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
    (root / "betelgeuse-feed.json").write_text(json.dumps(latest, indent=2) + "\n", encoding="utf-8")
    for os_name, arch in sorted({(entry["os"], entry["architecture"]) for entry in artifacts}):
        platform_artifacts = [entry for entry in artifacts if entry["os"] == os_name and entry["architecture"] == arch]
        (root / f"betelgeuse-feed-{os_name}-{arch}.json").write_text(
            json.dumps({"schema_version": 1, "version": args.version, "commit": args.commit, "artifacts": platform_artifacts}, indent=2) + "\n",
            encoding="utf-8",
        )
    rows = ["schema_version\t1", "version\t" + args.version,
            "artifact\tos\tarch\tbackend\tsize\tsha256\turl\tmodel_formats"]
    for item in artifacts:
        rows.append("\t".join((item["archive"], item["os"], item["architecture"], item["backend"],
                               str(item["archive_size"]), item["sha256"], item["download_url"],
                               ",".join(item["model_formats"]))))
    (root / "install-manifest.txt").write_text("\n".join(rows) + "\n", encoding="utf-8")

    checked = []
    for path in sorted(root.iterdir()):
        if path.is_file() and path.name not in ("SHA256SUMS.txt",) and not path.name.endswith((".sig", ".minisig")):
            digest = sha256(path)
            checked.append(f"{digest}  {path.name}")
    (root / "SHA256SUMS.txt").write_text("\n".join(checked) + "\n", encoding="ascii")

    key = os.environ.get("MINISIGN_SECRET_KEY")
    if key:
        subprocess.run(["minisign", "-S", "-s", key, "-m", str(root / "SHA256SUMS.txt")], check=True)
    print(f"generated manifests for {len(artifacts)} archive(s) in {root}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
