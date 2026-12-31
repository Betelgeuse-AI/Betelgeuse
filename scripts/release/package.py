#!/usr/bin/env python3
"""Build a relocatable Linux CUDA archive from a validated CMake build."""

from __future__ import annotations

import argparse
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile


SYSTEM_LIBS = re.compile(r"^(libc(?:\.so|-[0-9])|libm\.so|libpthread\.so|librt\.so|libdl\.so|ld-linux|libresolv\.so|libutil\.so|libnss_)")
CUDA_LIB_DIRS = ("/opt/cuda/", "/usr/local/cuda")
BUNDLED_SYSTEM_LIBS = ("libstdc++", "libgcc_s", "libgomp", "liburing")
REQUIRED_EXECUTABLES = {
    "bel-server": "bel-server",
    "bel-cli": "bel-cli",
    "bel-monitor": "bel-monitor",
}
OPTIONAL_EXECUTABLES = {
    "bel-inkling2": "bel-inkling2",
    "llama-bench": "bel-bench",
}


def should_bundle(path: Path) -> bool:
    name = path.name
    if name.startswith("libcuda.so") or name.startswith("libnvidia-"):
        return False
    if SYSTEM_LIBS.match(name):
        return False
    if any(root in str(path) for root in CUDA_LIB_DIRS):
        return True
    return any(name.startswith(prefix) for prefix in BUNDLED_SYSTEM_LIBS)


def copy_runtime_libraries(stage: Path, build_bin: Path) -> None:
    lib_dir = stage / "lib"
    env = os.environ.copy()
    cuda_paths = []
    for root in (
        Path("/opt/cuda/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib64"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib"),
        Path("/usr/local/cuda/targets/x86_64-linux/lib/stubs"),
    ):
        if root.is_dir():
            cuda_paths.append(str(root))
    env["LD_LIBRARY_PATH"] = os.pathsep.join([str(lib_dir), str(build_bin), *cuda_paths])

    def is_elf(path: Path) -> bool:
        with path.open("rb") as stream:
            return stream.read(4) == b"\x7fELF"

    queue = [path for path in stage.rglob("*") if path.is_file() and
             (path.parent.name == "bin" or ".so" in path.name) and is_elf(path)]
    seen: set[str] = set()
    while queue:
        current = queue.pop()
        if str(current) in seen:
            continue
        seen.add(str(current))
        result = subprocess.run(["ldd", str(current)], text=True, capture_output=True, env=env, check=False)
        if result.returncode:
            raise RuntimeError(f"ldd failed for {current}: {result.stderr.strip()}")
        for line in result.stdout.splitlines():
            match = re.search(r"=>\s+(/[^\s]+)", line)
            dependency = line.split("=>", 1)[0].strip() if "=>" in line else ""
            if not match:
                match = re.match(r"\s*(/[^\s]+)\s+\(", line)
                dependency = ""
            if not match:
                if "not found" in line:
                    raise RuntimeError(f"unresolved runtime dependency for {current}: {line.strip()}")
                continue
            source = Path(match.group(1)).resolve()
            if not should_bundle(source):
                continue
            target = lib_dir / (dependency if dependency and "/" not in dependency else source.name)
            if not target.exists():
                shutil.copy2(source, target)
                queue.append(target)


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--build-dir", type=Path, required=True)
    parser.add_argument("--output-dir", type=Path, required=True)
    parser.add_argument("--version", required=True)
    parser.add_argument("--commit", required=True)
    parser.add_argument("--basinkv-license", type=Path, default=None)
    args = parser.parse_args()

    build_bin = args.build_dir / "bin"
    root = Path(__file__).resolve().parents[2]
    archive_name = f"betelgeuse-{args.version}-linux-x86_64-cuda13.tar.gz"
    args.output_dir.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="betelgeuse-package-", dir=args.output_dir) as temp:
        stage = Path(temp) / "package"
        (stage / "bin").mkdir(parents=True)
        (stage / "lib").mkdir()
        (stage / "licenses").mkdir()
        for source_name, dest_name in REQUIRED_EXECUTABLES.items():
            source = build_bin / source_name
            if not source.is_file():
                raise FileNotFoundError(f"required executable missing: {source}")
            shutil.copy2(source, stage / "bin" / dest_name)
        for source_name, dest_name in OPTIONAL_EXECUTABLES.items():
            source = build_bin / source_name
            if source.is_file():
                shutil.copy2(source, stage / "bin" / dest_name)
        shutil.copy2(root / "tools/ux/betelgeuse.py", stage / "bin" / "betelgeuse.py")
        shutil.copy2(root / "scripts/release/betelgeuse", stage / "bin" / "betelgeuse")
        (stage / "bin" / "betelgeuse").chmod(0o755)
        for source in build_bin.glob("lib*.so*"):
            if source.is_file():
                shutil.copy2(source, stage / "lib" / source.name)

        copy_runtime_libraries(stage, build_bin)
        shutil.copy2(root / "README.md", stage / "README.md")
        shutil.copy2(root / "LICENSE", stage / "LICENSE")
        shutil.copy2(root / "AUTHORS", stage / "AUTHORS")
        shutil.copy2(root / "scripts/release/install.sh", stage / "install.sh")
        (stage / "docs/guides").mkdir(parents=True)
        shutil.copy2(root / "docs/guides/nemochonk.md", stage / "docs/guides/nemochonk.md")
        versioned_notes = root / f"RELEASE_NOTES-{args.version}.md"
        legacy_notes = root / "RELEASE_NOTES-0.9.0.md"
        release_notes = versioned_notes if versioned_notes.exists() else (legacy_notes if legacy_notes.exists() else root / "RELEASE_NOTES.md")
        shutil.copy2(release_notes, stage / "RELEASE_NOTES.md")
        shutil.copy2(root / "tools/inkling2/LICENSE.Strata", stage / "LICENSE.Strata")
        shutil.copy2(root / "tools/inkling2/CONTRIBUTING.md", stage / "CONTRIBUTING-Inkling.md")
        shutil.copy2(root / "vendor/cpp-httplib/LICENSE", stage / "LICENSE.cpp-httplib")
        shutil.copy2(root / "licenses/LICENSE-jsonhpp", stage / "LICENSE.jsonhpp")
        basinkv_lic = args.basinkv_license
        if basinkv_lic is None:
            candidate = Path.home() / "basinkv/LICENSE"
            if candidate.is_file():
                basinkv_lic = candidate
        if basinkv_lic is not None and basinkv_lic.is_file():
            shutil.copy2(basinkv_lic, stage / "LICENSE.BasinKV")
        for source, license_name in ((Path("/usr/share/licenses/liburing/LICENSE"), "liburing-LICENSE"),
                                     (Path("/usr/share/licenses/libstdc++/RUNTIME.LIBRARY.EXCEPTION"), "libstdc++-RUNTIME-EXCEPTION"),
                                     (Path("/usr/share/licenses/libgcc/RUNTIME.LIBRARY.EXCEPTION"), "libgcc-RUNTIME-EXCEPTION"),
                                     (Path("/usr/share/licenses/libgomp/RUNTIME.LIBRARY.EXCEPTION"), "libgomp-RUNTIME-EXCEPTION")):
            if source.is_file():
                shutil.copy2(source, stage / "licenses" / license_name)
        for cuda_notice in (Path("/opt/cuda/EULA.txt"), Path("/opt/cuda/LICENSE"),
                            Path("/usr/local/cuda/EULA.txt"), Path("/usr/local/cuda/LICENSE")):
            if cuda_notice.is_file():
                shutil.copy2(cuda_notice, stage / f"NVIDIA-{cuda_notice.name}")
        (stage / "THIRD_PARTY_LICENSES").write_text(
            "Betelgeuse / llama.cpp: MIT; see LICENSE.\n"
            "Strata native Inkling components: see LICENSE.Strata and CONTRIBUTING-Inkling.md.\n"
            "BasinKV (Apache-2.0): see LICENSE.BasinKV (when bundled).\n"
            "cpp-httplib: see LICENSE.cpp-httplib.\n"
            "nlohmann/json: see LICENSE.jsonhpp.\n"
            "Bundled liburing and GCC runtime libraries: notices are in licenses/.\n"
            "CUDA runtime and cuBLAS redistributables: NVIDIA CUDA Toolkit license terms apply.\n"
            "The NVIDIA driver library libcuda.so is not included.\n",
            encoding="utf-8",
        )
        (stage / "build-info.json").write_text(
            '{\n'
            f'  "schema_version": 1,\n  "version": "{args.version}",\n'
            f'  "commit": "{args.commit}",\n  "os": "linux",\n'
            '  "architecture": "x86_64",\n  "backend": "cuda13",\n'
            '  "supported_gpu_architectures": ["sm_86"],\n'
            '  "model_formats": ["native-inkling-safetensors", "GGUF"]\n}\n',
            encoding="utf-8",
        )
        output = args.output_dir / archive_name
        with tarfile.open(output, "w:gz", compresslevel=6) as archive:
            for item in sorted(stage.iterdir()):
                archive.add(item, arcname=item.name, recursive=True)
    print(output)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
