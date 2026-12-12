# Install Betelgeuse

Betelgeuse v0.10.0 publishes release artifacts listed in its SHA-256 manifest. The Linux native
Inkling artifact targets x86-64 NVIDIA SM86. Windows CUDA artifacts are standard GGUF builds;
the native Inkling engine and Oracle are not enabled in those packages. No model or oracle
weights are included.

## Linux

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh
sh install.sh
```

Add the default install directory to this shell's path to call the bundled tools by name:

```sh
# bash / zsh
export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"
# fish
fish_add_path $HOME/.local/opt/betelgeuse/bin
```

Pin a version with `--version 0.10.0` (or a `releases/download/v0.10.0/` URL) for reproducible installs.

The installer checks the release manifest and SHA-256 before unpacking. Automatic selection
requires an NVIDIA driver version 580 or newer and compute capability 8.6 for the verified CUDA 13
archive. It installs to `~/.local/opt/betelgeuse` by default and does not need root.

Useful overrides:

```sh
sh install.sh --version 0.10.0 --backend cuda13 --install-dir "$HOME/.local/opt/betelgeuse"
sh install.sh --uninstall --install-dir "$HOME/.local/opt/betelgeuse"
```

The installer preserves downloaded models and configuration outside its binary install directory.
This release has no CPU-only archive; `--cpu-only` cannot select an artifact until one is published.

## Windows

Run PowerShell as the current user; administrator rights are not needed for a user-directory install.

```powershell
Invoke-WebRequest `
  https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.0/install.ps1 `
  -OutFile "$env:TEMP\betelgeuse-install.ps1"

powershell -ExecutionPolicy Bypass -File "$env:TEMP\betelgeuse-install.ps1"
```

Automatic Windows selection requires an x86-64 system and an SM86 NVIDIA GPU. It selects CUDA 13.5
with driver 620 or newer, or CUDA 12.4 with driver 551.61 or newer. Override the choice with
`--backend cuda12` or `--backend cuda13`. The installer checks the selected archive's SHA-256
before extracting. Each package passes native MSVC/NVCC compilation and archive startup checks;
GitHub-hosted runners do not provide GPU hardware for runtime validation. The archive bundles
redistributable runtime DLLs; the NVIDIA display driver is still required.
The driver thresholds follow NVIDIA's [CUDA 12.4](https://docs.nvidia.com/cuda/archive/12.4.0/cuda-toolkit-release-notes/index.html)
and [CUDA 13.5](https://docs.nvidia.com/cuda/cuda-toolkit-release-notes/) release documentation.

```powershell
powershell -ExecutionPolicy Bypass -File "$env:TEMP\betelgeuse-install.ps1" `
  --version 0.10.0 --backend cuda13 `
  --install-dir "$env:LOCALAPPDATA\Programs\Betelgeuse"

powershell -ExecutionPolicy Bypass -File "$env:TEMP\betelgeuse-install.ps1" --uninstall
```

## Build from source

The validated native Inkling profile is Linux x86-64, CUDA 13.3, SM86, Release, FlashAttention,
CUDA graphs and native CPU tuning. Exact commands are in [the build guide](betelgeuse.md#configure-and-build).
Native Inkling support outside this target is not implied by a successful GGUF build.

## Models and downloads

Model files are downloaded separately. For native Inkling, pull the original Inkling 2 Mini
safetensors checkpoint. Public repositories need no token. For gated repositories, set `HF_TOKEN`
to a Hugging Face access token accepted by that repository before pulling. The downloader resolves
the requested revision to an immutable snapshot, handles nested repository paths and resumes
verified files.

```sh
betelgeuse pull inkling-2-mini
betelgeuse list
betelgeuse doctor
```

Read the license for each model before use. Do not put model weights inside the release archive or
source repository.
