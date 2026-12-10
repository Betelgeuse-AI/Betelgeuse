# Hardware compatibility

| Supported hardware | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | CUDA builds (SM86 prebuilt archive validated; other SMs via source build) |
| AMD / Intel GPUs, Apple silicon, CPU-only | Standard llama.cpp GGUF backends (generic GGUF path only) |

Betelgeuse-specific acceleration (Qwen4 BasinKV/NVFP4/DFlash2 tuning and the native
Inkling engine) is validated **only on NVIDIA GPUs** — specifically the prebuilt archive
targets SM86 (RTX 3060 12 GB reference system: i5-12400, 16 GB single-channel DDR4).
Other NVIDIA generations need a source build (`-DGGML_CUDA_ARCHITECTURES=<sm>`); performance
there is not claimed by the measurements in this repository.

Minimums for the validated profiles: 12 GiB VRAM, 16 GB system RAM, NVIDIA driver 580+
(CUDA 13.3 prebuilt). Less RAM still loads smaller contexts, but host-backed KV at
512K capacity needs ~3 GiB of history RAM at 512K (6 GiB at 1M) on top of pinned experts.

See [models](models.md) for per-model configurations and [installation](installation.md)
for platform notes.
