# Betelgeuse Glimmer on Windows / RTX 4060 Ti (sm_89)

Windows support for the Glimmer engine (Muse Glimmer 1.5 30B FQ4-G256 + DFlash-2),
verified on an RTX 4060 Ti 16GB / 32GB RAM / Windows 11, CUDA 13.3, VS2022.

## Measured (RTX 4060 Ti 16GB, 128K context, agent mode, BasinKV INT8)
- Prefill: ~1,243 tok/s (122,880-token input)
- Generation: 45.9 tok/s (real code), 46.8-50.2 tok/s at 262K context
- Standard --cache-type-k/v flags have no effect on the Glimmer path (internal q4_0 fixed);
  BasinKV host allocation 442 MiB (WHT4) / 858 MiB (INT8)

## Changes
- tools/server/glimmer/CMakeLists.txt: drop Linux requirement, respect CUDA_ARCHITECTURES, MSVC flags
- tools/server/glimmer/glimmer.cu: startup gate accepts SM86/SM89; NOMINMAX; GlobalMemoryStatusEx / _putenv_s on Windows;
  64-bit file size via std::filesystem (Windows stat truncates >2GB GGUF); keep one unpromoted tensor for the transfer ring
- ggml/src/ggml-cuda/ggml-cuda.cu: custom-op dispatch gate accepts Ada Lovelace (sm_89), not only Ampere GA10x
- scripts/glimmer/g03|g04/verify.cuh: guard sys/mman.h, unistd.h, madvise on Windows
- src/CMakeLists.txt: do not pin CUDA_ARCHITECTURES to 86
- Build with BUILD_SHARED_LIBS=OFF (llama_internal_* symbols are not DLL-exported) and AVX2 baseline (no AVX-512)

## Build & run
Prerequisites: VS2022 (C++), CUDA 12.x/13.x, CMake, Git. Then:

    build-windows.bat
    run-glimmer.bat

build-windows.bat clones BasinKV (pinned b57cbb9, core.autocrlf=false), fetches Ninja if missing,
and builds Betelgeuse\build-win89\bin\bel-server.exe for sm_89.
run-glimmer.bat downloads the FQ4-G256 model + DFlash-mix drafter from
Betelgeuse-AI/Muse-Glimmer-1.5-30B-Betelgeuse-GGUF if missing and serves on 127.0.0.1:18080.
