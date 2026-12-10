# QSA host row store

This SM86 research path connects the native Qwen4 QSA selector and KV writes to a bounded `qsa_host::store`. Opt in with `--kv-host-mib N` (history RAM budget, 1 to 8192 MiB; legacy env `BEL_QSA_HOST_MIB`) and size the independent GPU block cache with `--kv-hot-mib N` (1 to 512 MiB, default 96; legacy env `BEL_QSA_HOT_MIB`). Set both `BEL_QSA_NVME_PATH` and `BEL_QSA_NVME_MIB` to place history that does not fit in RAM on an O_DIRECT file under the given directory. RAM remains the first history tier. `BEL_QSA_HOST_UVA=1` enables mapped host memory; explicit DMA is the default. The path requires CUDA0, flash attention, Q4_0 K/V, one KV stream, and the native Qwen4 256-wide, two-head KV layout. Use `--prefill-min-tokens 32768` (legacy env `BEL_PREFILL_MIN_TOKENS`) so the server stays in its initial ubatch phase; the store write batch is bounded by `n_ubatch`.

Select `-ctk nvfp4 -ctv nvfp4` for the public NVFP4 KV format (host-backed, auto-sized `--kv-host-mib` when unset); the legacy `BEL_QSA_KV_FORMAT` env (`q4_0` default or `nvfp4`, with `-ctk/-ctv q4_0`) remains supported for compatibility. Both are 576 bytes per cell for this geometry. NVFP4 matches the vLLM Qwen4 QSA KV writer (pinned vLLM `5787df724`): E2M1 packed values, one E4M3 scale per 16 values (`clamp(amax/6, 2^-9, 448)`), `[128 packed | 16 scale]` bytes per 256-wide head row, K and V separate, scale byte `0x7f` for infinite/NaN groups, no global scale. Selected tiles dequantize to F16 on SM86 before flash attention. The indexer cache stays `q4_0` internally in both modes. See [betelgeuse-512k.md](../../docs/betelgeuse-512k.md) for launch profiles and the 512K memory ledger.

The store keeps quantized rows byte for byte and gathers selected physical rows into the native Q4 attention path, preserving its arithmetic. The native selector, incomplete pools, raw historical index keys, and GDN recurrent state remain in their existing owners. Sequence removal waits for asynchronous leases, writes dirty rows back exactly, and invalidates directory generations. Full-sequence metadata-only copy is supported. Context shift and sequence state save/restore are rejected before mutation because host-backed history cannot be serialized by the current state format. The disk tier uses aligned direct I/O and a bounded RAM history cache; its temporary backing file is created under `BEL_QSA_NVME_PATH` and unlinked while open.

Use one owner thread. A tile has one consumer stream. Enqueue all uses before destroying the tile; the store waits for the recorded consumer event before any mutation or reuse. The tile keeps its allocations alive if the store owner is released first. Pageable history and explicit DMA are the default design. Mapped history requires explicit UVA mode and a pin budget that covers both history and staging. The allocator does not silently fall back.

BasinKV reference `f5262a7d978e392f50db947af8769dd1ac7e10c1`, Apache-2.0. The coalesced one-warp-per-row mapping is adapted from `qsa_pack_from_hot_kernel` in `src/oasiskv/qsa_sglang_cuda.py` (Zellige and BasinKV contributors); this version gathers exact raw rows instead of converting their storage format. See `LICENSE.BasinKV`. The host directory, generation checks, leases, byte-preserving writeback, and pinned limits are implemented here, not ported from an external engine backend.

Run the forced-small-cache tests (CUDA toolkit in `PATH`):

```sh
mkdir -p build
ccache nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -c tools/qsa-host/qsa-host-store.cu -o build/qsa-host-store.o
ccache nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -c tools/qsa-host/test-qsa-host-store.cu -o build/test-qsa-host-store.o
ccache nvcc -arch=sm_86 build/qsa-host-store.o build/test-qsa-host-store.o -o build/test-qsa-host-store
build/test-qsa-host-store
compute-sanitizer --tool memcheck --error-exitcode 99 build/test-qsa-host-store
```

The NVFP4 quantizer/dequantizer test (CUDA vs CPU vs independent reference) builds the same way:

```sh
ccache nvcc -std=c++17 -O3 -arch=sm_86 -Itools/qsa-host -Iggml/include -c tools/qsa-host/test-qsa-nvfp4.cu -o build/test-qsa-nvfp4.o
nvcc -arch=sm_86 build/qsa-host-store.o build/test-qsa-nvfp4.o -o build/test-qsa-nvfp4
build/test-qsa-nvfp4
```

For a forced NVMe overflow run, give the store a directory on the target filesystem:

```sh
mkdir -p build/qsa-nvme
BEL_QSA_HOST_MIB=4 BEL_QSA_HOT_MIB=16 BEL_QSA_NVME_PATH="$PWD/build/qsa-nvme" BEL_QSA_NVME_MIB=128 build/bin/bel-server -m "$HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00001-of-00002.gguf" --ple "$HOME/Models/Qwen4-35B-A3B-GGUF/Qwen4-35B-A3B-UD-IQ4_XS-00002-of-00002.gguf" -c 16384 -b 256 -ub 256 -np 1 -ngl 99 -fa on -ctk q4_0 -ctv q4_0 -kvu --load-mode none --lazy-mode on --cache-ram 0 --no-warmup --fit off
```

The workspace ledger, fixture results, serving measurements, and limits are in [q3.4-nvme-backing.md](../../research/qwen4/q3.4-nvme-backing.md). The final 512K consolidation, measured qualification and remaining limits are in [q3.5-512k-release.md](../../research/qwen4/q3.5-512k-release.md).
