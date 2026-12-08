# QSA host row store

This SM86 research path connects the native Qwen4 QSA selector and KV writes to a bounded `qsa_host::store`. Set `BEL_QSA_HOST_MIB` to opt in and size the full historical KV store (1 to 512 MiB); set `BEL_QSA_HOT_MIB` to size its independent GPU block cache (1 to 512 MiB, default 96). `BEL_QSA_HOST_UVA=1` enables mapped host memory; explicit DMA is the default. The path requires CUDA0, flash attention, Q4_0 K/V, one KV stream, and the native Qwen4 256-wide, two-head KV layout.

The store keeps quantized rows byte for byte and gathers selected physical rows into the native Q4 attention path, preserving its arithmetic. The native selector, incomplete pools, raw historical index keys, and GDN recurrent state remain in their existing owners. Sequence removal waits for asynchronous leases, writes dirty rows back exactly, and invalidates directory generations. Full-sequence metadata-only copy is supported. Context shift and sequence state save/restore are rejected before mutation because host-backed history cannot be serialized by the current state format.

Use one owner thread. A tile has one consumer stream. Enqueue all uses before destroying the tile; the store waits for the recorded consumer event before any mutation or reuse. The tile keeps its allocations alive if the store owner is released first. Pageable history and explicit DMA are the default design. Mapped history requires explicit UVA mode and a pin budget that covers both history and staging. The allocator does not silently fall back.

BasinKV reference `f5262a7d978e392f50db947af8769dd1ac7e10c1`, Apache-2.0. The coalesced one-warp-per-row mapping is adapted from `qsa_pack_from_hot_kernel` in `src/oasiskv/qsa_sglang_cuda.py` (Zellige and BasinKV contributors); this version gathers exact raw rows instead of converting their storage format. See `LICENSE.BasinKV`. The host directory, generation checks, leases, byte-preserving writeback, and pinned limits are implemented here, not ported from an external engine backend.

Run the forced-small-cache tests (CUDA toolkit in `PATH`):

```sh
ccache nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -c tools/qsa-host/qsa-host-store.cu -o /tmp/qsa-host-store.o
ccache nvcc -std=c++17 -O3 -arch=sm_86 -Iggml/include -c tools/qsa-host/test-qsa-host-store.cu -o /tmp/test-qsa-host-store.o
ccache nvcc -arch=sm_86 /tmp/qsa-host-store.o /tmp/test-qsa-host-store.o -o /tmp/test-qsa-host-store
/tmp/test-qsa-host-store
compute-sanitizer --tool memcheck --error-exitcode 99 /tmp/test-qsa-host-store
```
