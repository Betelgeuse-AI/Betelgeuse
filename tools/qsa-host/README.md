# Experimental QSA host row store

This SM86 research component stores pre-quantized rows byte for byte. Feed it physical row IDs from the native selector, not logical positions. It owns sequence removal (`seq_rm`) for a native cell range: the operation waits for asynchronous leases, writes dirty blocks back exactly and invalidates directory generations. Sequence copy and state save/restore are not implemented yet, and it does not own index keys. It is not connected to the model or enabled by `bel-server`.

Use one owner thread. A tile has one consumer stream. Enqueue all uses before destroying the tile; the store waits for the recorded consumer event before any mutation or reuse. The tile keeps its allocations alive if the store owner is released first. Pageable history and explicit DMA are the default design. Mapped history requires explicit UVA mode and a pin budget that covers both history and staging. The allocator does not silently fall back.

BasinKV reference `f5262a7d978e392f50db947af8769dd1ac7e10c1`, Apache-2.0. The coalesced one-warp-per-row mapping is adapted from `qsa_pack_from_hot_kernel` in `src/oasiskv/qsa_sglang_cuda.py` (Zellige and BasinKV contributors); this version gathers exact raw rows instead of converting their storage format. See `LICENSE.BasinKV`. The host directory, generation checks, leases, byte-preserving writeback, and pinned limits are implemented here, not ported from an external engine backend.

Run the forced-small-cache tests (CUDA toolkit in `PATH`):

```sh
ccache nvcc -std=c++17 -O3 -arch=sm_86 -c tools/qsa-host/qsa-host-store.cu -o /tmp/qsa-host-store.o
ccache nvcc -std=c++17 -O3 -arch=sm_86 -c tools/qsa-host/test-qsa-host-store.cu -o /tmp/test-qsa-host-store.o
nvcc -arch=sm_86 /tmp/qsa-host-store.o /tmp/test-qsa-host-store.o -o /tmp/test-qsa-host-store
/tmp/test-qsa-host-store
compute-sanitizer --tool memcheck --error-exitcode 99 /tmp/test-qsa-host-store
```
