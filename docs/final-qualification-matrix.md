# Final qualification matrix (consolidated tree @ release/betelgeuse-512k-final)

Status key: PASS = executed and verified here; PARTIAL = executed with
documented limitation; UNTESTED = not executed in this environment.

| Area | Case | Result |
| --- | --- | --- |
| Streaming tool calls | SSE deltas assemble to id/name/complete JSON args; finish=tool_calls | PASS |
| Agentic loop (mock HTTP client) | read_file → edit_file → verify → final; fixture actually modified | PASS |
| Agentic via OpenCode client | opencode run reads note.txt via tool, answers correctly | PASS |
| tool_choice=none | no tool calls emitted | PASS |
| Inkling DSpark | bel-server --spec-type draft-dspark responds | PASS (smoke) |
| Inkling cache-ram (no DSpark) | turn2 cached_tokens=44 | PASS |
| Inkling DSpark + cache-ram combined | not run as combined config | UNTESTED |
| Inkling image input | red/blue PNGs distinguished (thinking off) | PASS |
| Text after image | not run | UNTESTED |
| Thinking-off multi-turn (Qwen4) | turn2 cached 2855/2874 via snapshot restore | PASS |
| Regeneration | retained 2820; greedy text differs from turn1 at near-tie (replay batching numerics, see q3.17 addendum) | PARTIAL |
| Sequence isolation | np=1 host-store gate; sequential slot reuse tested via divergent prompts | PARTIAL |
| Cancellation/disconnect | client disconnect mid-stream; server healthy, next request OK | PASS |
| Snapshot alloc failure | exception → no snapshot → clear fallback (code path; not fault-injected) | PARTIAL |
| Snapshot after spec decode | divergent turn2 restored at 8192, draft accepts continue | PASS |
| Older divergent suffix | edit at 1000 in 20000-token prompt → full re-ingest, coherent | PASS |
| Verifier greedy parity | ordinary = serial = batched = adaptive at widths 1/4/8, prose + code prompts | PASS |
| Verifier rejection paths | partial acceptance exercised (24/27, 24/48); repeated-rejection prompt coherent | PASS |
| Stochastic spec | temp 0.8 smoke coherent; distribution-level equivalence not established - batched stays opt-in | PARTIAL |
| Adaptive decode @8K host | serial/adaptive 27 tok/s (all drafts accepted - serial verification over host KV is gather-bound ~260 ms/round); batched 98 tok/s same trajectory. Not expert-cache related (2048 cache also 26) | PASS (diagnosed) |
| Hot-cache sizing | @8K populated: hot16 batched 98 tok/s, hot64 137, hot128 140 (ordinary 28/51.8); 64 MiB recommended at 512K (+48 MiB vs 439 MiB headroom) | PASS |
| MXFP4 loader warning | ftype-guess switch lacked MXFP4 case; mapped silently, warning gone | PASS |
| 512K short session | first prefill 1300 serial / 545 batched tok/s (cold capture), steady gen equal to 16K; state-error spam fixed via io-support gate | PASS |
| Q2 matched reproduction | B host-off spec 105.5 (hist 104.65), ord 62.5 (62.59); C NVFP4 spec 91.6 (92.15), ord 58.8 (58.93); AL identical (4.548/3.917) | PASS |
| 512K init fixes | pin budget from tile geometry; tile_rows capped 131328 (frees ~440 MiB); moe-cache 1024 at 512K; 40K-token prefill at 512K ctx = 1507 tok/s blended | PASS |
| Legacy prefill reproduction | 2252 tok/s @15841 tokens (historical 2303 @16384, Q2.2C config) | PASS (within protocol tolerance) |
| DFlash2 batched coding | 148.6 tok/s (historical peak 151.48), trajectory = ordinary | PASS |
| ngram-mod coding | 126.2 tok/s vs ordinary 59.5, trajectory = ordinary | PASS |
| DFlash2 + ngram-mod combined | works via impl priority (ngram first, DFlash2 fills misses): 141 tok/s coding, trajectory = ordinary; batched verifier stays pure-type gated | PASS |
| Packaging | install tree runs from /tmp with env -i via $ORIGIN/../lib RUNPATH; bel-inkling2 usage OK | PASS |
| Windows packaging/runtime | unavailable in this environment | UNTESTED |
| SM70 compile | impossible on CUDA 13.3 (nvcc rejects compute_70); SM75 compile passes | UNTESTED (toolchain) |
| AVX-512 execution | no such CPU here; dispatch verified to skip correctly | UNTESTED (hardware) |
| Populated 128K/256K/512K | user manual qualification via tests/release-qualification/manual_512k.py | UNTESTED (by instruction) |

Memory: snapshot ring adds up to 253 MiB host RAM/slot (4 x 63.1 MiB;
`BEL_RECR_SNAP_RING`/`BEL_RECR_SNAP_EVERY` configurable; ring=2 +
every=32768 caps at ~126 MiB). Ledger updated in
docs/betelgeuse-512k.md.

Generated-token budget this round: ~700. No populated context above
53248 tokens ingested. canonical-31.patch untouched; PR #7 excluded.
