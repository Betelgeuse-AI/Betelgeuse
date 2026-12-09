# Release integration manifest (remote sync + community PRs)

Consolidated local branch `release/betelgeuse-512k-final` in
`~/Betelgeuse`. Remote `origin/main` @ `163208c24` merged first
(3 commits: PR #16 publish-workflow fix, merge `e727481bf`).
PR #7 explicitly excluded (left open, untouched); its older expert
pager branch was not introduced - the tree's existing expert pager
(from Q3.3, archival ref `qwen4-q3-3-expert-pager`) is unchanged.

| PR | Head SHA | Integration | Adaptations | Tests (this machine) | Ready to merge |
| --- | --- | --- | --- | --- | --- |
| #17 AVX-512 VNNI oracle | `e323292c8` | merge `928c60b8c` | none | bel-inkling2 builds; dispatch selects AVX2-VNNI256 here (no AVX-512 on i5-12400), generations correct | yes |
| #18 Native GEMM SM70+ | `6042fc1e8` | merge `3281178cc` | none; sm_70 compile impossible on installed CUDA 13.3 (nvcc rejects compute_70), sm_75 build of llama-ink2 passes | yes (SM75 compile; SM70 needs CUDA 12.x CI) |
| #19 CPU affinity | `6be745d1c` | merge `4caa45265` | none | bel-inkling2 under `taskset -c 0-3` runs, workers clamped to mask | yes |
| #20 cache-ram w/o DSpark | `65e3c1433` | merge `25dfcfad0` | none (auto-merged with local server changes) | bel-server Inkling turn2 `cached_tokens=44` without DSpark | yes |
| #21 Early vision init | `922b5bd30` | merge `f6badef1c` | none | bel-server Inkling image chat OK (with #22) | yes (with #22) |
| #22 Inkling image input | `793589786` | merge `05d130963` | auto-merge with #20 verified by tests | red/blue PNG distinguished via bel-server data-URL | yes (with #21) |
| #23 AVX2 INT8 oracle | `0f6478ba7` | merge `db36091b5` | conflict in Impl flags resolved keeping both AVX512-VNNI and AVX2 dispatch | builds; dispatch order AVX512 -> AVX-VNNI -> AVX2 -> scalar | yes |
| #24 Telemetry/monitor | `059400053` (3 commits) | merge `7293f70c7` | UI ported from deleted tools/ui tree to ui/apps/chat (routes/icons/imports); dead-tree copies dropped | telemetry endpoint serves recent_requests (4 entries after 4 requests); svelte-check clean for monitor files (11 pre-existing demo-lib errors remain); vite build passes. Contributor pytest suite: harness preset server failed to start in this environment (503 on tinyllama preset); endpoint validated directly instead | yes, with pytest note |
| #25 VMM drain before graphs | `7c9993214` | merge `30fadd46e` | none | bel-inkling2 prefill->decode transition clean ("cached VMM 0 MiB") | yes |

Remote commits integrated independently of PRs #17-#25: `163208c24`
(PR #16 merge), `707d279b8`, `6103537e5` - publish workflow only.

Contributor authorship preserved via merge commits (original PR
commits retained verbatim in history). Excluded: PR #7 and commit
`03610f329c` - not fetched into the release branch, PR left open.

Cross-platform status: runtime-tested only on Linux / RTX 3060
(SM86) / i5-12400 (AVX-VNNI, no AVX-512). Compile-tested: SM75
(llama-ink2), SM86 (full). Not tested here: Windows builds,
SM70/SM90+ binaries, AVX-512 execution, HIP. Those need CI or
respective hardware before release notes claim them.
