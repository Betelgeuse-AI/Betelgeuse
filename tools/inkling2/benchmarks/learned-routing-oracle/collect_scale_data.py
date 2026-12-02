#!/usr/bin/env python3
"""Incremental dataset builder for Phase II.2 oracle scaling (sealed_test, train_50k, train_100k, train_250k)."""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import signal
import subprocess
import time
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parents[3]
MODEL = str(Path(os.environ.get("BETELGEUSE_MODEL_DIR", Path.home() / "Models")) / "Inkling-2-Mini")
SERVER = str(REPO / "build/bin/bel-server")
OUT_ROOT = Path(os.environ.get("BETELGEUSE_DATA_DIR", Path.home() / "fluxaeros-data")) / "phase2_oracle_data"

SEALED_TEST_PROMPTS = [
    ("seal_prog_arena_alloc", "prog",
     "Write a C++20 thread-local slab and bump-pointer arena allocator supporting arbitrary alignment up to 64 bytes, "
     "resettable mark/rewind checkpoints, ASan manual poisoning hooks, and fallback oversized mmap blocks."),
    ("seal_prog_raft_log", "prog",
     "Implement Raft log replication and safety checks in Go: AppendEntries RPC consistency check, prevLogIndex/Term "
     "conflict fast-backup optimization, commitIndex advancement only for current-term entries, and unit tests."),
    ("seal_prog_wasm_vm", "prog",
     "Design a minimal stack-based WebAssembly bytecode interpreter in Rust supporting i32/i64 arithmetic, structured "
     "block/loop/br_if control flow labels, linear memory load/store bounds checks, and host function imports."),
    ("seal_prog_cuda_gemv", "prog",
     "Write and analyze a CUDA warp-cooperative FP16 matrix-vector multiplication kernel for M=4096, K=2304 using "
     "128-bit vectorized __ldg loads, __shfl_down_sync reduction, and shared-memory multi-row tiling."),
    ("seal_prog_py_orm", "prog",
     "Implement a lightweight Python sqlite3 query builder and unit-of-work identity map using dataclasses and "
     "parameterized SQL generation, preventing N+1 queries with batched IN prefetching and optimistic locking."),
    ("seal_prog_bpf_trace", "prog",
     "Explain how to build a Linux eBPF kprobe and ringbuf latency histogram tracer for NVMe block I/O completions "
     "using libbpf CO-RE BTF relocations, per-CPU arrays, and userspace log2 bucket rendering."),
    ("seal_reas_eigen_markov", "reas",
     "Consider an irreducible ergodic 3-state transition matrix P = [[0.7, 0.2, 0.1], [0.3, 0.4, 0.3], [0.2, 0.3, 0.5]]. "
     "Compute the exact stationary distribution pi, eigenvalues via the characteristic polynomial, spectral gap, and mixing bound."),
    ("seal_reas_network_flow", "reas",
     "Analyze the max-flow min-cut theorem and Dinic's blocking flow algorithm on unit-capacity bipartite and general "
     "networks. Prove the O(E sqrt(V)) time bound for unit networks and construct a tight worst-case layered graph."),
    ("seal_reas_kalman_filter", "reas",
     "Derive the discrete-time linear Kalman filter predict and update equations from minimum mean-square error "
     "(MMSE) Gaussian conditioning, showing the Joseph-form covariance update and why it preserves positive semidefiniteness."),
    ("seal_reas_cache_coherence", "reas",
     "Trace subtle memory-ordering litmus tests (SB store-buffering and IRIW) under TSO x86-64 versus ARMv8 relaxed "
     "models, explaining store buffers, invalidation queues, acquire-release pairs, and seq_cst fence costs."),
    ("seal_prose_jet_turbine", "prose",
     "Write a detailed engineering article on high-bypass turbofan single-crystal nickel superalloy turbine blades, "
     "covering directional solidification, thermal barrier yttria-stabilized zirconia coatings, and film-cooling holes."),
    ("seal_prose_cryptography_hist", "prose",
     "Write an expository history tracing public-key cryptography from Diffie-Hellman modular exponentiation and RSA "
     "trapdoor permutations to elliptic-curve scalar multiplication and modern lattice-based post-quantum KEMs."),
    ("seal_prose_botany_vascular", "prose",
     "Explain the cohesion-tension mechanism of xylem water transport in tall conifers, cavitation embolism repair, "
     "bordered pit torus-margo valve safety margins, and Munch pressure-flow phloem sucrose translocation."),
    ("seal_prose_maritime_fiction", "prose",
     "Write a descriptive short story set aboard a 1920s North Atlantic cable-repair steamer grappling for a faulted "
     "gutta-percha telegraph line in heavy fog, highlighting galvanometer mirror readings and deck winch tension."),
    ("seal_struct_graphql", "prog",
     "Design a GraphQL SDL schema, Relay cursor-connection pagination types, DataLoader batching resolver pattern, "
     "and query complexity cost analyzer in TypeScript for a multi-tenant observability metrics backend."),
    ("seal_reas_bug_triage", "reas",
     "You are reviewing a C++ lock-free MPMC bounded ring buffer that passes 10M single-core tests but corrupts "
     "occasionally on 8 cores when wrapping past UINT32_MAX. Diagnose sequence-number ABA, signed overflow, and acquire/release bugs."),
]


def build_diverse_prompt_pool() -> list[tuple[str, str, str]]:
    """Build >750 distinct diverse prompts covering prog, reas, prose, and structured tasks."""
    prompts: list[tuple[str, str, str]] = []

    langs = ["C++20", "Rust", "Python 3.12", "Go", "C11", "TypeScript", "CUDA C++"]
    sys_tasks = [
        ("lock-free skip list", "probabilistic tower levels, atomic CAS next pointers, and epoch-based reclamation"),
        ("incremental garbage collector", "tri-color marking, write barriers, remembered sets, and pause-time pacing"),
        ("LSM-tree storage engine", "memtable skiplist, SSTable bloom filters, leveled compaction, and WAL recovery"),
        ("io_uring async file copier", "submission/completion ring batching, fixed registered buffers, and bounded inflight depth"),
        ("HTTP/2 HPACK header codec", "static/dynamic tables, canonical Huffman coding, and integer prefix encoding"),
        ("work-stealing deque", "Chase-Lev circular array resize, bottom push/pop, and concurrent top steal ordering"),
        ("B-link tree concurrent index", "high-key sibling pointers, latch crabbing without deadlock, and page splits"),
        ("consistent hashing ring", "virtual nodes, bounded-load balancing, minimal key movement on node churn, and O(log N) lookup"),
        ("zero-copy protobuf decoder", "varint zigzag decoding, packed repeated fields, and string_view wire slicing"),
        ("rate-limiting token bucket shard", "atomic compare-exchange refill timestamps, burst caps, and multi-tenant hash partitioning"),
        ("JIT x86-64 expression compiler", "mmap W^X buffer management, register allocation, and recursive AST lowering"),
        ("SIMD JSON structural indexer", "64-byte AVX2 quote/escape carryless prefix XOR, bracket depth, and tape emission"),
        ("adaptive radix tree (ART)", "Node4/Node16/Node48/Node256 layouts, path compression prefixes, and SIMD child lookup"),
        ("QUIC congestion controller", "CUBIC/BBR pacing gain windows, packet-loss epoch tracking, and ACK-delay filtering"),
        ("columnar RLE+bitpack encoder", "dictionary encoding, SIMD bit-unpacking kernels, and null-bitmap predicate pushdown"),
        ("DAG build task executor", "topological Kahn scheduling, content-addressed cache keys, and critical-path worker priority"),
        ("time-series Gorilla compressor", "delta-of-delta timestamps and XOR leading/trailing zero floating-point bit packing"),
        ("roaring bitmap container set", "array vs bitset vs run-length containers, fast SIMD intersection, and cardinality queries"),
        ("arena-backed regex Thompson NFA", "epsilon-closure bitsets, UTF-8 byte ranges, and linear O(N*M) match guarantee"),
        ("disjoint-set union with rollback", "union by size without path compression, undo stack, and offline dynamic connectivity"),
        ("heavy-hitter Count-Min sketch", "pairwise-independent hashes, conservative update, and Zipfian error bounds"),
        ("segmented Sieve of Eratosthenes", "L1-cache-sized wheel factorization bitsets and prime gap histogram output"),
        ("LZ77 sliding-window compressor", "3-byte hash chains, lazy matching heuristics, and literal/length-distance token stream"),
        ("merkle-patricia authenticated trie", "compact hex-nibble encoding, cryptographic inclusion proofs, and root hash updates"),
        ("event-loop timer wheel", "hierarchical millisecond/second/minute wheels, O(1) cancelation handles, and drift compensation"),
        ("double-buffered triple-ring IPC", "cache-line padded indices, eventfd wakeup coalescing, and shared-memory checksums"),
        ("A* heuristic grid pathfinder", "octile/Euclidean tie-breaking, binary-heap open set, and jump-point pruning"),
        ("suffix automaton string matcher", "endpos equivalence classes, suffix links, and distinct-substring counting"),
        ("treap implicit sequence array", "randomized priorities, split/merge range reversal, and lazy propagation tags"),
        ("QR eigenvalue Wilkinson shift", "Householder tridiagonalization, implicit bulge chasing, and deflation criteria"),
    ]
    for i, (topic, detail) in enumerate(sys_tasks):
        for j in range(3):
            lang = langs[(i * 3 + j) % len(langs)]
            variant = [
                f"Implement a production-quality {topic} in {lang} supporting {detail}. Provide complete code and edge-case tests.",
                f"Design and optimize a memory-efficient {topic} in {lang} focusing on {detail}, cache locality, and error handling.",
                f"Write a step-by-step code walkthrough and benchmark harness in {lang} for a {topic} featuring {detail}.",
            ][j]
            prompts.append((f"prog_{i:02d}_{j}", "prog", variant))

    reas_topics = [
        ("Bayesian hierarchical inference", "conjugate Beta-Binomial priors, empirical Bayes shrinkage, and credible intervals"),
        ("Martingale stopping time problem", "optional stopping theorem verification, boundedness check, and expected hitting time"),
        ("Distributed 2PC vs 3PC consensus", "coordinator crash failure modes, uncertain states, and recovery protocol invariants"),
        ("Linear programming duality", "primal-dual complementary slackness, shadow prices, and sensitivity to RHS perturbation"),
        ("Convex conjugate and Fenchel duality", "subgradient calculus, Moreau envelope smoothing, and proximal operator derivation"),
        ("Asymmetric auction game theory", "Bayes-Nash equilibrium bidding functions, revenue equivalence test, and reserve price"),
        ("Graph chromatic polynomial & Brook's theorem", "deletion-contraction recurrence, greedy coloring order, and odd-cycle obstruction"),
        ("Floating-point IEEE-754 cancellation", "Kahan summation error analysis, Sterbenz lemma proof, and compensated dot product"),
        ("Queueing theory M/G/1 Pollaczek-Khinchin", "residual service time paradox, busy period distribution, and tail-latency scaling"),
        ("Elliptic-curve Pollard rho attack", "distinguished points parallelization, cycle detection memory tradeoff, and expected steps"),
        ("Zero-knowledge Schnorr sigma protocol", "completeness, special soundness extractor, and honest-verifier simulator construction"),
        ("Optimal control LQR Riccati equation", "Bellman backward recursion, feedback gain convergence, and stability proof"),
        ("Randomized Quicksort high-probability tail", "Chernoff bound on recursion depth and expected comparison exact constant 2n ln n"),
        ("Bloomier filter & minimal perfect hashing", "peeling 2-XOR hypergraphs, rank-select compact tables, and false-positive zero guarantee"),
        ("Relational database MVCC snapshot isolation", "write-skew anomaly example, serializable SSI si-read locks, and rw-antidependency cycles"),
        ("Information theory Huffman vs arithmetic", "Kraft inequality, entropy rate excess bound, and finite-precision range renormalization"),
        ("Cache-oblivious matrix transpose & FFT", "recursive Z-order partitioning, Tall-Cache assumption, and I/O complexity Q(N; M, B)"),
        ("Byzantine PBFT quorum intersection", "N >= 3f + 1 proof, view-change prepared certificate preservation, and safety vs liveness"),
        ("Spectral clustering & Cheeger inequality", "normalized graph Laplacian Fiedler vector, conductance cut bound, and k-way relaxation"),
        ("Transformer KV-cache quantization math", "per-head outlier variance, Hadamard Walsh rotation invariance, and dot-product MSE bound"),
        ("CUDA occupancy & warp stall debugging", "scoreboard long-latency barriers, register pressure spilling, and L2 hit-rate diagnosis"),
        ("C++ strict aliasing & lifetime provenance", "std::launder necessity, char* byte access, union active member rules, and TBAA"),
        ("Rust Pin, Unpin, and self-referential futures", "poll state machine soundness, stack pinning invariants, and drop guarantee"),
        ("Network TCP BBR vs CUBIC unfairness", "standing queue bottleneck, BtlBw/RTprop probing phase, and shallow-buffer packet loss"),
        ("Error-correcting Reed-Solomon codes", "GF(2^8) generator polynomials, syndrome Berlekamp-Massey decoding, and erasure capacity"),
    ]
    for i, (topic, detail) in enumerate(reas_topics):
        for j in range(3):
            style = [
                f"Derive rigorously from first principles {topic}, addressing {detail}. Show every algebraic or logical step.",
                f"Analyze a concrete counterexample and proof concerning {topic}, specifically covering {detail}.",
                f"Compare theoretical limits against practical engineering tradeoffs in {topic}: {detail}.",
            ][j]
            prompts.append((f"reas_{i:02d}_{j}", "reas", style))

    prose_topics = [
        ("deep ocean hydrothermal vent geochemistry", "serpentinization, chimney mineral zoning, and iron-sulfur prebiotic catalysis"),
        ("medieval European cathedral ribbed vaults", "pointed arch thrust lines, flying buttress geometry, and limestone mortar carbonation"),
        ("history of mechanical celestial globes", "epicyclic brass gear trains, Antikythera lunar anomaly pin-in-slot, and astrolabe stereographic projection"),
        ("lithium-ion solid-state electrolyte ceramics", "garnet LLZO cubic phase stabilization, dendrite grain-boundary penetration, and stack pressure"),
        ("acoustic design of concert shoebox halls", "early lateral reflections, bass ratio warmth, diffuser quadratic residue wells, and air absorption"),
        ("migratory bird magnetoreception biophysics", "cryptochrome radical-pair spin coherence, magnetite beak receptors, and geomagnetic inclination"),
        ("ancient Roman hydraulic pozzolana concrete", "volcanic ash alumino-silicate reactions, seawater tobermorite crystal self-healing, and harbor caissons"),
        ("extreme ultraviolet semiconductor lithography", "tin-droplet CO2 laser plasma, Bragg Mo/Si multilayer mirrors, and stochastic shot noise"),
        ("stratospheric sudden warming dynamics", "planetary Rossby wave breaking, polar vortex displacement, and zonal wind reversal"),
        ("silk-road oasis karez irrigation engineering", "subterranean gravity aqueduct gradients, mother-well aquifers, and evaporation minimization"),
        ("microbiology of sourdough & spontaneous ales", "lactic acid bacteria vs wild Brettanomyces synergy, maltose transport, and ester formation"),
        ("early 20th-century transatlantic radio direction finding", "Bellini-Tosi crossed loops, nighttime ionospheric skip polarization error, and coastal beacons"),
        ("ice-core paleoclimatology deuterium isotopes", "Vostok bubble gas-age offset, firn densification lock-in, and millennial Dansgaard-Oeschger events"),
        ("watchmaking overcoil hairspring isochronism", "Breguet terminal curve geometry, poise errors across vertical positions, and thermal elasticity"),
        ("Japanese joinery sashimono without nails", "kanawa-tsugi keyed scarf joints, cedar seasonal humidity expansion, and plane-shaved surface polish"),
        ("bioluminescence in mesopelagic siphonophores", "coelenterazine luciferin oxidation, counter-illumination camouflage, and red-shifted lures"),
        ("steelmaking Bessemer vs basic oxygen furnace", "silicon/phosphorus slag chemistry, supersonic oxygen lance decarburization, and ladle metallurgy"),
        ("photographic Daguerreotype & wet collodion", "silver-halide mercury-vapor amalgamation, potassium cyanide fixing, and spectral blue sensitivity"),
        ("glacial geomorphology & esker sedimentation", "subglacial pressurized R-channel tunnels, varved lacustrine clays, and isostatic rebound"),
        ("typography Punchcutting and hot-metal Linotype", "steel counterpunches, brass matrix justification wedges, and optical ink-trap scaling"),
        ("alpine glacier mountaineering weather story", "barometric trough arrival, crampon front-pointing on water ice, and bivouac stove windscreens"),
        ("night-shift substation relay engineer story", "SF6 breaker telemetry, transformer Buchholz gas alarm, and cold dawn restoration"),
        ("botanical illustrator expedition diary", "pressing alpine gentians in blotter paper, pigment mulling, and altitude barometer sketches"),
        ("railway signal-box interlocking vignette", "mechanical lever frame tappets, track-circuit relay drops, and winter fog detonators"),
        ("observatory dome astronomer logbook", "sidereal worm-gear backlash, liquid-nitrogen CCD dark frames, and seeing-disk scintillation"),
    ]
    for i, (topic, detail) in enumerate(prose_topics):
        for j in range(3):
            style = [
                f"Write a rich technical essay on {topic}, examining {detail} with concrete physical mechanisms.",
                f"Compose an engaging narrative explainer exploring {topic}, weaving in {detail}.",
                f"Write a concise encyclopedic entry and historical perspective on {topic}, highlighting {detail}.",
            ][j]
            prompts.append((f"prose_{i:02d}_{j}", "prose", style))

    struct_topics = [
        ("Kubernetes Admission Webhook validating PodSecurity", "OpenAPI v3 schema, JSONPatch mutations, and fail-closed timeout budget"),
        ("PostgreSQL logical replication WAL schema migration", "pgoutput slot lifecycle, dual-write trigger backfill, and cutover verification SQL"),
        ("LLVM IR optimization pass test suite", "mem2reg phi insertion, loop-invariant code motion, and FileCheck assertions"),
        ("GLSL PBR deferred lighting shader", "Cook-Torrance GGX NDF, Smith geometry masking, and octahedral normal G-buffer packing"),
        ("Terraform multi-region VPC transit peering", "CIDR non-overlapping allocation, BGP ASN routing policy, and state lock lifecycle"),
        ("Ansible hardened sshd & nftables baseline", "ed25519 host keys, rate-limited synproxy rules, and idempotent handler checks"),
        ("RISC-V RV64GC trap handler & Sv39 page table", "CSR stvec/scause dispatch, 3-level SATP walk, and sfence.vma TLB flush"),
        ("WebGPU compute particle SPH fluid sim", "spatial hash grid sort, Poly6 density kernel, and indirect draw buffer"),
        ("Prometheus PromQL SLO burn-rate alerting YAML", "multi-window error budget burn rates, recording rules, and alertmanager inhibition"),
        ("gRPC bidirectional streaming flow control", "HTTP/2 BDP window updates, backpressure cancellation, and deadline propagation"),
        ("PyTorch custom C++ Triton-style fused layernorm", "Welford online mean-variance pass, vectorized loads, and backward dx/dgamma"),
        ("DuckDB vectorized hash join execution trace", "perfect hash probe, radix partitioning, and late materialization row IDs"),
    ]
    for i, (topic, detail) in enumerate(struct_topics):
        for j in range(2):
            style = (f"Produce detailed technical specifications, configurations, and working code snippets for {topic} "
                     f"covering {detail}.") if j == 0 else (
                     f"Identify subtle failure modes and edge cases in {topic} involving {detail}, and write fixes.")
            prompts.append((f"struct_{i:02d}_{j}", "prog", style))

    # Add debugging & refactoring tasks to enrich instruction-following variety
    debug_topics = [
        "Python multiprocessing shared_memory ResourceTracker premature unlink bug on fork/spawn",
        "CUDA async stream memory use-after-free when cudaFree runs before stream callback completes",
        "Go goroutine leak on unbuffered channel select without context.Done() cancellation",
        "C POSIX fork() inside multithreaded process deadlocking on glibc malloc arena mutex",
        "Linux O_DIRECT misaligned buffer EINVAL across 4KiB vs 512B physical block sectors",
        "Rust async MutexGuard held across await point causing Send bound compile error and executor deadlock",
        "SQLite WAL checkpoint starvation under long-running read snapshot transactions",
        "HTTP/1.1 Keep-Alive proxy request smuggling via conflicting Content-Length and Transfer-Encoding",
        "JavaScript V8 hidden class megamorphic transition deoptimization in hot polymorphic loop",
        "DNS resolver cache poisoning via predictable source port and birthday-paradox TXID collisions",
        "ZFS ARC vs Linux page-cache double caching memory pressure on NVMe mirror pools",
        "Btrfs copy-on-write fragmentation under random 4K database writes and nodatacow tradeoffs",
    ]
    for i, dt in enumerate(debug_topics):
        prompts.append((f"dbg_{i:02d}_0", "reas", f"Diagnose the root cause, minimal reproduction, and robust production fix for: {dt}."))
        prompts.append((f"dbg_{i:02d}_1", "prog", f"Write a complete regression test and patched implementation demonstrating the bug and fix for: {dt}."))

    # Deterministic seeded shuffle across categories so incremental prefixes (155 -> 350 -> 900) remain balanced!
    def sort_key(item: tuple[str, str, str]) -> str:
        return hashlib.sha256(item[0].encode()).hexdigest()

    prompts.sort(key=sort_key)
    return prompts


def collect_split(split_name: str, prompts: list[tuple[str, str, str]], max_tokens: int, port: int, req_id_base: int) -> None:
    out_dir = OUT_ROOT / split_name
    out_dir.mkdir(parents=True, exist_ok=True)
    bin_path = out_dir / "oracle_traj.bin"
    if bin_path.exists():
        bin_path.unlink()

    env = os.environ.copy()
    env["INK2_GPU_FETCH"] = "1"
    env["INK2_ORACLE_DUMP_DIR"] = str(out_dir)

    log_f = open(out_dir / "server.log", "w")
    proc = subprocess.Popen(
        [SERVER, "-m", MODEL, "-c", "32768", "-t", "5", "--host", "127.0.0.1", "--port", str(port)],
        env=env, stdout=log_f, stderr=subprocess.STDOUT, start_new_session=True,
    )
    meta = []
    try:
        for _ in range(180):
            try:
                if urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=2).status == 200:
                    break
            except Exception:
                time.sleep(0.5)
        else:
            raise RuntimeError(f"{split_name} server failed to start")

        offset = 0
        for idx, (name, domain, txt) in enumerate(prompts):
            body = json.dumps({
                "prompt": txt,
                "max_tokens": max_tokens,
                "temperature": 0.0,
                "top_k": 0,
                "top_p": 1.0,
                "min_p": 0.0,
                "ignore_eos": True,
                "cache_prompt": False,
                "stream": False,
            }).encode()
            req = urllib.request.Request(
                f"http://127.0.0.1:{port}/v1/completions",
                data=body,
                headers={"Content-Type": "application/json"},
            )
            with urllib.request.urlopen(req, timeout=300) as resp:
                d = json.load(resp)
            tm = d["timings"]
            recs = tm["predicted_n"] - 1
            meta.append({
                "req_id": req_id_base + idx,
                "name": name,
                "domain": domain,
                "prompt_n": tm["prompt_n"],
                "predicted_n": tm["predicted_n"],
                "records": recs,
                "record_start": offset,
                "predicted_per_second": tm["predicted_per_second"],
            })
            offset += recs
            if (idx + 1) % 10 == 0 or idx + 1 == len(prompts) or split_name == "sealed_test":
                print(f"[{split_name}] {idx+1:3d}/{len(prompts)} {name:22s} ({domain:5s}) dec={tm['predicted_per_second']:5.2f} tok/s total_recs={offset}", flush=True)
        (out_dir / "meta.json").write_text(json.dumps(meta, indent=2))
        print(f"[{split_name}] DONE total records={offset}, file_bytes={bin_path.stat().st_size}", flush=True)
    finally:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
        log_f.close()


def build_250k_prompt_pool() -> list[tuple[str, str, str]]:
    """Build 400+ diverse unseen prompts for --phase 250k (disjoint from pool[:288] and sealed_test)."""
    prompts: list[tuple[str, str, str]] = []

    prog_domains = [
        ("C++23", "coroutine task scheduler with symmetric transfer and cancellation token"),
        ("Rust", "Wait-free single-producer single-consumer bounded ring buffer with CachePadded atomics"),
        ("Go", "distributed consistent-hash KV cache with singleflight request coalescing and TTL heap"),
        ("Python 3.12", "async connection pool with health probes, exponential backoff, and circuit breaker"),
        ("C11", "buddy memory allocator managing a 64 MiB static slab with order-bitmaps and block coalescing"),
        ("TypeScript", "incremental reactive signal graph evaluator with topological dirty-flag propagation"),
        ("CUDA C++", "warp-level radix-4 prefix sum scan and fused softmax kernel with online max tracking"),
        ("Zig", "comptime-verified binary packet serializer/deserializer with endianness conversion and fuzz target"),
        ("SQL / PostgreSQL", "window-function sessionization, gap-and-island detection, and range-partitioned indexing"),
        ("Rust", "B+Tree page manager with slotted pages, prefix key truncation, and CRC32C checksums"),
        ("C++20", "constexpr static reflection JSON serializer using template NTTP strings and concepts"),
        ("Go", "sliding-log distributed rate limiter backed by Redis Lua atomic script and local fallback"),
        ("Python 3.12", "Bytecode compiler and stack VM for a tiny typed arithmetic + closures language"),
        ("CUDA C++", "batched transposed matrix-matrix multiply tiled into bank-conflict-free shared memory"),
        ("C11", "epoll reactor HTTP/1.1 static file server with sendfile zero-copy and slowloris timeout"),
        ("TypeScript", "Myers diff algorithm producing compact unified hunks with line-context folding"),
        ("Rust", "lock-free hazard-pointer reclamation manager with thread-local retired lists and scan"),
        ("C++20", "SIMD CSV parser detecting delimiters, quoted newlines, and RFC-4180 escaped quotes"),
        ("Go", "merkle-tree state sync protocol exchanging sparse subtree digests over gRPC streams"),
        ("Python 3.12", "probabilistic HyperLogLog++ cardinality estimator with sparse-to-dense promotion"),
        ("C++20", "custom STL-compatible PMR monotonic and pool allocator with alignment statistics"),
        ("Rust", "Thompson sampling multi-armed bandit contextual router with online diagonal ridge updates"),
        ("CUDA C++", "persistent megakernel work-stealing queue using atomicAdd grid-wide work indices"),
        ("C11", "LZ4 block compressor and bounds-checked decompressor with 64K hash table"),
        ("TypeScript", "WebWorker actor RPC multiplexor using Transferable ArrayBuffers and typed schemas"),
        ("Go", "write-ahead log segmented append engine with mmap index and torn-write CRC truncation"),
        ("Rust", "Aho-Corasick multi-pattern automaton with failure links and streaming callback matches"),
        ("C++20", "SWAR 64-bit UTF-8 validator rejecting overlong encodings and surrogate codepoints"),
        ("Python 3.12", "topological build graph runner supporting dynamic dependencies and dry-run dot export"),
        ("CUDA C++", "sparse CSR matrix-vector multiplication using vector-warp per-row hybrid load balance"),
        ("C11", "slab object cache inspired by Bonwick magazine layer for fixed 128-byte descriptors"),
        ("Rust", "Ed25519 signature batch verifier wrapper with constant-time scalar checks and test vectors"),
        ("Go", "SWIM gossip cluster membership detector with suspicion timers and piggybacked state"),
        ("TypeScript", "CRDT RGA replicated list supporting concurrent offline edits and tombstone GC"),
        ("C++20", "branchless Eytzinger binary search layout with software prefetch hints for large arrays"),
    ]
    for i, (lang, feat) in enumerate(prog_domains):
        for j, tmpl in enumerate([
            f"Write clean, idiomatic {lang} code implementing a {feat}. Include edge-case validation and inline unit tests.",
            f"Architect and benchmark a high-throughput {lang} implementation of {feat}, minimizing allocations and cache misses.",
            f"Provide a production-ready {lang} module for {feat}, explaining invariants, failure recovery, and complexity.",
        ]):
            prompts.append((f"p250_prog_{i:02d}_{j}", "prog", tmpl))

    reas_domains = [
        ("Markov chain mixing times and Cheeger conductance bounds", "lazy random walks on expander graphs"),
        ("Martingale concentration via Azuma-Hoeffding and Freedman inequalities", "variance-aware tail bounds"),
        ("Fixed-point theorems of Banach, Brouwer, and Kakutani", "existence of Nash equilibria in finite games"),
        ("Shannon source coding, Renyi entropy, and channel capacity", "strong typicality and Fano inequality"),
        ("Convex optimization KKT conditions and Slater qualification", "strong duality failure without interiority"),
        ("Semidefinite relaxation of Max-Cut (Goemans-Williamson)", "random hyperplane rounding 0.878 ratio"),
        ("Fourier analysis on Boolean functions (BLR linearity test)", "Parseval identity and noise stability"),
        ("Probabilistic method Lovasz Local Lemma and alteration", "k-SAT satisfiability threshold bounds"),
        ("Kalman-Bucy filter and Riccati differential equation stability", "observability Gramian conditions"),
        ("Online learning Multiplicative Weights Update and Follow-The-Regularized-Leader", "O(sqrt(T log N)) regret bound"),
        ("VC dimension, Rademacher complexity, and Sauer-Shelah lemma", "uniform convergence generalization gap"),
        ("Perron-Frobenius theorem for positive and irreducible matrices", "spectral radius and eigenvector positivity"),
        ("Miller-Rabin primality test and Carmichael number witnesses", "quadratic residues modulo composite n"),
        ("Zero-sum two-player minimax theorem and Yao principle", "lower bounds for randomized comparison sorting"),
        ("Turing reductions, Cook-Levin witness structure, and Savitch PSPACE", "nondeterministic space squaring"),
        ("Skip-graph and Chord DHT routing hop bounds O(log N)", "finger-table stabilization under churn"),
        ("Raft vs Multi-Paxos vs EPaxos commit latency analysis", "non-conflicting fast-path quorums"),
        ("Spectre-v1/v2 microarchitectural side channels", "speculative transient execution and retpoline mitigations"),
        ("DRAM rowhammer physics and TRR target-row refresh bypass", "charge leakage across adjacent wordlines"),
        ("PCIe Gen4/Gen5 TLP credit flow control and relaxed ordering", "DMA completion fence latency"),
        ("IEEE-754 subnormal handling, FTZ/DAZ hardware modes, and ULP bounds", "mixed-precision summation stability"),
        ("Transformer RoPE rotary embedding relative distance decay", "NTK-aware vs YaRN frequency scaling"),
        ("FlashAttention-2 online softmax rescaling and SRAM tiling", "exact backward gradient without saving P"),
        ("Muon / Shampoo matrix orthogonalization preconditioning", "Newton-Schulz spectral norm stabilization"),
        ("Speculative decoding rejection sampling and lossless distribution", "draft-target KL acceptance rate"),
        ("B+Tree latch coupling vs optimistic lock coupling (OLC)", "version counter retry loops"),
        ("Vector clock vs Hybrid Logical Clock (HLC) causality tracking", "bounded clock skew uncertainty windows"),
        ("Bayesian Kalman smoother RTS backward recursion", "conditional independence of future observations"),
        ("Stochastic differential equations Ito's lemma and geometric Brownian motion", "quadratic variation term"),
        ("Euler-Lagrange variational mechanics and Noether symmetry invariants", "cyclic coordinate momentum conservation"),
        ("Navier-Stokes boundary layer Prandtl approximation and Reynolds scaling", "Blasius similarity solution"),
        ("Thermodynamic Carnot cycle, Clausius inequality, and exergy destruction", "irreversible heat transfer entropy"),
        ("Quantum harmonic oscillator ladder operators and coherent states", "minimum uncertainty Heisenberg saturation"),
        ("Electrostatic Green's function method of images", "grounded conducting sphere potential"),
        ("Linear feedback shift registers (LFSR) and primitive polynomials over GF(2)", "maximal period 2^n - 1 sequences"),
    ]
    for i, (topic, angle) in enumerate(reas_domains):
        for j, tmpl in enumerate([
            f"Work out a complete step-by-step mathematical proof and worked example for {topic}, emphasizing {angle}.",
            f"Compare common pitfalls, boundary cases, and asymptotic tightness in {topic} around {angle}.",
            f"Solve a concrete challenging problem illustrating {topic} and {angle}, checking every assumption carefully.",
        ]):
            prompts.append((f"p250_reas_{i:02d}_{j}", "reas", tmpl))

    prose_domains = [
        ("Victorian submarine telegraph cables", "gutta-percha insulation, Thomson mirror galvanometer, and duplex bridge balancing"),
        ("Renaissance Florentine dome architecture", "Brunelleschi herringbone brickwork, oak tension chains, and ox-hoist gearing"),
        ("Abyssal brine pool ecosystems", "halocline density stratification, chemosynthetic mussels, and anoxic preservation"),
        ("19th-century mechanical tide-predicting machines", "Lord Kelvin harmonic pulleys, wire summators, and brass crank gears"),
        ("Boreal peatland carbon hydrology", "Sphagnum cation exchange, water-table feedback, and permafrost thaw slumps"),
        ("Acoustic physics of brass horn flare geometry", "Webster horn equation, acoustic impedance matching, and bell radiation"),
        ("Glassmaking of Venetian cristallo", "Barilla plant ash fluxing, manganese decolorization, and annealing lehrs"),
        ("Mycorrhizal fungal nutrient networks", "hyphal phosphorus transport, carbon-for-mineral exchange, and forest understory"),
        ("Celestial navigation with marine chronometers", "Harrison H4 grass-hopper escapement, bimetallic balance, and lunar distances"),
        ("Metallurgy of Japanese tamahagane folding", "tatara magnetite sand reduction, differential clay quenching, and martensite"),
        ("Atmospheric electricity and sprite discharges", "mesospheric breakdown, runaway electrons, and Schumann resonances"),
        ("Ancient Andean quipu textile accounting", "base-10 knot tiers, cotton vs camelid ply twisting, and archival preservation"),
        ("Thermodynamics of geothermal binary-cycle plants", "isobutane organic Rankine loop, silica scaling, and dry cooling towers"),
        ("High-altitude Andean tuber freeze-drying (chuno)", "nocturnal radiative frost, diurnal insolation, and cellular membrane rupture"),
        ("18th-century canal aqueduct and lock engineering", "puddle-clay lining, miter gates, and summit reservoir feeders"),
        ("Physics of violin varnish and spruce plate tapping", "Chladni nodal patterns, cross-grain stiffness, and bridge hill resonance"),
        ("Antarctic katabatic wind drainage", "radiative cooling over polar plateau, Coriolis deflection, and coastal polynyas"),
        ("History of the Jacquard punched-card loom", "spring-loaded needles, pattern chains, and inspiration for analytical engines"),
        ("Karst limestone cave speleothem formation", "carbonic acid dissolution, CO2 degassing calcite precipitation, and drip rate"),
        ("Optical physics of Fresnel lighthouse lenses", "dioptric central rings, catadioptric prisms, and clockwork mercury floats"),
        ("Medieval Icelandic turf-house insulation", "klombruhnaus peat blocks, driftwood roof framing, and hearth draft geometry"),
        ("Oceanic thermohaline overturning circulation", "North Atlantic deep-water brine rejection, cabbeling, and abyssal mixing"),
        ("Early aviation wind-tunnel balances", "Prandtl Eiffel return circuits, smoke-rake streamlines, and wire drag tare"),
        ("Chemistry of indigo vat dye reduction", "leuco-indigo alkaline solubility, anaerobic fermentation, and air oxidation"),
        ("Desalination reverse-osmosis energy recovery", "isobaric pressure exchangers, polyamide thin-film membranes, and brine staging"),
        ("Short story: winter lighthouse keeper troubleshooting", "brass clockwork weight, freezing foghorn compressor, and kerosene lamp wick"),
        ("Short story: night hydrographic survey launch", "echo-sounder paper stylus, lead-line checks, and tidal current rips"),
        ("Short story: subterranean pumped-storage cavern inspection", "Penstock strain gauges, wicket-gate servos, and echoing concrete shafts"),
        ("Short story: alpine weather station instrument swap", "heated cup anemometer, rime-ice chiseling, and radiosonde balloon launch"),
        ("Short story: archival restoration of fire-damaged parchment", "vellum humidification chambers, iron-gall ink fluorescence, and spine sewing"),
    ]
    for i, (topic, angle) in enumerate(prose_domains):
        for j, tmpl in enumerate([
            f"Write an authoritative, vivid long-form article on {topic}, examining {angle} in technical and historical depth.",
            f"Draft a richly detailed narrative and explanatory piece centered on {topic}, weaving in {angle}.",
            f"Explain the science, craft, and practical constraints behind {topic}, focusing closely on {angle}.",
        ]):
            prompts.append((f"p250_prose_{i:02d}_{j}", "prose", tmpl))

    sys_struct_domains = [
        ("eBPF XDP DDoS SYN-proxy packet filter", "SYN-cookie hashing, per-CPU map stats, and XDP_TX checksum rewrite"),
        ("Linux cgroup v2 memory.high throttling controller", "PSI pressure stall triggers, psi pollfds, and reclaim backoff"),
        ("NVMe-oF TCP PDU framing and digest offload", "header/data digest CRC32C, R2T capsule sequencing, and io_uring sockets"),
        ("SQLite B-tree vacuum and freelist trunk compaction", "overflow page traversal, schema rewrite lock, and atomic rollback journal"),
        ("LLVM tablegen instruction selection pattern", "DAGISel multi-output nodes, register class predicates, and commuting rules"),
        ("Kubernetes CSI snapshotter sidecar state machine", "VolumeSnapshotContent binding, finalizer cleanup, and idempotent retries"),
        ("Envoy WASM HTTP filter ABI lifecycle", "shared_data concurrency, async HTTP callouts, and trailer buffer mutation"),
        ("Prometheus TSDB head block WAL & mmap chunking", "XOR timestamp-value series encoding, checkpointing, and tombstone series"),
        ("WireGuard Noise_IKpsk2 handshake state machine", "Curve25519 ephemeral DH, cookie reply DoS mitigation, and nonce window"),
        ("DNSSEC NSEC3 authenticated denial-of-existence", "iterated SHA-1 salt hashing, closest encloser proof, and zone walking mitigation"),
        ("OpenTelemetry OTLP gRPC batch exporter", "ring queue backpressure, exponential retry jitter, and gzip compression"),
        ("ClickHouse MergeTree part compaction strategy", "granule primary index sparse lookup, vertical merge, and mark files"),
        ("Git packfile delta chains and multi-pack-index", "OFSDELTA varint offsets, sliding-window Rabin fingerprints, and bitmap reachability"),
        ("ELF dynamic linker PLT/GOT lazy binding", "DT_HASH/DT_GNU_HASH symbol resolution, RELRO read-only hardening, and IFUNC"),
        ("Wayland compositor DMA-BUF zero-copy scanout", "explicit sync timeline fences, DRM atomic modesetting, and damage regions"),
        ("Iceberg table snapshot isolation & manifest lists", "optimistic manifest commit retries, partition evolution, and orphan file expiry"),
        ("Temporal workflow deterministic replay engine", "history event matching, timer firing order, and side-effect memoization"),
        ("systemd socket activation and sd_notify watchdog", "FD_CLOEXEC descriptor passing, LISTEN_FDS env contract, and hang recovery"),
        ("TLS 1.3 0-RTT early data anti-replay cache", "PSKs, strike registers with single-use tickets, and max_early_data_size"),
        ("Zstandard FSE finite-state entropy decoder", "accuracy-log state tables, bit-stream backwards reading, and repeat offsets"),
        ("Ceph CRUSH straw2 replica placement", "hierarchical failure-domain buckets, tunable weights, and uniform remap stability"),
        ("DuckDB ART + zone-map parquet predicate pushdown", "row-group min/max pruning, dictionary page skipping, and late rowid gather"),
        ("QEMU virtio-blk vring descriptor chains", "indirect descriptors, event_idx interrupt suppression, and aio flush barriers"),
        ("Redis RESP3 push-notification pub/sub parser", "incremental state machine over TCP splits, verbatim strings, and attribute maps"),
        ("BPF verifier abstract state & scalar min/max bounds", "tnum known/unknown bit tracking, register spill slots, and 32-bit sign extend"),
    ]
    for i, (topic, detail) in enumerate(sys_struct_domains):
        for j, tmpl in enumerate([
            f"Specify the protocol/architecture, data structures, and concrete implementation details for {topic} ({detail}).",
            f"Trace subtle concurrency, corruption, or performance bugs in {topic} involving {detail}, and design concrete fixes.",
        ]):
            prompts.append((f"p250_struct_{i:02d}_{j}", "prog", tmpl))

    # Total = 35*3 + 35*3 + 30*3 + 25*2 = 105 + 105 + 90 + 50 = 350 prompts? Let's add 50 more diverse debug/math/architecture prompts -> 400!
    extra_misc = [
        ("reas", "Derive the backpropagation gradients through RMSNorm, SwiGLU, and multi-head RoPE attention cleanly."),
        ("prog", "Implement a vectorized C++ AVX2 quantized int8xint8 dot-product microkernel (VNNI vs maddubs fallback) with alignment tails."),
        ("prog", "Write a Python numpy/scipy simulation of decayed-LFU vs Belady OPT cache replacement under Markovian workloads."),
        ("reas", "Analyze why asynchronous PCIe DMA contention degrades host DRAM bandwidth when CPU threads thrash L3 caches."),
        ("prose", "Write a clear engineering retrospective explaining speculative prefetching, false positives, and tail-latency tradeoffs."),
    ]
    for k in range(10):
        langs_m = ["C", "C++20", "Rust", "Go", "Python", "CUDA", "TypeScript", "Zig", "SQL", "Bash"]
        topics_m = [
            "interval tree overlap stabbing queries",
            "Dinic max-flow with scaling capacity phases",
            "Van Emde Boas integer priority tree",
            "succinct Jacobson rank/select bitvector",
            "persistent functional red-black tree with path copying",
        ]
        for t_idx, tm in enumerate(topics_m):
            prompts.append((f"p250_misc_{k}_{t_idx}", "prog",
                            f"Design and implement {tm} in {langs_m[(k + t_idx) % len(langs_m)]}, including space/time proofs and tests."))
    for i, (dom, txt) in enumerate(extra_misc):
        prompts.append((f"p250_extra_{i}", dom, txt))

    def sort_key(item: tuple[str, str, str]) -> str:
        return hashlib.sha256(item[0].encode()).hexdigest()

    prompts.sort(key=sort_key)
    return prompts


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--phase", choices=["50k", "100k", "250k"], required=True)
    args = ap.parse_args()
    pool = build_diverse_prompt_pool()
    # pool has 288 distinct prompts (pool[:150] -> train_50k, pool[150:288] -> train_100k).
    # pool250 has 405 fresh unseen prompts (385 * 383 = +147,455 records -> 250,823 total)!
    if args.phase == "50k":
        collect_split("sealed_test", SEALED_TEST_PROMPTS, 512, 18810, 0)
        collect_split("train_50k", pool[:150], 256, 18811, 24)
    elif args.phase == "100k":
        collect_split("train_100k", pool[150:288], 384, 18812, 174)
    elif args.phase == "250k":
        pool250 = build_250k_prompt_pool()
        collect_split("train_250k", pool250[:385], 384, 18813, 400)


if __name__ == "__main__":
    main()
