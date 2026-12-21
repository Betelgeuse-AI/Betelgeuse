# Dashboard and terminal monitor

The dashboard and `bel-monitor` read the same telemetry endpoint from an already running
`bel-server`. Neither starts a model or a background service.

## Web dashboard

Start the server, then open:

```text
http://127.0.0.1:8080/betelgeuse
```

The underlying JSON endpoint is `GET /betelgeuse/telemetry`. The dashboard displays model identity,
prompt and generation counters, context use, live VRAM and system RAM, request state and speculative
method. When the packed Muse Glimmer CUDA backend is active, the endpoint serves lock-free atomic
snapshots so monitoring stays responsive during long prefills without interrupting inference. GPU
load, temperature, power, and PCIe rates come from a background `nvidia-smi` sample when supported.

## Terminal monitor

Run this in another terminal. It connects to the existing server and does not load model weights.

```sh
bel-monitor
```

Common options:

```sh
bel-monitor --once                  # single snapshot and exit
bel-monitor --url http://127.0.0.1:18080
bel-monitor --view 3                # open Engine view directly
bel-monitor --interval 500          # poll interval in ms (>= 250, default 750)
bel-monitor --ansi                  # 16-color ANSI palette fallback
bel-monitor --no-github             # disable optional GitHub tab
```

Views:

1. **Overview**: compact header with model, active profile, phase badge and uptime; context
   occupancy bar (with BasinKV tier for Glimmer); 8-card metric grid (Decode, Prefill, VRAM headroom,
   Host RAM, Acceptance, Commit/round, Proposal/Verify latency, Cache reuse); hardware bars and live
   Glimmer or active request summary.
2. **Serving**: server state, phase, uptime, active/queued counts and slot utilization.
3. **Engine**: active inference profile, draft/adapter name, BasinKV cold tier, ubatch, promoted
   gates, n-gram lookup, cache hit rate, continuation reuses and speculative timing breakdown.
4. **Hardware**: GPU VRAM used/headroom, load, temperature, power, PCIe TX/RX, host RAM and CPU load.
5. **GitHub**: optional, non-blocking view of open Betelgeuse PRs and issues using `gh` (lazy-loaded
   on tab 5, or eagerly with `--github`). Missing authentication, rate limits and network errors
   degrade gracefully without affecting inference monitoring.
6. **Connect**: endpoint URL, connection state, uptime and startup profile selection (`c`/`s`).

Keys: `1-6` views, `Space` pause/resume, `r` refresh, `t` toggle true-color/ANSI theme, `c`/`s`
cycle/save next-launch generic server profile, `/` filter serving view, `?` help, `q` quit.

Betelgeuse servers publish a local endpoint record when they start. The monitor checks these
records and common local ports (`8080`, `18080`, `8081`, `18090`) automatically. Use `--url URL` to
select a remote endpoint or a server that does not publish a record.

The monitor is read-only and handles terminal resizing cleanly. On Windows, use `bel-monitor.exe`
from the user install directory once Windows builds are validated.
