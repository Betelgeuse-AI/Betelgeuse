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
method. Native Inkling reports KV allocation and expert pool capacity. GPU load, temperature, power
and PCIe rates come from a background `nvidia-smi` sample when supported. The live per-expert map
and CPU expert traffic are not exposed by the current engine and remain unavailable.

## Terminal monitor

Run this in another terminal. It connects to the existing server and does not load model weights.

```sh
bel-monitor
```

For a one-shot snapshot:

```sh
bel-monitor --once
```

Betelgeuse servers publish a local endpoint record when they start. The monitor checks these
records and common local ports automatically. Use `--url URL` to select a remote endpoint or a
server that does not publish a record.

On Windows, use the executable in the default user install directory:

```powershell
& "$env:LOCALAPPDATA\Programs\Betelgeuse\bin\bel-monitor.exe"
```

The monitor supports an existing Linux or Windows server. It does not start an inference process.

## Startup-only settings

The speculative method and supported engine overrides are selected at server launch. The GUI/TUI
can save a requested method for the next launch and marks that a restart is required. They do not
restart or interrupt the running server. Only one speculative method may be active.

Telemetry reports only data available from the selected backend. For example, the native Inkling
engine exposes expert pools and ngram-mod counters, while standard GGUF backends may not expose the
same residency or oracle data. Those fields are displayed as unavailable instead of fabricated.
