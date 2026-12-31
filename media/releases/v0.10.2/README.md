# Pi / NemoChonk capture

[Video](https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.2/demo.mp4) | [Thumbnail](https://github.com/Betelgeuse-AI/Betelgeuse/releases/download/v0.10.2/thumbnail.png) (release attachments, not Git binaries).

Styled reconstruction of the warm Pi 1.11.0 print-mode request on Linux, not a screen recording. Prompt typing is staged. The response uses the original monotonic SSE timestamps at 1x; quiet synthetic mechanical key and mouse sounds are generated locally. Pi icon from [pi.dev](https://pi.dev/logo-auto.svg). The star and matrix texture are from this repository.

The local RCO SHA and hardware are in the [guide](../../../docs/guides/nemochonk.md). In one exclusive 14 GiB/no-swap scope with both GPU locks held, start this server and run `python3 media/releases/v0.10.2/record.py` from the same scope after health is ready:

```sh
bel-server -m ~/Models/NemoChonk-Nano-95B-A7B-RCO-IQ2_XXS-local.gguf --nemo-profile short -c 4096 --host 127.0.0.1 --port 18437 -a nemochonk -t 6 --reasoning-budget 0 --no-webui
```

GPU/host caches 8960/10240 MiB, 32 MiB RAM KV, F16, ubatch 16, ordinary greedy. The loopback recorder uses an isolated Pi config, no tools, a system instruction for an iterative example starting at 0 and 1, and the exact public question. It sets low reasoning, 1600 max output, seed 42 and no prompt cache. `cold.json` and `stream.json` are raw local captures; recording again replaces them. The OpenAI stream can coalesce tokens, so no timestamp is invented for absent deltas. Counts use `predicted_n`, including the final usage event. TTFT 2.440 s, 66 tokens in 3.654 s including prefill, 53.53 tok/s from first to last, 54.63 peak over 16 output intervals. The extracted Rust compiled and printed 0 through 89.

Run `python3 media/releases/v0.10.2/render.py` with Python, Pillow, NumPy, librsvg, Fontconfig, Noto Sans, JetBrainsMono Nerd Font Mono and FFmpeg with libx264/AAC. The recorder is needed only to capture a new run. Validate with `ffmpeg -v error -xerror -i media/releases/v0.10.2/demo.mp4 -f null -`.
