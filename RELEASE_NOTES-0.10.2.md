# Betelgeuse v0.10.2 - Linux CUDA SM86

NemoChonk Nano 95B-A7B now has native `auto`, `short`, `long` and `native` profiles in bel-server and bel-cli. The launcher recognizes `nemochonk`, offers it as selection 6, and accepts local GGUF files. No private launcher, draft model or tuning variables are required.

Use [the guide](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/docs/guides/nemochonk.md) for installation, model preparation, memory controls, OpenAI clients and Pi. Download `install.sh` from this release and run `sh install.sh --version 0.10.2`. Add `~/.local/opt/betelgeuse/bin` to PATH. Requires Linux x86-64, SM86, NVIDIA driver 580+ and local NVMe. No model weights included. Existing Windows downloads remain with earlier releases.

On a 12 GB RTX 3060 and 16 GB single-channel DDR4, the locally calibrated 28.14 GB RCO IQ2_XXS model averaged 54.69 tok/s on four warm 160-ID ordinary workloads. The first cold structured request decoded at 29.01 tok/s. These are [N48 results](https://github.com/Betelgeuse-AI/Betelgeuse/blob/main/research/nemochonk/N48.md), not GSQ certification or matched upstream comparisons. The Pi demo is a separate real-time warm recording: 66 output tokens, 2.440 s TTFT, 53.53 tok/s mean, 54.63 rolling peak.

Continuum reached 32,768 populated positions at 38.28 tok/s. All four 64-ID replays matched. Retrieval at 4K/8K/16K/32K was 3/0/1/3 out of three respectively. 64K and 128K remain unvalidated. Native MXFP4 has a separate, smaller expert budget. No speculative decoding by default.

_Written with Astra_
