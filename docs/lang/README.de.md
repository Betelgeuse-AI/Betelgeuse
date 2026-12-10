<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · LOKALE INFERENZ-ENGINE</sub></p>

<p align="center"><b>Mehr Kontext. Weniger Hardware. Extra Leistung.</b><br>
Hochleistungs-Inferenz lokal – auf der Hardware, die du schon hast.</p>

<p align="center">
  <a href="#models">Modelle</a> · <a href="#install">Installieren</a> · <a href="#performance">Leistung</a> · <a href="#hardware">Hardware</a> · <a href="#api">API</a> · <a href="#documentation">Dokumentation</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <b>Deutsch</b> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

Betelgeuse ist eine C++-Inferenz-Engine auf Basis von llama.cpp, abgestimmt darauf, echten Durchsatz und sehr langen Kontext aus Consumer-GPUs herauszuholen. Sie betreibt Qwen4-GGUF-Modelle mit host-seitigem NVFP4-KV-Cache (BasinKV) mit bis zu 512K Kontext auf einer 12-GB-Karte und Inkling 2 Mini nativ aus seinem ursprünglichen Safetensors-Checkpoint – ohne Konvertierung und ohne zusätzliche Quantisierung der Zielgewichte.

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Empfohlen: **UD-IQ4_XS** von [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (20,5 GB + 11,5 GB Shards), entworfen von [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (unser DFlash2-MXFP4-Draft, 212 MB). Auch GSQ-RCO-IQ3_XXS läuft. Validiert auf RTX 3060 12 GB + 16 GB RAM: schnellstes Short-Context-Profil (Legacy, Expert-Cache 4096 MiB) und 512K-BasinKV-Profil (Cache 2560 MiB, Hot-KV 64 MiB). GPU-residentes KV bei 512K+ passt nicht in 12 GB – nutze host-seitiges NVFP4-KV.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Größen, Konfigurationen und Startbefehle](models.md#qwen4-35b-a3b-gguf) · [512K-Handbuch](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (natives Safetensors)</summary>

Der ursprüngliche Mixed-Precision-Checkpoint ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) läuft nativ – ursprüngliches Routing bleibt erhalten, alle gerouteten Experten werden ausgewertet. Optionale Beschleunigungs-Sidecars: [Routing-Oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [MLA-Latentprojektion](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (experimentell), [Low-Bit-DSpark-Drafter](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Native Engine nur Linux CUDA SM86.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Modellkatalog](models.md#inkling-2-mini-native-safetensors) · [Engine-Guide](betelgeuse.md)

</details>

<details>
<summary><b>Jedes GGUF-Modell</b></summary>

Lokale Dateien und Hugging-Face-Repositories funktionieren direkt – Betelgeuse aktiviert Beschleunigung nur, wo Architektur und Optionen passen, und lädt niemals Inkling-Sidecars für andere Modelle herunter:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # roher bel-server-Durchgriff
```

Nicht jedes Upstream-llama.cpp-Modell ist validiert. Siehe [unterstützte Modelle](models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, Treiber 580+). Kein Sudo nötig; Modelle und Konfiguration liegen außerhalb des Installationsverzeichnisses und bleiben bei Upgrades erhalten.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Version pinnen: `latest` durch ein Tag ersetzen (z. B. `releases/download/v0.9.0/install.sh`) oder `--version 0.9.0` übergeben. Danach das Bin-Verzeichnis zum PATH hinzufügen (der Installer druckt die exakte Zeile für deine Shell):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish:`fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: GGUF-Pakete über `install.ps1` von der Release-Seite (native Inkling nur Linux). Quellbau: [Aus dem Quellcode bauen](build.md).

## Running and serving models

```sh
betelgeuse models        # unterstützte Modelle + Installationsstatus
betelgeuse pull <model>  # Modell (+ Draft/Sidecars) herunterladen
betelgeuse run <model>   # Terminal-Chat
betelgeuse serve <model> # OpenAI-kompatibler Server + Dashboard auf 127.0.0.1:8080
betelgeuse launch        # interaktive Auswahl (erkennt GPU/RAM, Auto-Allokation)
betelgeuse -dev <flags>  # roher bel-server-Durchgriff
```

`betelgeuse launch` erkennt GPU/VRAM/RAM, zeigt kompatible Konfigurationen zuerst (validierte Empfehlungen getrennt von Schätzungen) und fragt Chat oder Server. Direkte Befehle bleiben skriptbar; darunter liegen weiterhin `bel-server` / `bel-cli`.

## Performance

Gemessen auf dem Referenzsystem – RTX 3060 12 GB, i5-12400, 16 GB Single-Channel-DDR4 – greedy (Temperatur 0). Prefill, gewöhnliches Dekodieren und spekulativer Durchsatz sind verschiedene Größen; Konfigurationen sind beschriftet, nicht vermischt.

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Qwen4-Leistungshighlights" width="760"></p>

| Workload | Ergebnis | Konfiguration |
| --- | ---: | --- |
| Qwen4 Prefill @16K | **2325 tok/s** | Legacy, Phase-Ubatch 4096 |
| Qwen4 Prefill @8K (BasinKV 512K, warm) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 gewöhnliches Dekodieren | 69.1 tok/s | Legacy-Cache 4096 |
| Qwen4 gebündeltes DFlash2-Coding | 195.3 tok/s Spitze (~190 nachhaltig) | Legacy-Cache 4096 |
| Qwen4 BasinKV-Dekodieren @8K belegt | 128.9 tok/s | 512K-Kapazität, Cache 2560 MiB |
| Inkling 2 Mini (nativ, Oracle) | 48.4 tok/s Median | v0.8.0-validierte Suite |

512K ist eine validierte *Kapazität* mit BasinKV-Host-KV; belegte Generierung ist bis 64K validiert (UD-Ziel). Vollständige Tabellen mit Herkunft: [Benchmarks](benchmarks.md).

## Dashboard and terminal monitor

Starte den Server und öffne `/betelgeuse`; `bel-monitor` hängt sich an laufende Server für Live-Telemetrie, ohne ein zweites Modell zu laden.

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse-Web-Dashboard" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Betelgeuse-Terminalmonitor" width="1100"></p>

<sub>Diese Vorschauen nutzen Demo-Telemetrie aus den Interface-Referenzen. Die Werte sind keine Benchmarks.</sub>

## Hardware

| Unterstützte Hardware | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 Serie | [Hardware-Kompatibilität](hardware.md) |
| Andere llama.cpp-Backends (Vulkan, Metal, SYCL, CPU) | Generischer GGUF-Pfad; Betelgeuse-Beschleunigungen für Qwen4/Inkling sind NVIDIA-validiert (SM86-Referenz) |

Validierte Mindestanforderungen: 12 GiB VRAM, 16 GB RAM, Treiber 580+. Details: [Hardware](hardware.md).

## API

Der Server ist OpenAI-kompatibel und bindet standardmäßig nur an `127.0.0.1`.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Schreibe eine Rust-Fibonacci-Funktion."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Schreibe eine Rust-Fibonacci-Funktion."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Coding-Agenten (OpenCode, Continue usw.) nutzen dieselbe Base-URL. Fähigkeiten wie Tool-Calling hängen von Modell/Template ab – siehe [Server-Doku](../../tools/server/README.md). Remote-Bindung und `--api-key`: [GUI/TUI](gui-tui.md); einen Server ohne Authentifizierung niemals über localhost hinaus exponieren.

## Documentation

- [Installation und Upgrades](installation.md)
- [Unterstützte Modelle](models.md)
- [Qwen4 und 512K BasinKV](betelgeuse-512k.md)
- [Inkling-2-Mini-Engine-Guide](betelgeuse.md)
- [NVFP4-KV und Host-Store](../../tools/qsa-host/README.md)
- [Spekulatives Dekodieren](speculative.md)
- [Hardware-Kompatibilität](hardware.md)
- [Benchmarks](benchmarks.md)
- [Aus dem Quellcode bauen](build.md) · [Fehlersuche](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse baut auf [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) auf – siehe [AUTHORS](../../AUTHORS) und die Drittanbieter-Hinweise in jedem Release-Archiv. Native Inkling-Komponenten stammen aus der Strata-Linie; die Herkunft bleibt in `tools/inkling2/LICENSE.Strata` erhalten. Zielmodell-Gewichte unterliegen ihren eigenen Lizenzen (Qwen, Thinking Machines Lab).

Beiträge willkommen: Änderungen klein halten, validierte Profile nicht verschlechtern, Tests für CLI-/Config-Änderungen hinzufügen. KI-generierter Code ist erlaubt; der Einreichende verantwortet jede Zeile (siehe [CONTRIBUTING.md](../../CONTRIBUTING.md) und [AGENTS.md](../../AGENTS.md)).

Lizenz: MIT – siehe [LICENSE](../../LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
