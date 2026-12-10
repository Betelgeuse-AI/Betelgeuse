<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · LOKALNY SILNIK INFERENCJI</sub></p>

<p align="center"><b>Więcej kontekstu. Mniej sprzętu. Dodatkowa wydajność.</b><br>
Wydajna lokalna inferencja na sprzęcie, który już masz.</p>

<p align="center">
  <a href="#models">Modele</a> · <a href="#install">Instalacja</a> · <a href="#performance">Wydajność</a> · <a href="#hardware">Sprzęt</a> · <a href="#api">API</a> · <a href="#documentation">Dokumentacja</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <b>Polski</b></sub></p>

Betelgeuse to silnik inferencji C++ oparty na llama.cpp, dostrojony tak, by wycisnąć realną przepustowość i bardzo długi kontekst z konsumenckich GPU. Uruchamia modele GGUF Qwen4 z hostowanym cache KV NVFP4 (BasinKV) do 512K kontekstu na karcie 12 GB oraz Inkling 2 Mini natywnie z oryginalnego checkpointu safetensors — bez konwersji i bez dodatkowej kwantyzacji wag docelowych.

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Zalecane: **UD-IQ4_XS** z [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (shardy 20,5 GB + 11,5 GB), draftowany przez [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (nasz draft DFlash2 MXFP4, 212 MB). Działają też buildy GSQ-RCO IQ3_XXS. Zweryfikowano na RTX 3060 12 GB + 16 GB RAM: najszybszy profil krótkokontekstowy (legacy, cache ekspertów 4096 MiB) oraz profil BasinKV 512K (cache 2560 MiB, hot KV 64 MiB). KV rezydentne na GPU przy 512K+ nie mieści się w 12 GB — używaj hostowanego KV NVFP4.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Rozmiary, konfiguracje i polecenia startowe](models.md#qwen4-35b-a3b-gguf) · [Instrukcja 512K](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (natywne safetensors)</summary>

Oryginalny checkpoint o mieszanej precyzji ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) działa natywnie — oryginalne routowanie zachowane, wszyscy routowani eksperci oceniani. Opcjonalne sidecary przyspieszenia: [oracle routingu](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [projekcja latentna MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (eksperymentalna), [drafter DSpark low-bit](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Silnik natywny tylko Linux CUDA SM86.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Katalog modeli](models.md#inkling-2-mini-native-safetensors) · [Przewodnik silnika](betelgeuse.md)

</details>

<details>
<summary><b>Dowolny model GGUF</b></summary>

Pliki lokalne i repozytoria Hugging Face działają bezpośrednio — Betelgeuse włącza swoje przyspieszenie tylko tam, gdzie architektura pasuje, i nigdy nie pobiera sidecarów specyficznych dla Inkling dla innych modeli:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # surowy passthrough do bel-server
```

Nie każdy model upstream llama.cpp jest zweryfikowany. Zobacz [wspierane modele](models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, sterownik 580+). Bez sudo; modele i konfiguracja żyją poza katalogiem instalacyjnym i przetrwają aktualizacje.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Przypnij wersję podmieniając `latest` na tag (np. `releases/download/v0.9.0/install.sh`) lub przekazując `--version 0.9.0`. Następnie dodaj katalog bin do PATH (instalator wypisuje dokładną linię dla Twojej powłoki):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish: `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: pakiety GGUF przez `install.ps1` ze strony wydań (natywny Inkling tylko Linux). Build ze źródeł: [dokumentacja buildu](build.md).

## Running and serving models

```sh
betelgeuse models        # wspierane modele + status instalacji
betelgeuse pull <model>  # pobierz model (+ draft/sidecary)
betelgeuse run <model>   # czat w terminalu
betelgeuse serve <model> # serwer zgodny z OpenAI + dashboard na 127.0.0.1:8080
betelgeuse launch        # interaktywny wybór (wykrywa GPU/RAM, autoalokacja)
betelgeuse -dev <flags>  # surowy passthrough do bel-server
```

`betelgeuse launch` wykrywa GPU/VRAM/RAM, najpierw pokazuje kompatybilne konfiguracje (zalecenia zweryfikowane odróżnione od szacunkowych) i pyta Czat lub Serwer. Bezpośrednie polecenia nadal nadają się do skryptów; pod spodem bez zmian `bel-server` / `bel-cli`.

## Performance

Zmierzono na systemie referencyjnym — RTX 3060 12 GB, i5-12400, 16 GB DDR4 jednokanałowy — dekodowanie zachłanne (temperatura 0). Prefill, zwykłe dekodowanie i przepustowość spekulacyjna to różne wielkości; konfiguracje są oznaczone, nigdy mieszane.

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Najważniejsze wyniki wydajności Qwen4" width="760"></p>

| Obciążenie | Wynik | Konfiguracja |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 |
| Qwen4 prefill @8K (BasinKV 512K, ciepły) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 zwykłe dekodowanie | 69.1 tok/s | cache legacy 4096 |
| Qwen4 coding DFlash2 wsadowy | 195.3 tok/s szczyt (~190 trwale) | cache legacy 4096 |
| Qwen4 dekodowanie BasinKV @8K zapełnione | 128.9 tok/s | pojemność 512K, cache 2560 MiB |
| Inkling 2 Mini (natywny, oracle) | 48.4 tok/s mediana | zweryfikowany zestaw v0.8.0 |

512K to zweryfikowana *pojemność* z hostowanym KV BasinKV; generowanie przy zapełnieniu zweryfikowano do 64K (cel UD). Pełne tabele z pochodzeniem: [Benchmarki](benchmarks.md).

## Dashboard and terminal monitor

Uruchom serwer i otwórz `/betelgeuse`; `bel-monitor` podłącza się do działających serwerów w celu telemetrii na żywo bez ładowania drugiego modelu.

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Dashboard web Betelgeuse" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Monitor terminala Betelgeuse" width="1100"></p>

<sub>Te podglądy używają telemetrii demonstracyjnej z referencji interfejsu; ich wartości nie są wynikami benchmarków.</sub>

## Hardware

| Wspierany sprzęt | Przewodnik |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | [Zgodność sprzętu](hardware.md) |
| Inne backendy llama.cpp (Vulkan, Metal, SYCL, CPU) | Generyczna ścieżka GGUF; przyspieszenia Betelgeuse dla Qwen4/Inkling zweryfikowane tylko na NVIDIA (referencja SM86) |

Zweryfikowane minima: 12 GiB VRAM, 16 GB RAM, sterownik 580+. Szczegóły: [Sprzęt](hardware.md).

## API

Serwer jest zgodny z OpenAI i domyślnie nasłuchuje tylko na `127.0.0.1`.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Napisz funkcję fibonacci w Rust."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Napisz funkcję fibonacci w Rust."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Agenci kodujący (OpenCode, Continue itd.) używają tego samego base URL. Możliwości takie jak tool calling zależą od modelu/szablonu — zobacz [dokumentację serwera](../../tools/server/README.md). Zdalne bindowanie i `--api-key`: [GUI/TUI](gui-tui.md); nigdy nie wystawiaj serwera bez uwierzytelniania poza localhost.

## Documentation

- [Instalacja i aktualizacje](installation.md)
- [Wspierane modele](models.md)
- [Qwen4 i BasinKV 512K](betelgeuse-512k.md)
- [Przewodnik silnika Inkling 2 Mini](betelgeuse.md)
- [KV NVFP4 i store hosta](../../tools/qsa-host/README.md)
- [Dekodowanie spekulacyjne](speculative.md)
- [Zgodność sprzętu](hardware.md)
- [Benchmarki](benchmarks.md)
- [Budowanie ze źródeł](build.md) · [Rozwiązywanie problemów](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse zbudowano na [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — zobacz [AUTHORS](../../AUTHORS) oraz noty stron trzecich w każdym archiwum wydania. Natywne komponenty Inkling pochodzą z linii Strata; pochodzenie zachowano w `tools/inkling2/LICENSE.Strata`. Wagi docelowe podlegają własnym licencjom (Qwen, Thinking Machines Lab).

Wkłady mile widziane: zmiany ograniczone zakresem, bez regresji zweryfikowanych profili, testy dla zmian CLI/konfiguracji. Kod generowany przez AI jest dozwolony; zgłaszający odpowiada za każdą linię (zobacz [CONTRIBUTING.md](../../CONTRIBUTING.md) i [AGENTS.md](../../AGENTS.md)).

Licencja: MIT — zobacz [LICENSE](../../LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
