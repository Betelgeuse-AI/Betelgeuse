<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · MOTOR DE INFERENCIA LOCAL</sub></p>

<p align="center"><b>Más contexto. Menos hardware. Rendimiento extra.</b><br>
Inferencia local de alto rendimiento en el hardware que ya tienes.</p>

<p align="center">
  <a href="#models">Modelos</a> · <a href="#install">Instalación</a> · <a href="#performance">Rendimiento</a> · <a href="#hardware">Hardware</a> · <a href="#api">API</a> · <a href="#documentation">Documentación</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <b>Español</b> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

Betelgeuse es un motor de inferencia C++ basado en llama.cpp, ajustado para exprimir rendimiento real y contexto muy largo de GPUs de consumo. Ejecuta modelos GGUF Qwen4 con caché KV NVFP4 en host (BasinKV) hasta 512K de contexto en una tarjeta de 12 GB, y Inkling 2 Mini de forma nativa desde su checkpoint safetensors original — sin conversión ni cuantización adicional de pesos objetivo.

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Recomendado: **UD-IQ4_XS** de [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (shards de 20,5 GB + 11,5 GB), redactado por [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (nuestro draft DFlash2 MXFP4, 212 MB). También funcionan los builds GSQ-RCO IQ3_XXS. Validado en RTX 3060 12 GB + 16 GB de RAM: perfil corto más rápido (legacy, caché de expertos 4096 MiB) y perfil BasinKV 512K (caché 2560 MiB, KV caliente 64 MiB). La KV residente en GPU a 512K+ no cabe en 12 GB: usa KV NVFP4 en host.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Tamaños, configuraciones y comandos](models.md#qwen4-35b-a3b-gguf) · [Manual 512K](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (safetensors nativo)</summary>

El checkpoint original de precisión mixta ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) se ejecuta de forma nativa: se preserva el enrutado original y se evalúan todos los expertos enrutados. Sidecars opcionales de aceleración: [oráculo de enrutado](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [proyección latente MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (experimental), [drafter DSpark de bajo bit](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Motor nativo solo Linux CUDA SM86.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Catálogo de modelos](models.md#inkling-2-mini-native-safetensors) · [Guía del motor](betelgeuse.md)

</details>

<details>
<summary><b>Cualquier modelo GGUF</b></summary>

Archivos locales y repositorios de Hugging Face funcionan directamente: Betelgeuse solo activa su aceleración donde la arquitectura coincide, y nunca descarga sidecars específicos de Inkling para otros modelos:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # passthrough crudo a bel-server
```

No todo modelo upstream de llama.cpp está validado. Ver [modelos admitidos](models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, driver 580+). Sin sudo; los modelos y la configuración viven fuera del directorio de instalación y sobreviven a las actualizaciones.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Fija una versión sustituyendo `latest` por una etiqueta (p. ej. `releases/download/v0.9.0/install.sh`) o pasando `--version 0.9.0`. Después añade el directorio bin al PATH (el instalador imprime la línea exacta para tu shell):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish: `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: paquetes GGUF vía `install.ps1` desde la página de releases (Inkling nativo solo Linux). Compilación desde fuentes: [documentación de build](build.md).

## Running and serving models

```sh
betelgeuse models        # modelos admitidos + estado de instalación
betelgeuse pull <model>  # descargar modelo (+ draft/sidecars)
betelgeuse run <model>   # chat en terminal
betelgeuse serve <model> # servidor compatible OpenAI + dashboard en 127.0.0.1:8080
betelgeuse launch        # selector interactivo (detecta GPU/RAM, autoasigna)
betelgeuse -dev <flags>  # passthrough crudo a bel-server
```

`betelgeuse launch` detecta GPU/VRAM/RAM, presenta primero las configuraciones compatibles (recomendaciones validadas distinguidas de estimaciones) y pregunta Chat o Servidor. Los comandos directos siguen siendo programables; debajo están `bel-server` / `bel-cli` sin cambios.

## Performance

Medido en el sistema de referencia: RTX 3060 12 GB, i5-12400, DDR4 monocanal de 16 GB, decodificación greedy (temperatura 0). Prefill, decodificación ordinaria y throughput especulativo son métricas distintas; las configuraciones están etiquetadas, nunca mezcladas.

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Aspectos destacados de rendimiento Qwen4" width="760"></p>

| Carga | Resultado | Configuración |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 |
| Qwen4 prefill @8K (BasinKV 512K, caliente) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 decodificación ordinaria | 69.1 tok/s | caché legacy 4096 |
| Qwen4 coding DFlash2 por lotes | 195.3 tok/s pico (~190 sostenido) | caché legacy 4096 |
| Qwen4 decodificación BasinKV @8K poblado | 128.9 tok/s | capacidad 512K, caché 2560 MiB |
| Inkling 2 Mini (nativo, oracle) | 48.4 tok/s mediana | suite validada v0.8.0 |

512K es una *capacidad* validada con KV en host BasinKV; la generación poblada está validada hasta 64K (objetivo UD). Tablas completas con procedencia: [Benchmarks](benchmarks.md).

## Dashboard and terminal monitor

Inicia el servidor y abre `/betelgeuse`; `bel-monitor` se conecta a servidores en ejecución para telemetría en vivo sin cargar un segundo modelo.

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Dashboard web de Betelgeuse" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Monitor de terminal de Betelgeuse" width="1100"></p>

<sub>Estas vistas usan telemetría de demostración de las referencias de interfaz; sus valores no son resultados de benchmark.</sub>

## Hardware

| Hardware admitido | Guía |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | [Compatibilidad de hardware](hardware.md) |
| Otros backends de llama.cpp (Vulkan, Metal, SYCL, CPU) | Ruta GGUF genérica; las aceleraciones Betelgeuse para Qwen4/Inkling están validadas solo en NVIDIA (referencia SM86) |

Mínimos validados: 12 GiB de VRAM, 16 GB de RAM, driver 580+. Detalles: [Hardware](hardware.md).

## API

El servidor es compatible con OpenAI y escucha en `127.0.0.1` por defecto.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Escribe una función fibonacci en Rust."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Escribe una función fibonacci en Rust."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Los agentes de código (OpenCode, Continue, etc.) usan la misma base URL. Las capacidades como tool calling dependen del modelo/plantilla; ver la [documentación del servidor](../../tools/server/README.md). Vinculación remota y `--api-key`: [GUI/TUI](gui-tui.md); nunca expongas un servidor sin autenticación más allá de localhost.

## Documentation

- [Instalación y actualizaciones](installation.md)
- [Modelos admitidos](models.md)
- [Qwen4 y BasinKV 512K](betelgeuse-512k.md)
- [Guía del motor Inkling 2 Mini](betelgeuse.md)
- [KV NVFP4 y almacén host](../../tools/qsa-host/README.md)
- [Decodificación especulativa](speculative.md)
- [Compatibilidad de hardware](hardware.md)
- [Benchmarks](benchmarks.md)
- [Compilar desde fuentes](build.md) · [Resolución de problemas](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse se construye sobre [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT); consulta [AUTHORS](../../AUTHORS) y los avisos de terceros en cada archivo de release. Los componentes nativos de Inkling provienen del linaje Strata; su procedencia se conserva en `tools/inkling2/LICENSE.Strata`. Los pesos objetivo siguen sus propias licencias (Qwen, Thinking Machines Lab).

Contribuciones bienvenidas: cambios acotados, sin regresiones en perfiles validados y tests para cambios de CLI/configuración. El código generado por IA está permitido; quien envía es responsable de cada línea (ver [CONTRIBUTING.md](../../CONTRIBUTING.md) y [AGENTS.md](../../AGENTS.md)).

Licencia: MIT — ver [LICENSE](../../LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
