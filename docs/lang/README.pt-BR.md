<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · MOTOR DE INFERÊNCIA LOCAL</sub></p>

<p align="center"><b>Mais contexto. Menos hardware. Desempenho extra.</b><br>
Inferência local de alto desempenho no hardware que você já tem.</p>

<p align="center">
  <a href="#models">Modelos</a> · <a href="#install">Instalar</a> · <a href="#performance">Desempenho</a> · <a href="#hardware">Hardware</a> · <a href="#api">API</a> · <a href="#documentation">Documentação</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <b>Português</b> · <a href="README.pl.md">Polski</a></sub></p>

O Betelgeuse é um motor de inferência C++ baseado no llama.cpp, ajustado para extrair throughput real e contexto muito longo de GPUs de consumo. Ele roda modelos GGUF Qwen4 com cache KV NVFP4 em host (BasinKV) até 512K de contexto em uma placa de 12 GB, e o Inkling 2 Mini nativamente a partir do seu checkpoint safetensors original — sem conversão e sem quantização adicional dos pesos alvo.

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Recomendado: **UD-IQ4_XS** de [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (shards de 20,5 GB + 11,5 GB), rascunhado pelo [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (nosso draft DFlash2 MXFP4, 212 MB). Builds GSQ-RCO IQ3_XXS também rodam. Validado em RTX 3060 12 GB + 16 GB de RAM: perfil curto mais rápido (legacy, cache de experts 4096 MiB) e perfil BasinKV 512K (cache 2560 MiB, KV quente 64 MiB). KV residente em GPU a 512K+ não cabe em 12 GB — use KV NVFP4 em host.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Tamanhos, configurações e comandos](models.md#qwen4-35b-a3b-gguf) · [Manual 512K](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (safetensors nativo)</summary>

O checkpoint original de precisão mista ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) roda nativamente — roteamento original preservado, todos os experts roteados avaliados. Sidecars opcionais de aceleração: [oracle de roteamento](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [projeção latente MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (experimental), [drafter DSpark low-bit](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Motor nativo só Linux CUDA SM86.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Catálogo de modelos](models.md#inkling-2-mini-native-safetensors) · [Guia do motor](betelgeuse.md)

</details>

<details>
<summary><b>Qualquer modelo GGUF</b></summary>

Arquivos locais e repositórios do Hugging Face funcionam diretamente — o Betelgeuse só ativa sua aceleração onde a arquitetura combina, e nunca baixa sidecars específicos do Inkling para outros modelos:

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # passthrough bruto para o bel-server
```

Nem todo modelo upstream do llama.cpp é validado. Veja [modelos suportados](models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, driver 580+). Sem sudo; modelos e configuração vivem fora do diretório de instalação e sobrevivem a upgrades.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Fixe uma versão substituindo `latest` por uma tag (ex.: `releases/download/v0.9.0/install.sh`) ou passando `--version 0.9.0`. Depois adicione o diretório bin ao PATH (o instalador imprime a linha exata para o seu shell):

- bash/zsh: `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish: `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows: pacotes GGUF via `install.ps1` da página de releases (Inkling nativo só Linux). Build de fontes: [documentação de build](build.md).

## Running and serving models

```sh
betelgeuse models        # modelos suportados + status de instalação
betelgeuse pull <model>  # baixar modelo (+ draft/sidecars)
betelgeuse run <model>   # chat no terminal
betelgeuse serve <model> # servidor compatível com OpenAI + dashboard em 127.0.0.1:8080
betelgeuse launch        # seletor interativo (detecta GPU/RAM, autoaloca)
betelgeuse -dev <flags>  # passthrough bruto para o bel-server
```

`betelgeuse launch` detecta GPU/VRAM/RAM, apresenta primeiro configurações compatíveis (recomendações validadas distintas de estimativas) e pergunta Chat ou Servidor. Comandos diretos continuam scriptáveis; por baixo, `bel-server` / `bel-cli` inalterados.

## Performance

Medido no sistema de referência — RTX 3060 12 GB, i5-12400, 16 GB DDR4 monocanal — decodificação greedy (temperatura 0). Prefill, decodificação comum e throughput especulativo são métricas diferentes; as configurações são rotuladas, nunca misturadas.

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Destaques de desempenho Qwen4" width="760"></p>

| Carga | Resultado | Configuração |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 |
| Qwen4 prefill @8K (BasinKV 512K, quente) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 decodificação comum | 69.1 tok/s | cache legacy 4096 |
| Qwen4 coding DFlash2 em lote | 195.3 tok/s pico (~190 sustentado) | cache legacy 4096 |
| Qwen4 decodificação BasinKV @8K populado | 128.9 tok/s | capacidade 512K, cache 2560 MiB |
| Inkling 2 Mini (nativo, oracle) | 48.4 tok/s mediana | suíte validada v0.8.0 |

512K é uma *capacidade* validada com KV em host BasinKV; a geração populada é validada até 64K (alvo UD). Tabelas completas com proveniência: [Benchmarks](benchmarks.md).

## Dashboard and terminal monitor

Inicie o servidor e abra `/betelgeuse`; o `bel-monitor` se conecta a servidores em execução para telemetria ao vivo sem carregar um segundo modelo.

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Dashboard web do Betelgeuse" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Monitor de terminal do Betelgeuse" width="1100"></p>

<sub>Estas prévias usam telemetria de demonstração das referências de interface; seus valores não são resultados de benchmark.</sub>

## Hardware

| Hardware suportado | Guia |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 series | [Compatibilidade de hardware](hardware.md) |
| Outros backends do llama.cpp (Vulkan, Metal, SYCL, CPU) | Caminho GGUF genérico; acelerações Betelgeuse para Qwen4/Inkling são validadas só em NVIDIA (referência SM86) |

Mínimos validados: 12 GiB de VRAM, 16 GB de RAM, driver 580+. Detalhes: [Hardware](hardware.md).

## API

O servidor é compatível com OpenAI e escuta em `127.0.0.1` por padrão.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Escreva uma função fibonacci em Rust."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Escreva uma função fibonacci em Rust."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Agentes de código (OpenCode, Continue etc.) usam a mesma base URL. Recursos como tool calling dependem do modelo/template; veja a [documentação do servidor](../../tools/server/README.md). Bind remoto e `--api-key`: [GUI/TUI](gui-tui.md); nunca exponha um servidor sem autenticação além do localhost.

## Documentation

- [Instalação e upgrades](installation.md)
- [Modelos suportados](models.md)
- [Qwen4 e BasinKV 512K](betelgeuse-512k.md)
- [Guia do motor Inkling 2 Mini](betelgeuse.md)
- [KV NVFP4 e store em host](../../tools/qsa-host/README.md)
- [Decodificação especulativa](speculative.md)
- [Compatibilidade de hardware](hardware.md)
- [Benchmarks](benchmarks.md)
- [Build de fontes](build.md) · [Solução de problemas](troubleshooting.md)

## Contributing, credits and licence

O Betelgeuse é construído sobre o [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — veja [AUTHORS](../../AUTHORS) e os avisos de terceiros em cada arquivo de release. Componentes nativos do Inkling vêm da linhagem Strata; a proveniência é mantida em `tools/inkling2/LICENSE.Strata`. Pesos alvo seguem suas próprias licenças (Qwen, Thinking Machines Lab).

Contribuições são bem-vindas: mudanças pequenas, sem regressões nos perfis validados, e testes para mudanças de CLI/config. Código gerado por IA é permitido; quem submete é responsável por cada linha (veja [CONTRIBUTING.md](../../CONTRIBUTING.md) e [AGENTS.md](../../AGENTS.md)).

Licença: MIT — veja [LICENSE](../../LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
