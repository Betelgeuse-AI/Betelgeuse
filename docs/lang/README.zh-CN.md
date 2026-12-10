<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · 本地推理引擎</sub></p>

<p align="center"><b>更多上下文。更少硬件。额外性能。</b><br>
在你已有的硬件上获得高性能本地推理。</p>

<p align="center">
  <a href="#models">模型</a> · <a href="#install">安装</a> · <a href="#performance">性能</a> · <a href="#hardware">硬件</a> · <a href="#api">API</a> · <a href="#documentation">文档</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <b>简体中文</b> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

Betelgeuse 是基于 llama.cpp 的 C++ 推理引擎，旨在在消费级 GPU 上榨取真实吞吐与超长上下文。它通过 BasinKV 主机侧 NVFP4 KV 缓存，在 12 GB 显卡上以最高 512K 上下文运行 Qwen4 GGUF 模型；同时原生运行 Inkling 2 Mini 的 safetensors 检查点，无需转换、也不再量化目标权重。

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b>（GGUF）</summary>

推荐：[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) 的 **UD-IQ4_XS**（20.5 GB + 11.5 GB 分片），草稿模型为 [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a)（DFlash2 MXFP4，212 MB）。也支持 GSQ-RCO IQ3_XXS。已在 RTX 3060 12 GB + 16 GB 内存上验证：最快短上下文配置（legacy，专家缓存 4096 MiB）与 512K BasinKV 配置（专家缓存 2560 MiB、热 KV 64 MiB）。12 GB 显卡上 512K 以上 GPU 常驻 KV 放不下——请使用主机侧 NVFP4 KV。

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[尺寸、配置与启动命令](models.md#qwen4-35b-a3b-gguf) · [512K 手册](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b>（原生 safetensors）</summary>

原始混合精度检查点（[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)，Apache-2.0）原生运行——保留原始路由、评估所有被路由专家。可选加速侧挂：[路由 oracle](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle)、[MLA 潜向量投影](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA)（实验性）、[低比特 DSpark 草稿](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark)。原生引擎仅支持 Linux CUDA SM86。

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[模型目录](models.md#inkling-2-mini-native-safetensors) · [引擎指南](betelgeuse.md)

</details>

<details>
<summary><b>任意 GGUF 模型</b></summary>

本地文件与 Hugging Face 仓库可直接使用——Betelgeuse 仅在架构匹配时启用加速，且绝不会为其他模型下载 Inkling 专属侧挂：

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # 原始 bel-server 透传
```

并非每个上游 llama.cpp 模型都经过验证。参见[支持的模型](models.md)。

</details>

## Install

Linux（x86-64、NVIDIA SM86、驱动 580+）。免 sudo；模型与配置存放在安装目录之外，升级不丢失。

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

固定版本：把 `latest` 换成标签（如 `releases/download/v0.9.0/install.sh`），或加 `--version 0.9.0`。然后把 bin 目录加入 PATH（安装器会打印适合你 shell 的命令）：

- bash/zsh：`export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish：`fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows：GGUF 包见发布页 `install.ps1`（原生 Inkling 仅 Linux）。源码构建见[从源码构建](build.md)。

## Running and serving models

```sh
betelgeuse models        # 支持模型 + 安装状态
betelgeuse pull <model>  # 下载模型（+ 草稿/侧挂）
betelgeuse run <model>   # 终端聊天
betelgeuse serve <model> # OpenAI 兼容服务 + 控制台，127.0.0.1:8080
betelgeuse launch        # 交互式选择器（自动检测 GPU/内存并分配）
betelgeuse -dev <flags>  # 原始 bel-server 透传
```

`betelgeuse launch` 检测 GPU/显存/内存，先展示兼容配置（区分验证过的推荐与估算配置），再询问聊天或服务模式。直接命令保持可脚本化；底层仍是 `bel-server` / `bel-cli`。

## Performance

参考系统实测：RTX 3060 12 GB、i5-12400、16 GB 单通道 DDR4，贪婪解码（温度 0）。Prefill、普通解码与推测吞吐是不同指标，配置已标注不混用。

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Qwen4 性能亮点" width="760"></p>

| 工作负载 | 结果 | 配置 |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy，phase ubatch 4096 |
| Qwen4 prefill @8K（BasinKV 512K，热） | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 普通解码 | 69.1 tok/s | legacy 缓存 4096 |
| Qwen4 批量 DFlash2 编码 | 195.3 tok/s 峰值（持续约 190） | legacy 缓存 4096 |
| Qwen4 BasinKV 解码 @8K 填充 | 128.9 tok/s | 512K 容量，缓存 2560 MiB |
| Inkling 2 Mini（原生，oracle） | 48.4 tok/s 中位数 | v0.8.0 验证套件 |

512K 是 BasinKV 主机 KV 的验证容量；填充生成验证到 64K（UD 目标）。完整表格与来源见[基准](benchmarks.md)。

## Dashboard and terminal monitor

启动服务后打开 `/betelgeuse`；`bel-monitor` 可连接正在运行的服务查看实时遥测，无需再加载模型。

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse 网络控制台" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Betelgeuse 终端监视器" width="1100"></p>

<sub>这些预览使用界面参考中的演示遥测，数值不是基准结果。</sub>

## Hardware

| 支持的硬件 | 指南 |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 系列 | [硬件兼容](hardware.md) |
| 其他 llama.cpp 后端（Vulkan、Metal、SYCL、CPU） | 通用 GGUF 路径；Betelgeuse 的 Qwen4/Inkling 加速仅在 NVIDIA 上验证（SM86 参考） |

已验证最低要求：12 GiB 显存、16 GB 内存、驱动 580+。详见[硬件](hardware.md)。

## API

服务兼容 OpenAI 接口，默认仅监听 `127.0.0.1`。

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"用 Rust 写一个斐波那契函数。"}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "用 Rust 写一个斐波那契函数。"}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

工具调用等能力取决于模型与模板，见[服务文档](../../tools/server/README.md)。远程绑定与 `--api-key` 见 [GUI/TUI](gui-tui.md)；切勿将未鉴权服务直接暴露到 localhost 之外。

## Documentation

- [安装与升级](installation.md)
- [支持的模型](models.md)
- [Qwen4 与 512K BasinKV](betelgeuse-512k.md)
- [Inkling 2 Mini 引擎指南](betelgeuse.md)
- [NVFP4 KV 与主机存储](../../tools/qsa-host/README.md)
- [推测解码](speculative.md)
- [硬件兼容](hardware.md)
- [基准](benchmarks.md)
- [从源码构建](build.md) · [故障排除](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse 基于 [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）构建。各发布包内含 [AUTHORS](../../AUTHORS) 与第三方声明。原生 Inkling 组件来自 Strata 谱系，出处记录于 `tools/inkling2/LICENSE.Strata`。目标模型权重遵循各自许可（Qwen、Thinking Machines Lab）。

欢迎贡献：改动保持小范围、不回退已验证配置、为 CLI/配置变更补测试。AI 生成代码允许，提交者对每一行负责（见 [CONTRIBUTING.md](../../CONTRIBUTING.md) 与 [AGENTS.md](../../AGENTS.md)）。

许可：MIT——见 [LICENSE](../../LICENSE)。

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
