<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · ローカル推論エンジン</sub></p>

<p align="center"><b>より多くのコンテキストを。少ないハードウェアで。さらなる速度を。</b><br>
手元のハードウェアで、高性能なローカル推論を。</p>

<p align="center">
  <a href="#models">モデル</a> · <a href="#install">インストール</a> · <a href="#performance">性能</a> · <a href="#hardware">ハードウェア</a> · <a href="#api">API</a> · <a href="#documentation">ドキュメント</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <b>日本語</b> · <a href="README.de.md">Deutsch</a> · <a href="README.fr.md">Français</a> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

Betelgeuse は llama.cpp ベースの C++ 推論エンジンで、コンシューマ GPU から実際のスループットと超長コンテキストを引き出すためにチューニングされています。BasinKV ホスト側 NVFP4 KV キャッシュにより、12 GB カードで最大 512K コンテキストの Qwen4 GGUF モデルを実行でき、Inkling 2 Mini は変換や追加の量子化なしに元の safetensors チェックポイントからネイティブ実行します。

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b>（GGUF）</summary>

推奨：[unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) の **UD-IQ4_XS**（20.5 GB + 11.5 GB シャード）、ドラフトは [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a)（DFlash2 MXFP4、212 MB）。GSQ-RCO IQ3_XXS も動作します。RTX 3060 12 GB + 16 GB RAM で検証済み：最速の短コンテキスト構成（legacy、エキスパートキャッシュ 4096 MiB）と 512K BasinKV 構成（キャッシュ 2560 MiB、ホット KV 64 MiB）。12 GB では 512K 以上の GPU 常駐 KV は入りません——ホスト側 NVFP4 KV を使ってください。

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[サイズ・構成・起動コマンド](models.md#qwen4-35b-a3b-gguf) · [512K マニュアル](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b>（ネイティブ safetensors）</summary>

元の混合精度チェックポイント（[thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini)、Apache-2.0）をネイティブ実行——元のルーティングを保持し、ルーティングされた全エキスパートを評価します。任意のアクセラレーション用サイドカー：[ルーティングオラクル](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle)、[MLA 潜在射影](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA)（実験的）、[低ビット DSpark ドラフタ](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark)。ネイティブエンジンは Linux CUDA SM86 のみです。

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[モデルカタログ](models.md#inkling-2-mini-native-safetensors) · [エンジンガイド](betelgeuse.md)

</details>

<details>
<summary><b>任意の GGUF モデル</b></summary>

ローカルファイルと Hugging Face リポジトリを直接使えます——Betelgeuse はアーキテクチャが一致する場合のみ高速化を有効化し、他モデル向けに Inkling 専用サイドカーをダウンロードすることは決してありません：

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # 生の bel-server パススルー
```

すべての upstream llama.cpp モデルが検証済みというわけではありません。[対応モデル](models.md) を参照してください。

</details>

## Install

Linux（x86-64、NVIDIA SM86、ドライバ 580+）。sudo 不要で、モデルと設定はインストールディレクトリ外に保存され、アップグレードでも保持されます。

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

バージョン固定：`latest` をタグ（例：`releases/download/v0.9.0/install.sh`）に置換するか、インストーラに `--version 0.9.0` を渡します。その後 bin ディレクトリを PATH に追加します（インストーラがあなたのシェル向けの正確な行を表示します）：

- bash/zsh：`export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish：`fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows：GGUF パッケージはリリースページの `install.ps1` から（ネイティブ Inkling は Linux のみ）。ソースビルドは[ソースからビルド](build.md)を参照。

## Running and serving models

```sh
betelgeuse models        # 対応モデルとインストール状態
betelgeuse pull <model>  # モデル（+ドラフト/サイドカー）をダウンロード
betelgeuse run <model>   # ターミナルチャット
betelgeuse serve <model> # OpenAI 互換サーバー + ダッシュボード（127.0.0.1:8080）
betelgeuse launch        # 対話セレクタ（GPU/RAM を検出し自動割当）
betelgeuse -dev <flags>  # 生の bel-server パススルー
```

`betelgeuse launch` は GPU/VRAM/RAM を検出し、検証済み推奨を先に提示（推定構成と区別）して、Chat か Server かを尋ねます。直接コマンドはスクリプト化可能です；底层は `bel-server` / `bel-cli` のままです。

## Performance

リファレンスシステム実測：RTX 3060 12 GB、i5-12400、16 GB シングルチャンネル DDR4、グリーディ（温度 0）。Prefill、通常デコード、投機スループットは異なる指標であり、構成はラベル付きで混在させていません。

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Qwen4 パフォーマンスのハイライト" width="760"></p>

| ワークロード | 結果 | 構成 |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy、phase ubatch 4096 |
| Qwen4 prefill @8K（BasinKV 512K、ウォーム） | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 通常デコード | 69.1 tok/s | legacy キャッシュ 4096 |
| Qwen4 バッチ DFlash2 コーディング | 195.3 tok/s ピーク（持続約 190） | legacy キャッシュ 4096 |
| Qwen4 BasinKV デコード @8K 投入 | 128.9 tok/s | 512K 容量、キャッシュ 2560 MiB |
| Inkling 2 Mini（ネイティブ、oracle） | 48.4 tok/s 中央値 | v0.8.0 検証スイート |

512K は BasinKV ホスト KV での検証済み*容量*です；投入生成の検証は 64K（UD ターゲット）まで。出典付きの全表は[ベンチマーク](benchmarks.md)を参照。

## Dashboard and terminal monitor

サーバーを起動して `/betelgeuse` を開きます；`bel-monitor` は起動中のサーバーに接続してライブテレメトリを表示します（2 つ目のモデルはロードしません）。

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Betelgeuse ウェブダッシュボード" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Betelgeuse ターミナルモニタ" width="1100"></p>

<sub>これらのプレビューはインターフェース参照のデモテレメトリを使用しています。数値はベンチマーク結果ではありません。</sub>

## Hardware

| 対応ハードウェア | ガイド |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 シリーズ | [ハードウェア互換性](hardware.md) |
| その他の llama.cpp バックエンド（Vulkan、Metal、SYCL、CPU） | 汎用 GGUF パス；Betelgeuse の Qwen4/Inkling 高速化は NVIDIA 検証済み（SM86 リファレンス） |

検証済み最小要件：VRAM 12 GiB、RAM 16 GB、ドライバ 580+。詳細は[ハードウェア](hardware.md)を参照。

## API

サーバーは OpenAI 互換で、デフォルトでは `127.0.0.1` のみにバインドします。

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Rust でフィボナッチ関数を書いてください。"}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Rust でフィボナッチ関数を書いてください。"}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

コーディングエージェント（OpenCode、Continue など）は同じ base URL を使います。ツール呼び出しなどの機能はモデル/テンプレートに依存します。[サーバードキュメント](../../tools/server/README.md)を参照。リモートバインドと `--api-key` は [GUI/TUI](gui-tui.md) に記載——認証なしサーバーを localhost の外に公開しないでください。

## Documentation

- [インストールとアップグレード](installation.md)
- [対応モデル](models.md)
- [Qwen4 と 512K BasinKV](betelgeuse-512k.md)
- [Inkling 2 Mini エンジンガイド](betelgeuse.md)
- [NVFP4 KV とホストストア](../../tools/qsa-host/README.md)
- [投機デコード](speculative.md)
- [ハードウェア互換性](hardware.md)
- [ベンチマーク](benchmarks.md)
- [ソースからビルド](build.md) · [トラブルシューティング](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse は [llama.cpp](https://github.com/ggml-org/llama.cpp)（MIT）を基盤としています。各リリースアーカイブに [AUTHORS](../../AUTHORS) とサードパーティ告知が含まれます。ネイティブ Inkling コンポーネントは Strata 系譜で、出所は `tools/inkling2/LICENSE.Strata` に保持されています。ターゲットモデルの重みは各ライセンスに従います（Qwen、Thinking Machines Lab）。

コントリビューション歓迎：変更はスコープを絞り、検証済みプロファイルを後退させず、CLI/設定変更にはテストを追加してください。AI 生成コードも可ですが、提出者が全行に責任を負います（[CONTRIBUTING.md](../../CONTRIBUTING.md) と [AGENTS.md](../../AGENTS.md) を参照）。

ライセンス：MIT——[LICENSE](../../LICENSE) を参照。

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
