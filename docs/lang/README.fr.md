<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="../../assets/betelgeuse-brand-dark.svg">
    <img src="../../assets/betelgeuse-brand-light.svg" alt="Betelgeuse star" width="190">
  </picture>
</p>

<h1 align="center">B E T E L G E U S E</h1>
<p align="center"><sub>α ORIONIS · MOTEUR D'INFÉRENCE LOCALE</sub></p>

<p align="center"><b>Plus de contexte. Moins de matériel. Performance en plus.</b><br>
Une inférence locale haute performance sur le matériel que vous possédez déjà.</p>

<p align="center">
  <a href="#models">Modèles</a> · <a href="#install">Installation</a> · <a href="#performance">Performance</a> · <a href="#hardware">Matériel</a> · <a href="#api">API</a> · <a href="#documentation">Documentation</a>
</p>

<p align="center"><sub><a href="../../README.md">English</a> · <a href="README.zh-CN.md">简体中文</a> · <a href="README.ja.md">日本語</a> · <a href="README.de.md">Deutsch</a> · <b>Français</b> · <a href="README.es.md">Español</a> · <a href="README.pt-BR.md">Português</a> · <a href="README.pl.md">Polski</a></sub></p>

Betelgeuse est un moteur d'inférence C++ basé sur llama.cpp, réglé pour tirer un vrai débit et un contexte très long des GPU grand public. Il exécute les modèles GGUF Qwen4 avec un cache KV NVFP4 hébergé (BasinKV) jusqu'à 512K de contexte sur une carte de 12 Go, et Inkling 2 Mini nativement depuis son checkpoint safetensors d'origine — sans conversion ni quantification supplémentaire des poids cibles.

## Models

<details open>
<summary><img src="../../assets/icon-qwen4.svg" width="20" alt="" align="middle"> &nbsp;<b>Qwen4-35B-A3B</b> (GGUF)</summary>

Recommandé : **UD-IQ4_XS** de [unsloth/Qwen4-35B-A3B-GGUF](https://huggingface.co/unsloth/Qwen4-35B-A3B-GGUF) (shards de 20,5 Go + 11,5 Go), drafté par [Sagittarius-A](https://huggingface.co/Betelgeuse-AI/sagittarius-a) (notre draft DFlash2 MXFP4, 212 Mo). Les builds GSQ-RCO IQ3_XXS fonctionnent aussi. Validé sur RTX 3060 12 Go + 16 Go de RAM : profil courte-context le plus rapide (legacy, cache experts 4096 Mio) et profil BasinKV 512K (cache 2560 Mio, KV chaud 64 Mio). Le KV résident GPU à 512K+ ne tient pas sur 12 Go — utilisez le KV NVFP4 hébergé.

```sh
betelgeuse pull qwen4-35b-a3b
betelgeuse run qwen4-35b-a3b
betelgeuse serve qwen4-35b-a3b
```

[Tailles, configurations et commandes de lancement](models.md#qwen4-35b-a3b-gguf) · [Manuel 512K](betelgeuse-512k.md)

</details>

<details>
<summary><img src="../../assets/icon-inkling.png" height="20" alt="" align="middle"> &nbsp;<b>Inkling 2 Mini</b> (safetensors natif)</summary>

Le checkpoint d'origine à précision mixte ([thinkingmachines/Inkling-2-Mini](https://huggingface.co/thinkingmachines/Inkling-2-Mini), Apache-2.0) tourne nativement — routage d'origine préservé, tous les experts routés évalués. Sidecars d'accélération optionnels : [oracle de routage](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-Routing-Oracle), [projection latente MLA](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-MLA) (expérimental), [drafter DSpark bas-bit](https://huggingface.co/Betelgeuse-AI/Inkling-2-Mini-DSpark). Moteur natif Linux CUDA SM86 uniquement.

```sh
betelgeuse pull inkling-2-mini
betelgeuse run inkling-2-mini
betelgeuse serve inkling-2-mini
```

[Catalogue de modèles](models.md#inkling-2-mini-native-safetensors) · [Guide moteur](betelgeuse.md)

</details>

<details>
<summary><b>Tout modèle GGUF</b></summary>

Fichiers locaux et dépôts Hugging Face fonctionnent directement — Betelgeuse n'active l'accélération que lorsque l'architecture correspond, et ne télécharge jamais les sidecars Inkling pour d'autres modèles :

```sh
betelgeuse run <local-model.gguf>
betelgeuse serve <org/hf-repository>
betelgeuse -dev -m <model.gguf> ...   # passthrough bel-server brut
```

Tous les modèles upstream llama.cpp ne sont pas validés. Voir [modèles pris en charge](models.md).

</details>

## Install

Linux (x86-64, NVIDIA SM86, pilote 580+). Sans sudo ; modèles et configuration vivent hors du répertoire d'installation et survivent aux mises à jour.

```sh
curl -fsSL https://github.com/Betelgeuse-AI/Betelgeuse/releases/latest/download/install.sh -o install.sh && sh install.sh
```

Épingler une version : remplacez `latest` par un tag (ex. `releases/download/v0.9.0/install.sh`) ou passez `--version 0.9.0`. Ajoutez ensuite le répertoire bin au PATH (l'installateur affiche la ligne exacte pour votre shell) :

- bash/zsh : `export PATH="$HOME/.local/opt/betelgeuse/bin:$PATH"`
- fish : `fish_add_path $HOME/.local/opt/betelgeuse/bin`

Windows : paquets GGUF via `install.ps1` sur la page des releases (Inkling natif = Linux uniquement). Build source : [Compiler depuis les sources](build.md).

## Running and serving models

```sh
betelgeuse models        # modèles pris en charge + état d'installation
betelgeuse pull <model>  # télécharger le modèle (+ draft/sidecars)
betelgeuse run <model>   # chat terminal
betelgeuse serve <model> # serveur compatible OpenAI + tableau de bord sur 127.0.0.1:8080
betelgeuse launch        # sélecteur interactif (détecte GPU/RAM, alloue automatiquement)
betelgeuse -dev <flags>  # passthrough bel-server brut
```

`betelgeuse launch` détecte GPU/VRAM/RAM, présente d'abord les configurations compatibles (recommandations validées distinguées des estimations) et demande Chat ou Serveur. Les commandes directes restent scriptables ; en dessous, `bel-server` / `bel-cli` inchangés.

## Performance

Mesuré sur le système de référence — RTX 3060 12 Go, i5-12400, 16 Go DDR4 mono-canal — décodage greedy (température 0). Prefill, décodage ordinaire et débit spéculatif sont des grandeurs différentes ; les configurations sont étiquetées, jamais mélangées.

<p align="center"><img src="../../assets/perf-qwen4.svg" alt="Points forts de performance Qwen4" width="760"></p>

| Charge | Résultat | Configuration |
| --- | ---: | --- |
| Qwen4 prefill @16K | **2325 tok/s** | legacy, phase ubatch 4096 |
| Qwen4 prefill @8K (BasinKV 512K, chaud) | 2033 tok/s | `--prefill-min-tokens 4096 --prefill-ubatch 4096` |
| Qwen4 décodage ordinaire | 69.1 tok/s | cache legacy 4096 |
| Qwen4 coding DFlash2 batché | 195.3 tok/s pic (~190 soutenu) | cache legacy 4096 |
| Qwen4 décodage BasinKV @8K rempli | 128.9 tok/s | capacité 512K, cache 2560 Mio |
| Inkling 2 Mini (natif, oracle) | 48.4 tok/s médian | suite validée v0.8.0 |

512K est une *capacité* validée avec le KV hébergé BasinKV ; la génération remplie est validée jusqu'à 64K (cible UD). Tableaux complets avec provenance : [Benchmarks](benchmarks.md).

## Dashboard and terminal monitor

Démarrez le serveur et ouvrez `/betelgeuse` ; `bel-monitor` se connecte aux serveurs en cours pour une télémétrie en direct sans charger un second modèle.

### Interface preview

<p align="center"><img src="../../assets/betelgeuse-dashboard-preview.png" alt="Tableau de bord web Betelgeuse" width="1100"></p>

<p align="center"><img src="../../assets/betelgeuse-monitor-preview.png" alt="Moniteur terminal Betelgeuse" width="1100"></p>

<sub>Ces aperçus utilisent une télémétrie de démonstration issue des références d'interface. Leurs valeurs ne sont pas des résultats de benchmark.</sub>

## Hardware

| Matériel pris en charge | Guide |
| --- | --- |
| NVIDIA GeForce RTX 20 / 30 / 40 / 50 séries | [Compatibilité matérielle](hardware.md) |
| Autres backends llama.cpp (Vulkan, Metal, SYCL, CPU) | Chemin GGUF générique ; les accélérations Betelgeuse Qwen4/Inkling sont validées NVIDIA uniquement (référence SM86) |

Minimum validé : 12 Gio de VRAM, 16 Go de RAM, pilote 580+. Détails : [Matériel](hardware.md).

## API

Le serveur est compatible OpenAI et écoute sur `127.0.0.1` par défaut.

```sh
curl http://127.0.0.1:8080/v1/chat/completions -H 'Content-Type: application/json' \
  -d '{"model":"qwen4-35b-a3b","messages":[{"role":"user","content":"Écris une fonction fibonacci en Rust."}],"max_tokens":256,"temperature":0}'
```

```python
from openai import OpenAI

client = OpenAI(base_url="http://127.0.0.1:8080/v1", api_key="local")
r = client.chat.completions.create(
    model="qwen4-35b-a3b",
    messages=[{"role": "user", "content": "Écris une fonction fibonacci en Rust."}],
    temperature=0, max_tokens=256)
print(r.choices[0].message.content)
```

Les agents de codage (OpenCode, Continue, etc.) utilisent la même base URL. Les capacités comme l'appel d'outils dépendent du modèle/template — voir la [doc serveur](../../tools/server/README.md). Liaison distante et `--api-key` : [GUI/TUI](gui-tui.md) ; n'exposez jamais un serveur sans authentification au-delà de localhost.

## Documentation

- [Installation et mises à jour](installation.md)
- [Modèles pris en charge](models.md)
- [Qwen4 et BasinKV 512K](betelgeuse-512k.md)
- [Guide moteur Inkling 2 Mini](betelgeuse.md)
- [KV NVFP4 et store hôte](../../tools/qsa-host/README.md)
- [Décodage spéculatif](speculative.md)
- [Compatibilité matérielle](hardware.md)
- [Benchmarks](benchmarks.md)
- [Compiler depuis les sources](build.md) · [Dépannage](troubleshooting.md)

## Contributing, credits and licence

Betelgeuse est construit sur [llama.cpp](https://github.com/ggml-org/llama.cpp) (MIT) — voir [AUTHORS](../../AUTHORS) et les notices tierces dans chaque archive de release. Les composants Inkling natifs viennent de la lignée Strata ; la provenance est conservée dans `tools/inkling2/LICENSE.Strata`. Les poids cibles restent sous leurs licences propres (Qwen, Thinking Machines Lab).

Contributions bienvenues : changements ciblés, pas de régression des profils validés, tests pour les changements CLI/config. Le code généré par IA est autorisé ; l'auteur soumettant est responsable de chaque ligne (voir [CONTRIBUTING.md](../../CONTRIBUTING.md) et [AGENTS.md](../../AGENTS.md)).

Licence : MIT — voir [LICENSE](../../LICENSE).

## Star history

[![Star history chart](https://api.star-history.com/svg?repos=Betelgeuse-AI/Betelgeuse&type=Date)](https://star-history.com/#Betelgeuse-AI/Betelgeuse&Date)
