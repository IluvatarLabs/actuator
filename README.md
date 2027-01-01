<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/actuator-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/actuator-logo-light.svg">
    <img alt="Actuator" src="docs/assets/actuator-logo-light.svg" width="380" style="max-width: 100%;">
  </picture>
</p>

<h3 align="center">
  Post-train, evaluate, and export open-weight models on your own hardware.
</h3>

<p align="center">
  <a href="https://pypi.org/project/actuator-train/"><img src="https://img.shields.io/pypi/v/actuator-train?label=PyPI&color=4e7ee0" alt="PyPI"></a>
  <a href="https://github.com/IluvatarLabs/actuator/releases/latest"><img src="https://img.shields.io/github/v/release/IluvatarLabs/actuator?label=Desktop%20App&color=7471ca" alt="Desktop App Release"></a>
  <a href="LICENSE"><img src="https://img.shields.io/badge/Core-Apache--2.0-blue" alt="Apache-2.0 Core"></a>
  <a href="COPYING"><img src="https://img.shields.io/badge/Studio-AGPL--3.0-purple" alt="AGPL-3.0 Studio"></a>
  <a href="https://iluvatarlabs.com/actuator/docs/quickstart/"><img src="https://img.shields.io/badge/Docs-iluvatarlabs.com-2ea44f" alt="Documentation"></a>
</p>

<p align="center">
  <a href="#install">Install</a> •
  <a href="#quick-start">Quick Start</a> •
  <a href="#capabilities">Capabilities</a> •
  <a href="#free-colab-notebooks">Notebooks</a> •
  <a href="#documentation">Docs</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-verdict-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-verdict-light.png">
    <img alt="Actuator Studio showing a Before/After Verdict and side-by-side reply comparison" src="docs/assets/studio-verdict-light.png" width="900" style="max-width: 100%;">
  </picture>
  <br>
  <sub><em>Actuator Studio: Before/After Verdict and side-by-side reply comparison.</em></sub>
</p>

## Install

### Desktop App

Download **Actuator Desktop** from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest) to train, compare replies, and export without touching a terminal.

| Platform | Installer |
| --- | --- |
| **macOS (Apple Silicon)** | [Download `.dmg`](https://github.com/IluvatarLabs/actuator/releases/latest) |
| **Windows (x64)** | [Download `.exe`](https://github.com/IluvatarLabs/actuator/releases/latest) |
| **Linux (x64)** | [Download `.deb` / `.AppImage`](https://github.com/IluvatarLabs/actuator/releases/latest) |

### Python (`pip` or `uv`, Python 3.11+)

```bash
# NVIDIA GPU (Linux / WSL2): Apache-2.0 core + AGPL-3.0 Studio Web UI
pip install "actuator-train[cuda,app]"

# Apple Silicon Mac (native MLX training and evaluation + Studio Web UI)
pip install "actuator-train[mlx,app]"

# Core CLI and Python SDK only (Apache-2.0, without Studio)
pip install "actuator-train[cuda]"   # or "actuator-train[mlx]"
```

For CUDA 12 drivers, ROCm, or a source checkout, run `sh scripts/install.sh --source .`. See the [Quickstart](docs/quickstart.md) for optional extras (`[rl]`, `[harness]`, `[documents]`, `[proxy]`, `[embed]`, `[science]`, `[merge]`) and [Cloud & Docker](docs/cloud.md) for container and remote GPU setups.

## Quick Start

### 1. Studio (Web UI or Desktop App)

```bash
actuator ui
```

Opens **Actuator Studio** in your browser to drop in datasets or PDFs, build multi-step pipelines, compare before/after answers, and export. See the [Desktop & Web UI Guide](docs/desktop.md).

### 2. CLI

```bash
# Train a Hugging Face model on your data (fits hardware automatically and computes a Verdict)
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-data

# Compare trained replies side by side against the base model
actuator chat runs/my-data --compare

# Export to Dynamic GGUF for an 8 GB VRAM budget (add --ollama my-model to register in Ollama)
actuator export runs/my-data --gguf --target-vram 8GB --imatrix --out my-model-gguf
```

### 3. Python SDK

```python
import actuator

run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",  # "fast" | "balanced" | "best" | "low-memory"
)
print(run.verdict.summary)
print(run.chat("What is your refund policy?"))
run.export(gguf="q4_k_m", out="my-model-gguf")
```

## Capabilities

Actuator is built like Lego blocks for post-training: download a ready-made recipe and press start with sensible defaults, or pick your own engine, training method, loss, optimizer, quantizer, and evaluator whenever you want full control. Multiple methods live side by side because different tasks and hardware favor different tradeoffs.

| Area | What is supported |
| --- | --- |
| **Training methods** | SFT (LoRA, QLoRA, full weights, packed-GGUF 3-tier streaming), Vision SFT, DPO, KTO, ORPO, SimPO, GRPO and Async RL, On-Policy Distillation, Embeddings and Rerankers, Compression, and Directional Surgery |
| **Engines & hardware** | `actuator` (default CUDA/Triton/FSDP2), `mlx` (Apple Silicon), `trl`, and `unsloth`; single 8 to 24 GB consumer GPUs through multi-GPU FSDP2 nodes on Linux, macOS, and Windows (Desktop App or WSL2) |
| **Models** | Hugging Face causal LM, vision-language, MoE, and hybrid linear-attention architectures (Llama, Qwen, Gemma, Mistral, DeepSeek, and more) |
| **Evaluation & control** | Held-out paired Before/After Verdict, greedy EOS and loop checks, LLM judges, forgetting canaries, safety audits, and optional KL / A-GEM regularization |
| **Export & serving** | Dynamic GGUF and Ollama, vLLM (`llm-compressor` FP8 / NVFP4 / W4A16), Apple Silicon MLX, merged Hugging Face weights, and LoRA adapters |
| **Agents & tooling** | Local trace capture proxy, agent-harness co-optimization (Linux + Docker 28+), coding-agent instructions ([SKILL.md](SKILL.md)), and local allowlisted MCP server (`actuator serve --mcp`) |

## Before/After Verdict

By default, every training run holds back an unseen slice of your data, scores the base and trained models row by row with paired statistics, and checks greedy generations for repetition loops and clean endings:

```text
Result    On the 30 examples you held back, token-fit (NLL) improved on 30 and worsened on 0
          (mean NLL change -3.714); that is a real token-fit improvement, and all 5 checked
          greedy replies stopped cleanly without repetition loops (NLL measures token fit on
          reference answers, not open-ended answer quality).
Saved     runs/my-data/export-adapter (your model)
Next      actuator chat runs/my-data
          AutoModelForCausalLM.from_pretrained('runs/my-data/export-adapter') loads it
          actuator explain runs/my-data --plain   (how the run went, in plain words)
```

Verdicts are advisory by default so you can always inspect and chat with your checkpoint. Add `--strict-gate` in CI to fail on regressions, or configure `--eval judge:<model>`, `--canary`, or `--no-eval`.

## Pipelines & Recipes

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-pipeline-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-pipeline-light.png">
    <img alt="Actuator Studio visual pipeline builder with pre-run compatibility checks" src="docs/assets/studio-pipeline-light.png" width="900" style="max-width: 100%;">
  </picture>
  <br>
  <sub><em>Actuator Studio: visual pipeline builder with pre-run compatibility checks.</em></sub>
</p>

Every workflow in Actuator can run from a plain YAML recipe or be assembled from ordered pipeline blocks (`steps:` / `stages:`) with pre-run hardware and compatibility validation. Browse built-in recipes with `actuator recipes list`, preview any run with `actuator run <recipe> --dry-run`, or read the [Recipe Catalog](recipes/catalog/README.md).

## Free Colab Notebooks

Run Actuator on a free 15 GB Colab GPU with no local setup. See [notebooks/README.md](notebooks/README.md) for the full list.

| Notebook | Launch |
| --- | --- |
| **Actuator Studio Web UI** on Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb) |
| **Qwen3-4B QLoRA SFT** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb) |
| **Llama-3.1-8B QLoRA SFT** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/02-llama3.1-8b-sft-qlora.ipynb) |
| **Gemma 4 E2B Vision SFT** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/05-vision-sft-gemma4.ipynb) |
| **GRPO Math Reasoning** (GSM8K) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb) |
| **PDFs and Docs to Ollama** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb) |
| **Qwen4-35B-A3B MoE in 8 GB VRAM** (Packed-GGUF) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/qwen4-35b-gguf-8gb-t4.ipynb) |
| **On-Policy Self-Distillation (SDFT)** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/15-on-policy-distill-and-cspd.ipynb) |

## Documentation

Full docs are hosted at [iluvatarlabs.com/actuator](https://iluvatarlabs.com/actuator/docs/quickstart/) or available directly in this repository:

| Guide | Topic |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Installation, data formats, first training run, and reading the Verdict |
| [Desktop App & Web UI](docs/desktop.md) | Native app, Visual Pipeline Builder, Shrink a Model, remote GPU attach, and MCP |
| [Recipes & YAML Catalog](docs/recipes.md) | Recipe schema, presets, compatibility checks, engines, FSDP2, and distillation |
| [Reinforcement Learning](docs/rl.md) | GRPO, Async RL, built-in / OpenEnv / Verifiers / Harbor environments, and judges |
| [Agent Harnesses](docs/harness.md) | Co-optimizing models and harnesses, capture proxy, and offline trace repair |
| [Compression & Export](docs/compress.md) | Dynamic GGUF, vLLM quantization, MLX, QAT, pruning, and [Export Guide](docs/export.md) |
| [Embeddings & Company Brain](docs/embed.md) | Bi-encoder / cross-encoder training and [Company Brain](docs/company-brain.md) |
| [Actuator University](docs/university/index.md) | Tutorials covering post-training, life sciences, safety, and compression |
| [Cloud GPUs & Docker](docs/cloud.md) | Docker, RunPod, Modal, Hugging Face Jobs, Colab, and SSH GPU hosts |
| [CLI & SDK Reference](docs/usage.md) | Command index, [Python SDK](docs/python-sdk.md), [Research References](docs/references.md), [Examples](examples/README.md), and [Changelog](CHANGELOG.md) |

## Contributing

Bug reports, feature requests, and pull requests are welcome. Open an issue at [github.com/IluvatarLabs/actuator/issues](https://github.com/IluvatarLabs/actuator/issues).

## Acknowledgements

Actuator builds on and integrates with open-source libraries and tools from Hugging Face (`transformers`, `trl`, `peft`, `datasets`, `accelerate`, `kernels`, `math-verify`, `trackio`), PyTorch (`torch`, `torchao`), `liger-kernel`, `bitsandbytes`, `flash-linear-attention`, `sentence-transformers`, `vLLM`, `llama.cpp`, `llm-compressor`, `mergekit`, `heretic`, Apple (`mlx`, `mlx-lm`) and `mlx-lm-lora`, EleutherAI (`lm-evaluation-harness`), `optuna`, `markitdown`, `datasketch`, scientific verifiers (`sympy`, `pint`, `rdkit`, `scipy`), and agentic harness tooling (`harbor`, `openenv`, `atif-scan`, `gepa`, `skillopt`).

For academic papers and method citations behind the algorithms implemented in Actuator, see [Research & Method References](docs/references.md).

## Citation

```bibtex
@software{actuator2026,
  title  = {Actuator},
  author = {{Iluvatar Labs}},
  year   = {2026},
  url    = {https://github.com/IluvatarLabs/actuator}
}
```

## License

Actuator ships as two open-source packages:

- **`actuator-train`** (CLI, Python SDK, training engines, and recipes): [Apache-2.0](LICENSE)
- **`actuator-studio`** (`actuator ui`, `actuator serve`, and the Desktop App): [AGPL-3.0-only](COPYING)

See [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for details. Models trained with Actuator follow their base model's license and your data's terms.
