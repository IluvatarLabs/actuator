<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/actuator-logo-dark.svg">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/actuator-logo-light.svg">
    <img alt="Actuator" src="docs/assets/actuator-logo-light.svg" width="280" style="max-width: 100%;">
  </picture>
</p>

<h3 align="center">
  Train, compress, verify, and ship any language or vision model on your own data and hardware — and know immediately whether it actually got better.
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
  <a href="#free-colab-notebooks">Colab</a> •
  <a href="#what-actuator-can-do">Features</a> •
  <a href="https://iluvatarlabs.com/actuator/docs/quickstart/">Documentation</a> •
  <a href="docs/university/index.md">University</a>
</p>

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-verdict-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-verdict-light.png">
    <img alt="Actuator Studio showing a paired Before/After Verdict on held-back demo examples" src="docs/assets/studio-verdict-light.png" width="900" style="max-width: 100%;">
  </picture>
  <br>
  <sub><em>Actuator Studio (demo data): automatic Before/After Verdict, loop checks, and side-by-side comparison on every run.</em></sub>
</p>

---

| World's fastest end-to-end | World's best trained & compressed models | Point-and-click simple, Lego-block modular |
| --- | --- | --- |
| Single-process training and evaluation with model-agnostic Triton kernels, FSDP2 scaling, native Apple Silicon MLX, and vLLM RL — fitting 7B–8B QLoRA on 8–16 GB GPUs and free Colab GPUs. | Proven defaults across SFT, DPO, GRPO, distillation, and full-stack quantization, backed by an honest paired **Before/After Verdict** on every run. | Run a 1-click recipe in the **Desktop App** or **Web UI**, or snap together modular blocks in the **CLI**, **YAML**, or **Python SDK**. |

---

## Install

### Desktop App (Windows, macOS, Linux)

Download **Actuator Desktop** from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest) — no terminal required. Drop in files or PDFs, click **Start Training**, read the Verdict, compare replies side by side, and export to Ollama, vLLM, MLX, or Hugging Face.

| Platform | Installer |
| --- | --- |
| **macOS (Apple Silicon)** | [Download `.dmg`](https://github.com/IluvatarLabs/actuator/releases/latest) |
| **Windows (x64)** | [Download `.exe`](https://github.com/IluvatarLabs/actuator/releases/latest) |
| **Linux (x64)** | [Download `.deb` / `.AppImage`](https://github.com/IluvatarLabs/actuator/releases/latest) |

### Python (`pip` or `uv`, Python 3.11+)

```bash
# NVIDIA GPU (Linux / WSL2) — Apache-2.0 core + AGPL-3.0 Studio Web UI
pip install "actuator-train[cuda,app]"

# Apple Silicon Mac (native MLX training + evaluation)
pip install "actuator-train[mlx,app]"

# Core CLI & Python SDK only (pure Apache-2.0, without Studio)
pip install "actuator-train[cuda]"   # or "actuator-train[mlx]"
```

For older CUDA drivers or a source checkout, run `sh scripts/install.sh --source .` to auto-detect your hardware and PyTorch build. See the [Quickstart](docs/quickstart.md) for optional extras (`[rl]`, `[harness]`, `[documents]`, `[proxy]`, `[embed]`, `[science]`, `[merge]`) and [Cloud & Docker](docs/cloud.md) for container and remote GPU setups.

---

## Quick Start

### 1. Visual Web UI or Desktop App

```bash
actuator ui
```

Open **Actuator Studio** in your browser (or launch **Actuator Desktop**) to train from files or PDFs, compose visual pipelines, shrink models to a target VRAM budget, compare answers live, and export. See the [Desktop & Web UI Guide](docs/desktop.md).

### 2. One-Command CLI

```bash
# Train any Hugging Face model on your data (auto-fits hardware and computes a Verdict)
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-data

# Compare your trained model side-by-side against the original
actuator chat runs/my-data --compare

# Export to Dynamic GGUF sized for an 8 GB VRAM budget (add --ollama my-model to register in Ollama)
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

---

## Free Colab Notebooks

Try Actuator on a **free 15 GB Colab GPU** with zero local setup — browse all notebooks in [notebooks/](notebooks/README.md).

| Notebook | Launch |
| --- | --- |
| **Actuator Studio Web UI** on Free Colab | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb) |
| **Qwen3-4B QLoRA SFT** + instant Verdict | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb) |
| **GRPO Math Reasoning** (1-GPU RL on GSM8K) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb) |
| **PDFs & Docs → Private Model → Ollama** | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb) |

---

## The Verdict: Know If Your Model Actually Improved

Every run holds back an unseen slice of your data, scores the untouched and trained models row by row with paired statistics, checks greedy outputs for repetition loops and clean endings, and prints a plain-English Verdict:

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

Verdicts are advisory by default so you can always inspect and chat with your model; add `--strict-gate` in CI pipelines to fail on regressions, or opt into `--eval judge:<model>`, `--canary`, or `--no-eval`. See [Quickstart](docs/quickstart.md) for details.

---

## What Actuator Can Do

<p align="center">
  <picture>
    <source media="(prefers-color-scheme: dark)" srcset="docs/assets/studio-pipeline-dark.png">
    <source media="(prefers-color-scheme: light)" srcset="docs/assets/studio-pipeline-light.png">
    <img alt="Actuator Studio Build a Pipeline visual block editor with live compatibility checks" src="docs/assets/studio-pipeline-light.png" width="900" style="max-width: 100%;">
  </picture>
  <br>
  <sub><em>Build a Pipeline (demo data): snap modular blocks together or load a recipe with live pre-run compatibility and stage-order checks.</em></sub>
</p>

- **Model-Agnostic Engines:** Works across Llama, Qwen, Gemma, Mistral, MoE, hybrid linear-attention, and Vision-Language architectures on `actuator` (default), `mlx`, `trl`, or `unsloth`. → [Recipes & Engines](docs/recipes.md)
- **Every Post-Training Method:** SFT (LoRA, QLoRA, full weights, packed-GGUF streaming), Vision SFT, DPO / KTO / ORPO / SimPO, 1-GPU GRPO & multi-GPU Async RL, Evolution Strategies, On-Policy Distillation, and Embeddings & Rerankers. → [RL & Agents](docs/rl.md) · [Embeddings](docs/embed.md)
- **Agent Harnesses & Trace Capture:** Optimize agent models, harnesses, or both in turns; capture local agent sessions with `actuator proxy`; build access-controlled knowledge stores with Company Brain. → [Agent Harnesses](docs/harness.md) · [Company Brain](docs/company-brain.md)
- **Modular Compression & Export:** Dynamic GGUF/Ollama, vLLM `llm-compressor` (FP8/NVFP4), Apple Silicon MLX, QAT, pruning, long-context conversion, and post-quantization quality checks. → [Compression](docs/compress.md) · [Export & Transform](docs/export.md)
- **Safety, Surgery & Control:** Refusal and topic surgery, circuit breakers, bidirectional activation steering, model diffing, and optional fused zero-VRAM-overhead KL forgetting control. → [Safety & Values](docs/university/safety-and-preference/index.md) · [Forgetting Study](docs/forgetting-study.md)
- **89 Ready-to-Run YAML Recipes:** Preconfigured training, specialist, RL, compression, and agent-harness pipelines browseable with `actuator recipes list`. → [Recipe Catalog](recipes/catalog/README.md)
- **Built for Coding Agents:** Load [SKILL.md](SKILL.md) into Claude Code, Codex, or Cursor, or enable the allowlisted local MCP server (`actuator serve --mcp`). → [Python SDK & API](docs/python-sdk.md)

**Platform support:** Tested on Linux with NVIDIA GPUs and on Apple Silicon Macs (native MLX); Windows is supported via the Desktop App and WSL2. Containerized agent-harness tasks require Linux with Docker 28+.

---

## Documentation

Browse the full docs at **[iluvatarlabs.com/actuator](https://iluvatarlabs.com/actuator/docs/quickstart/)** or jump directly to a guide:

| Guide | Topic |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Installation, data formats, first training run, and reading the Verdict |
| [Desktop App & Web UI](docs/desktop.md) | Native app, Visual Pipeline Builder, Shrink a Model, remote GPU attach, and MCP |
| [Recipes & YAML Catalog](docs/recipes.md) | 89 recipes, presets, pre-run compatibility checks, engines, FSDP2, and distillation |
| [Reinforcement Learning & Agents](docs/rl.md) | GRPO, Async RL, built-in & OpenEnv / Verifiers / Harbor environments, and judges |
| [Agent Harnesses](docs/harness.md) | Co-optimizing models and harnesses, trace capture proxy, and offline repair |
| [Modular Compression & Export](docs/compress.md) | Dynamic GGUF, vLLM quantization, MLX, QAT, pruning, and [Export Guide](docs/export.md) |
| [Actuator University](docs/university/index.md) | Hands-on tutorials across post-training, life sciences, safety, and compression |
| [Cloud GPUs & Docker](docs/cloud.md) | Docker, RunPod, Modal, Hugging Face Jobs, Colab, and SSH GPU boxes |
| [CLI & Reference Hub](docs/usage.md) | Complete CLI command index, [Python SDK](docs/python-sdk.md), and [Changelog](CHANGELOG.md) |

---

## License

Actuator ships as two open-source packages:

- **`actuator-train`** (CLI, Python SDK, training engines, and recipes): [Apache-2.0](LICENSE)
- **`actuator-studio`** (`actuator ui`, `actuator serve`, and the Desktop App): [AGPL-3.0-only](COPYING)

See [NOTICE](NOTICE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) for details. Models you train with Actuator follow your base model's license and your own data.
