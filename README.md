# Actuator

**Fine-tune any language or vision model on your own data, on your own hardware, and know immediately whether it actually got better.**

> *“The first principle is that you must not fool yourself—and you are the easiest person to fool.”*
> — Richard Feynman

| World's fastest end-to-end | World's best trained models | World's easiest — with full optionality |
| --- | --- | --- |
| Single-process training and evaluation with Actuator's model-agnostic Triton kernels, FSDP2 scaling, native Apple Silicon MLX, and vLLM RL — fitting 7B–8B QLoRA comfortably on 8–16 GB GPUs and free Colab GPUs. | Verified defaults across SFT (LoRA/QLoRA), DPO, GRPO, and Apple Silicon MLX — plus configurable recipes for Vision, KTO/ORPO, Distillation, and Reward training — backed by an honest **Before/After Verdict** (paired statistics + EOS/repetition checks + side-by-side replies) and optional ML-native preservation control. | Start with the **Desktop App** (Windows, macOS, Linux), **Web UI**, **1-click Colab notebooks**, **1-command CLI**, or **Python SDK** — and tune every lever underneath, including swapping `--engine actuator \| unsloth \| trl \| mlx`. |

---

## Free 1-Click Colab Notebooks

Try Actuator right now on a **free 15 GB Colab GPU** — zero setup, instant Before/After Verdict, side-by-side replies from the original and trained models, and GGUF / Ollama export. See all 12 notebooks in [notebooks/](notebooks/README.md).

| Task & Model | Method | Free Colab GPU | Launch |
| --- | --- | --- | --- |
| **Launch Actuator Studio UI** on Free Colab | Visual Web UI (SFT / DPO / Docs → Q&A) | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/00-actuator-studio-colab.ipynb) |
| **Qwen3-4B** on your own Q&A data | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb) |
| **Llama-3.1-8B Instruct** + instant Verdict | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/02-llama3.1-8b-sft-qlora.ipynb) |
| **Gemma 4 E2B** (fused logit softcapping) | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/03-gemma4-e2b-sft-qlora.ipynb) |
| **Qwen3.5-4B** hybrid linear-attention | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/04-qwen3.5-4b-sft-qlora.ipynb) |
| **Gemma 4 E2B Vision** on images + captions | Multimodal SFT | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/05-vision-sft-gemma4.ipynb) |
| **Preference Alignment** (`chosen` / `rejected`) | DPO (safe LR) | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/06-dpo-alignment.ipynb) |
| **GSM8K Math Reasoning** (`math-verify`) | 1-GPU GRPO RL | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb) |
| **Agentic Tool-Use & Python Execution** | Multi-Turn RL | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/08-grpo-tool-calling.ipynb) |
| **PDFs, Markdown & Docs → Private Model** | Docs → Q&A → Ollama | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb) |
| **Remove Refusals & SLERP Merge** | `heretic` + `mergekit` | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/11-abliterate-and-merge.ipynb) |
| **Swap Engines + KL Preservation Control** | `actuator` \| `unsloth` \| `trl` | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/12-engine-comparison-and-control.ipynb) |

---

## Install

### Option A: Desktop App (Point-and-Click — Windows, macOS, Linux)

Download the native **Actuator Desktop** installer (`.exe` for Windows, `.dmg` for Apple Silicon Macs, `.deb` / `.AppImage` for Linux) from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest), or read the [Desktop & Web UI Guide](docs/desktop.md). No terminal needed: drop in files or PDFs, click **Start Training**, read the Verdict, compare answers live, and export to Ollama.

### Option B: Python (`pip` or `uv`, Python 3.11+)

```bash
# Create a virtual environment (Python 3.11 or 3.12 recommended)
python3 -m venv .venv && source .venv/bin/activate

# NVIDIA GPU (Linux / WSL2) — Apache-2.0 core + AGPL-3.0 Studio Web UI
pip install "actuator-train[cuda,app]"

# Apple Silicon Mac (native MLX training + evaluation)
pip install "actuator-train[mlx,app]"

# Core CLI and Python SDK only (pure Apache-2.0, without Studio)
pip install "actuator-train[cuda]"   # or "actuator-train[mlx]"

# Or install isolated as a CLI tool with uv
uv tool install --python 3.12 "actuator-train[cuda,app]"
```

The `[cuda]` lines install PyTorch's CUDA 13 build, which needs an NVIDIA driver that supports CUDA 13 (version 580 or newer). With an older driver, or when installing from a clone of this repository, run `sh scripts/install.sh --source .`: it detects your hardware, picks the PyTorch build that fits it, and installs both packages plus the GGUF export tools.

> **Two packages on PyPI:** The core package is `actuator-train` (**Apache-2.0**; CLI `actuator`, Python import `import actuator`). Actuator Studio (`actuator ui`, `actuator serve`) ships separately as `actuator-studio` (**AGPL-3.0-only**), pulled in automatically by `actuator-train[app]` or installed directly with `pip install actuator-studio`.

Add optional capabilities anytime without reinstalling your environment (append extras inside `actuator-train[...]`): `[rl]` (vLLM + agentic RL), `[documents]` (PDF/DOCX to Q&A), `[unsloth]` (Unsloth engine), `[merge]` (mergekit), `[app]` (pulls in `actuator-studio` for `actuator ui` / `actuator serve`). Refusal removal (`actuator abliterate`) and vLLM export (`actuator export --vllm`) run heretic and llm-compressor from environments of their own beside Actuator: the desktop app installs them as add-ons, and the guided installer makes an Actuator environment that has them (`sh scripts/install.sh --source . --with-heretic --with-llmcompressor` from a clone), whose `actuator` you then run.

---

## Quick Start (3 Ways)

### 1. Visual Web UI or Desktop App

```bash
actuator ui
```

Opens Actuator's screens in your browser. Drop in JSONL, CSV, Parquet or text files, name a Hugging Face dataset, or have questions and answers written from your PDFs and documents; watch the run as it trains; read the Verdict; chat with your model beside the original; and export it to Ollama or Hugging Face. To train on a GPU computer from your laptop, see [Train on Another Computer](docs/desktop.md#5-train-on-another-computer).

### 2. One-Command CLI

```bash
# Train any model on your data (auto-detects format, hardware, and method)
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-data

# Compare your trained model side-by-side against the original
actuator chat runs/my-data --compare

# Export to auto-judged GGUF (merges a LoRA adapter first; fetches llama.cpp's tools on first use,
# on Linux, Apple Silicon Macs, or Windows)
actuator export runs/my-data --gguf --out my-model-gguf

# Have Ollama installed? Add --ollama <name> to add the model to it too:
# actuator export runs/my-data --gguf --ollama my-model --out my-model-gguf
# ollama run my-model
```

### 3. Python SDK

```python
import actuator

run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",      # "fast" | "balanced" | "best" | "low-memory"
    # engine="unsloth",     # optional; by default the one for this computer: "actuator" on NVIDIA, "mlx" on a Mac
)
print(run.verdict.summary)
print(run.chat("What is your refund policy?"))
run.export(gguf="q4_k_m", out="my-model-gguf")   # add ollama="my-model" if Ollama is installed
```

---

## The Verdict: Proof That Your Model Actually Improved

Every training run holds back an unseen slice of your data, scores the original model and your trained model on it row by row, tests the difference with paired statistics, checks greedy replies for repetition loops and clean endings, and prints an honest plain-English Verdict. For a LoRA run on an NVIDIA GPU both are scored inside the training process (the adapter switched off, then on), so no second model is loaded. This is the end of what the CLI command above printed on a Linux computer with an NVIDIA graphics card, for a 300-example file of prompts and answers; a Mac prints the same lines with its own numbers, and saves the model in `runs/my-data/export-native`:

```text
Result    On the 30 examples you held back, token-fit (NLL) improved on 30 and worsened on 0 (mean NLL change -3.714); that is a real token-fit improvement, and all 5 checked greedy replies stopped cleanly without repetition loops (NLL measures token fit on reference answers, not open-ended answer quality).
Saved     runs/my-data/export-adapter (your model)
Next      actuator chat runs/my-data
          AutoModelForCausalLM.from_pretrained('runs/my-data/export-adapter') loads it
          actuator explain runs/my-data --plain   (how the run went, in plain words)
```

- **Fast by default (`--eval fast`):** Scoring in the same run, plus greedy replies checked for repetition loops and clean endings, so a model that loops is caught even when its loss went down. `actuator explain runs/my-data` shows the paired tests behind the sentence (Wilcoxon signed-rank p-values and a paired bootstrap 95% interval).
- **Advisory by default:** Always saves your model and lets you chat with it; add `--strict-gate` in CI/production pipelines to block the export (exit code 2) when the trained model did measurably worse or its greedy replies failed the loop and clean-ending checks.
- **Opt-in rigor when you want it:** `--eval strict` (scores the saved model again in a fresh process, as it will be used), `--eval judge:<model>` (blind position-swapped pairwise LLM judge), `--canary` (48-prompt general-capability forgetting check, beside the default check; on a Mac the run trains with the general engine to make it), or `--no-eval` (trains on every row, with no evaluation).

---

## Measured Benchmarks (Matched PyTorch)

Measured head-to-head against **Unsloth `2026.11.9` + `xformers 0.0.35`** on the same PyTorch stack (`torch 2.13.0+cu130`), single **NVIDIA RTX 3090 24 GB**, `256 steps`, 3-seed medians, matched hyperparameters and dataset (`Alpaca` SFT), and identical adapted LoRA layer counts (single GPU process; `<2%` VRAM deltas counted as ties):

| Workload (256 steps, 3-seed median) | Unsloth `2026.11.9` (`--no-eval`) (Wall / Step / VRAM) | Actuator `--no-eval` (Wall / Step / VRAM) | Actuator `--eval fast` (with Verdict + EOS check) |
| --- | --- | --- | --- |
| **`Qwen3-4B` QLoRA SFT** | 312.9s / 0.811s / 3,259 MiB | **301.5s (-3.6%)** / 0.819s (+1.0%) / **3,038 MiB (-6.8%)** | 355.8s (+13.7%, includes Verdict) / 0.820s / **3,038 MiB (-6.8%)** |
| **`Qwen3-4B` LoRA SFT** | 289.1s / 0.706s / 8,401 MiB | **268.2s (-7.2%)** / **0.688s (-2.6%)** / 8,384 MiB (tie) | 314.7s (+8.9%, includes Verdict) / **0.687s (-2.7%)** / 8,384 MiB (tie) |
| **`Qwen2.5-7B-Instruct` QLoRA SFT** | 518.6s / 1.380s / 6,265 MiB | **512.1s (-1.2%)** / 1.417s (+2.7%) / **6,075 MiB (-3.0%)** | 565.7s (+9.1%, includes Verdict) / 1.424s / **6,075 MiB (-3.0%)** |

*Where Actuator wins and where the trade-offs sit: Actuator finishes faster end-to-end with `--no-eval` on all three SFT workloads (`-1.2%` to `-7.2%`) and uses less VRAM (or ties within 2%) on every matched workload, while `--eval fast` adds `+8.9%` to `+13.7%` wall-clock to compute the paired Before/After Verdict and EOS/repetition check (and `Qwen2.5-7B-Instruct` QLoRA steady step is `+2.7%` slower). Matched DPO results are omitted here until adapter-count parity is re-verified on the matched PyTorch stack. Earlier release benchmarks live in [CHANGELOG.md](CHANGELOG.md).*

---

## Everything in One Post-Training Stack

- **Model-Agnostic Engine:** Discovers decoder layers, norms, and Gemma-style logit softcapping directly from module traits and `config.json`. Runs across Llama, Qwen3, Qwen3.5, Gemma 4, Mistral, MoE, and Vision architectures without family whitelists — and lets you swap `--engine unsloth`, `trl`, or `mlx` with one flag.
- **Every Method:** SFT (LoRA, QLoRA, full weights), Vision-Language SFT, Preference Alignment (DPO, KTO, ORPO), Reinforcement Learning (1-GPU colocated QLoRA GRPO + multi-GPU decoupled Async GRPO), On-Policy & Off-Policy Distillation, Reward Models, Model Merging (`mergekit`), and Refusal Removal (`heretic`).
- **Agentic RL & Environments:** Six built-in zero-config environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`), native Prime Intellect `verifiers` support (`vf:<env>`), Harbor Docker coding sandboxes (`harbor:<dataset>`), and first-class LLM-as-a-judge rewards (`--reward judge:<model>`).
- **29 Production YAML Recipes:** Ready-to-run training configs from 3B to 70B FSDP2 in [recipes/catalog/](recipes/catalog/README.md), browseable with `actuator recipes list` and `actuator recipes fetch <id>`.
- **Optional ML-Native Closed-Loop Control:** Strictly optional PyTorch/TRL hooks with zero calibration passes — gradient NaN/ZClip safety guard, live-batch KL preservation anchor (`--preserve-kl`), replay mixing (`--replay-mix`), adaptive KL steering (`--adaptive-kl`), and dev-set early stopping (`--early-stop`).
  - *Honest note on catastrophic forgetting:* In our 2-seed `Qwen2.5-7B-Instruct` LoRA SFT study (541-prompt `ifeval`), Tight Adaptive KL prevents forgetting vs. default `lr=2e-4` (`+72` hits, `p = 1.76e-8`), but plain lower LR (`5e-5`) strictly dominates current Adaptive KL on short 64-step SFT (`-5.1 GiB` VRAM, `32%` faster) — see the full numbers and root cause in [docs/forgetting-study.md](docs/forgetting-study.md).
- **Deploy Anywhere:** Auto-judged GGUF (`q4_k_m`, `q5_k_m`, `q8_0`, `--imatrix`) + Ollama, vLLM (`FP8_DYNAMIC`, `W4A16`), MLX, `torchao`, unmerged LoRA adapters, and Hugging Face Hub push with auto-generated model cards.

On an Apple Silicon Mac, the Mac engine cannot apply the closed-loop control flags, `--early-stop`, `--select-best`, `--canary` or a probe-pack check: a run that asks for one trains with the general engine instead and says so, and a run that names the Mac engine (`--engine mlx`) with one is refused before anything is downloaded.

---

## Documentation

Browse the documentation at **[iluvatarlabs.com/actuator/docs/quickstart](https://iluvatarlabs.com/actuator/docs/quickstart/)** or jump directly to any guide:

| Guide | What You'll Learn |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Install, data formats, first training run, reading the Verdict, and resuming checkpoints |
| [Recipes & YAML Catalog](docs/recipes.md) | Using the 29 production YAML configs, presets, engines, multi-GPU FSDP2, and ML-native control |
| [Reinforcement Learning & Agents](docs/rl.md) | 1-GPU GRPO, multi-GPU Async RL, `vf:` verifiers, Harbor containers, and LLM-as-a-judge rewards |
| [Export, Quantize & Transform](docs/export.md) | Auto-judged GGUF/Ollama, vLLM FP8/W4A16, MLX, `actuator merge`, `actuator abliterate`, and Hub push |
| [Desktop App & Web UI](docs/desktop.md) | Cross-platform Tauri 2 desktop app, instant Compare Chat, PDF-to-model workflow, and remote GPU attach |
| [Python SDK & Automation](docs/python-sdk.md) | `actuator.train()`, `actuator.run()`, FastAPI SSE API, exit codes, and `actuator agent-docs` |
| [Catastrophic Forgetting Study](docs/forgetting-study.md) | 2-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study (Adaptive KL vs. plain baselines) |
| [Full Navigation Hub](docs/usage.md) | Complete CLI verb index and links to every reference page |
| [Changelog](CHANGELOG.md) | Release history (`v0.2.0` through `v0.2.5`) and verified benchmarks |

---

## License

Actuator is open source across two Python packages. The core package (`actuator-train`: command line, Python SDK, training engines, and recipes) is licensed under [Apache-2.0](LICENSE) with no AGPL files. Actuator Studio (`actuator-studio`: the web interface and local server behind `actuator ui` / `actuator serve`, installed directly or via `actuator-train[app]`) and the desktop app are licensed under [AGPL-3.0-only](COPYING). [NOTICE](NOTICE) lists which folders are which, and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) lists third-party data and libraries that keep their own licenses.

Neither license covers the models you train with Actuator: those follow the base model's license and your data.
