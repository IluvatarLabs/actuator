# Actuator

**Fine-tune any language or vision model on your own data, on your own hardware, and know immediately whether it actually got better.**

> *“The first principle is that you must not fool yourself—and you are the easiest person to fool.”*
> — Richard Feynman

| World's fastest end-to-end | World's best trained models | World's easiest — with full optionality |
| --- | --- | --- |
| Single-process training and evaluation with Actuator's model-agnostic Triton kernels, FSDP2 scaling, native Apple Silicon MLX, and vLLM RL — fitting 7B–8B QLoRA comfortably on 8–16 GB GPUs and free Colab GPUs. | Coherent, validated defaults across SFT, Vision, DPO/KTO/ORPO, GRPO, and Distillation, backed by an honest **Before/After Verdict** (paired statistics + EOS/repetition checks + side-by-side replies) and optional ML-native preservation control. | Start with the **Desktop App** (Windows, macOS, Linux), **Web UI**, **1-click Colab notebooks**, **1-command CLI**, or **Python SDK** — and tune every lever underneath, including swapping `--engine actuator \| unsloth \| trl \| mlx`. |

---

## Free 1-Click Colab Notebooks

Try Actuator right now on a **free 15 GB Colab GPU** — zero setup, instant Before/After Verdict, side-by-side replies from the original and trained models, and GGUF / Ollama export. See all 12 notebooks in [notebooks/](notebooks/README.md).

| Task & Model | Method | Free Colab GPU | Launch |
| --- | --- | --- | --- |
| **Qwen3-4B** on your own Q&A data | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb) |
| **Llama-3.1-8B Instruct** + instant Verdict | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/02-llama3.1-8b-sft-qlora.ipynb) |
| **Gemma 4 E2B** (fused logit softcapping) | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/03-gemma4-e2b-sft-qlora.ipynb) |
| **Qwen3.5-4B** hybrid linear-attention | 4-bit QLoRA SFT | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/04-qwen3.5-4b-sft-qlora.ipynb) |
| **Gemma 4 E2B Vision** on images + captions | Multimodal SFT | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/05-vision-sft-gemma4.ipynb) |
| **Preference Alignment** (`chosen` / `rejected`) | DPO (safe LR) | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/06-dpo-alignment.ipynb) |
| **GSM8K Math Reasoning** (`math-verify`) | 1-GPU GRPO RL | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb) |
| **Agentic Tool-Use & Python Execution** | Multi-Turn RL | Yes (15 GB / 24 GB L4) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/08-grpo-tool-calling.ipynb) |
| **PDFs, Markdown & Docs → Private Model** | Docs → Q&A → Ollama | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb) |
| **Auto-Judged GGUF + Imatrix + Ollama** | Quantize & Export | Yes (15 GB) | [![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/10-gguf-ollama-export.ipynb) |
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

# NVIDIA GPU (Linux / WSL2)
pip install "actuator-train[cuda,app] @ git+https://github.com/IluvatarLabs/actuator.git"

# Apple Silicon Mac (native MLX training + evaluation)
pip install "actuator-train[mlx,app] @ git+https://github.com/IluvatarLabs/actuator.git"

# Or install isolated as a CLI tool with uv
uv tool install --python 3.12 "actuator-train[cuda,app] @ git+https://github.com/IluvatarLabs/actuator.git"
```

The `[cuda]` lines install PyTorch's CUDA 13 build, which needs an NVIDIA driver that supports CUDA 13 (version 580 or newer). With an older driver, use the guided installer: from a clone of this repository, `sh scripts/install.sh --source .` detects your hardware, picks the PyTorch build that fits it, and installs the GGUF export tools too.

> **PyPI:** Actuator's PyPI distribution name is `actuator-train` (the command stays `actuator` and the Python import stays `import actuator`). Once it is on PyPI, `pip install "actuator-train[cuda,app]"` and `pip install "actuator-train[mlx,app]"` work without the `@ git+...` part.

Add optional capabilities anytime without reinstalling your environment (append extras inside `actuator-train[...]`): `[rl]` (vLLM + agentic RL), `[documents]` (PDF/DOCX to Q&A), `[unsloth]` (Unsloth engine), `[merge]` (mergekit). `[app]` is the Web UI's server (`actuator ui`). Refusal removal (`actuator abliterate`) and vLLM export (`actuator export --vllm`) run heretic and llm-compressor from environments of their own beside Actuator: the desktop app installs them as add-ons, and the guided installer makes an Actuator environment that has them (`sh scripts/install.sh --source . --with-heretic --with-llmcompressor` from a clone), whose `actuator` you then run.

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
# on Linux or an Apple Silicon Mac; on Windows, export in WSL)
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

## Measured Benchmarks (`v0.2.0`)

Measured on a single **NVIDIA RTX PRO 6000 (96 GB)** against **Unsloth `2026.11.9`** at `64 steps` with matched hyperparameters, datasets (`Alpaca` / `UltraFeedback`), and adapted LoRA layer counts (medians across 3 seeds unless noted; single GPU process; `<2%` VRAM deltas counted as ties):

| Workload | Unsloth `2026.11.9` (Wall / Step / VRAM) | Actuator `--no-eval` (Wall / Step / VRAM) | Actuator `--eval fast` (with 200-row Verdict + EOS check) |
| --- | --- | --- | --- |
| **`unsloth/Qwen3-4B-Base` QLoRA** (3 seeds, 252 layers) | 178.0s / 0.692s / 4,306 MiB | **129.8s (-27.1%)** / **0.608s (-12.1%)** / **3,944 MiB (-8.4%)** | 184.9s / **0.606s (-12.5%)** / **4,030 MiB (-6.4%)** |
| **`unsloth/Llama-3.1-8B` QLoRA** (3 seeds, 224 layers) | 231.2s / 0.711s / 7,388 MiB | **204.3s (-11.6%)** / 0.703s (tie) / **7,146 MiB (-3.3%)** | 241.2s (+10.0s) / 0.700s (tie) / **7,184 MiB (-2.8%)** |
| **`unsloth/Qwen3-4B-Base` LoRA** (3 seeds, 252 layers) | 180.7s / 0.619s / 9,408 MiB | 206.2s\* / **0.514s (-16.9%)** / 9,230 MiB (tie) | **169.1s (-6.4%)** / **0.536s (-13.4%)** / 9,430 MiB (tie) |
| **`unsloth/gpt-oss-20b-BF16` LoRA** (1 seed, 144 layers) | 533.1s / 1.569s / 43,990 MiB | **511.7s (-4.0%)** / **1.090s (-30.5%)** / 44,238 MiB (tie) | 567.9s (+34.8s) / **1.025s (-34.6%)** / 44,162 MiB (tie) |
| **`Qwen/Qwen2.5-7B-Instruct` DPO** (3 seeds, 196 layers) | 394.1s / **2.960s** / 16,830 MiB | **370.1s (-6.1%)** / 3.354s (+13.3%) / 16,764 MiB (tie) | 574.6s (+180.5s) / 3.966s / 17,132 MiB (tie) |

\* *`Qwen3-4B` LoRA `--no-eval` warm low-load seed finished in 126.9s (-19.7%); two seeds saw cold compile or host CPU contention. `Qwen2.5-7B` DPO steady step and `--eval fast` overhead are open optimization targets.*

### Catastrophic Forgetting Study (`Qwen/Qwen2.5-7B-Instruct` LoRA SFT, 2 Seeds)

Fine-tuning `Qwen/Qwen2.5-7B-Instruct` on `Alpaca` (64 steps, default LoRA SFT at `lr=2e-4`) improves held-out Alpaca-256 NLL (`1.2428 → 0.9690`) but drops full **541-prompt `lm-eval 0.4.13` `ifeval`** accuracy by **-8.96 points** (`0.7338 → 0.6442`, pooled McNemar `p = 1.25e-13`). We compared Actuator's optional live-batch **Adaptive KL** head-to-head against plain hyperparameter baselines across **2 seeds (12 runs on RTX 3090 24 GB)**:

| Configuration | Setting | Alpaca-256 NLL (Mean ± SD) | 541-Prompt `ifeval` (Mean ± SD) | Pooled vs. Uncontrolled (`p`) | Peak VRAM |
| --- | --- | ---: | ---: | --- | ---: |
| **Untouched Base** | *(none)* | 1.2428 | **0.7338** (397/541) | baseline | — |
| **Uncontrolled SFT** | 64 steps, `lr=2e-4` | **0.9690 ± 0.0001** | 0.6442 ± 0.0144 | -8.96 pts vs. base (`1.25e-13`) | 15.5 GiB |
| **Lower LR (Plain)** | 64 steps, `lr=5e-5` | **0.9866 ± 0.0010** | **0.7126 ± 0.0039** | **+74 hits (`5.86e-8`) — Pareto best** | **15.5 GiB** |
| **Fewer Steps (Plain)** | 24 steps, `lr=2e-4` | 0.9817 ± 0.0010 | 0.6941 ± 0.0091 | +54 hits (`1.07e-5`) | 15.5 GiB |
| **Static KL (Plain)** | `--preserve-kl 2.0` | 1.0519 ± 0.0057 | 0.6987 ± 0.0000 | +59 hits (`8.57e-6`) | 20.6 GiB |
| **Balanced Adaptive KL** | `--preserve-kl 0.1 --adaptive-kl 0.15` | 0.9734 ± 0.0014 | 0.6553 ± 0.0170 | +12 hits (`0.261`, not sig.) | 20.6 GiB |
| **Tight Adaptive KL** | `--preserve-kl 0.2 --adaptive-kl 0.05` | 1.0327 ± 0.0124 | **0.7107 ± 0.0013** | **+72 hits (`1.76e-8`)** | 20.6 GiB |

**Honest takeaway:** Tight Adaptive KL reliably prevents forgetting versus default `lr=2e-4` (`p = 1.76e-8`) and outperforms strong static KL (`2.0`) on both axes, **but plain lower LR (`5e-5`) strictly dominates Tight Adaptive KL on short 64-step SFT** (matching `ifeval` at `p = 0.916` with significantly better Alpaca NLL, `-5.1 GiB` VRAM, and `32%` faster training), and Balanced Adaptive KL (which had slightly lower Alpaca NLL at `0.9734`) was not significant on `ifeval` across 2 seeds. Per-step telemetry traced the gap to unsmoothed single-micro-batch KL steering (`ema_alpha=1.0`, `factor=1.5`) causing mid-run KL weight overshoots; fixing step-mean EMA smoothing and chunked KL is a `v0.3` engineering target. See historical `v0.2.0` notes in [docs/releases/v0.2.0.md](docs/releases/v0.2.0.md).

---

## Everything in One Post-Training Stack

- **Model-Agnostic Engine:** Discovers decoder layers, norms, and Gemma-style logit softcapping directly from module traits and `config.json`. Runs across Llama, Qwen3, Qwen3.5, Gemma 4, Mistral, MoE, and Vision architectures without family whitelists — and lets you swap `--engine unsloth`, `trl`, or `mlx` with one flag.
- **Every Method:** SFT (LoRA, QLoRA, full weights), Vision-Language SFT, Preference Alignment (DPO, KTO, ORPO), Reinforcement Learning (1-GPU colocated QLoRA GRPO + multi-GPU decoupled Async GRPO), On-Policy & Off-Policy Distillation, Reward Models, Model Merging (`mergekit`), and Refusal Removal (`heretic`).
- **Agentic RL & Environments:** Six built-in zero-config environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`), native Prime Intellect `verifiers` support (`vf:<env>`), Harbor Docker coding sandboxes (`harbor:<dataset>`), and first-class LLM-as-a-judge rewards (`--reward judge:<model>`).
- **31 Production YAML Recipes:** Ready-to-run configs from 3B to 70B FSDP2 in [recipes/catalog/](recipes/catalog/README.md), browseable with `actuator recipes list` and `actuator recipes fetch <id>`.
- **Optional ML-Native Closed-Loop Control:** Strictly optional PyTorch/TRL hooks with zero calibration passes — gradient NaN/ZClip safety guard, live-batch KL preservation anchor (`--preserve-kl`), replay mixing (`--replay-mix`), adaptive KL steering (`--adaptive-kl`), and dev-set early stopping (`--early-stop`).
- **Deploy Anywhere:** Auto-judged GGUF (`q4_k_m`, `q5_k_m`, `q8_0`, `--imatrix`) + Ollama, vLLM (`FP8_DYNAMIC`, `W4A16`), MLX, `torchao`, unmerged LoRA adapters, and Hugging Face Hub push with auto-generated model cards.

On an Apple Silicon Mac, the Mac engine cannot apply the closed-loop control flags, `--early-stop`, `--select-best`, `--canary` or a probe-pack check: a run that asks for one trains with the general engine instead and says so, and a run that names the Mac engine (`--engine mlx`) with one is refused before anything is downloaded.

---

## Documentation

Browse the documentation at **[iluvatarlabs.com/actuator/docs/quickstart](https://iluvatarlabs.com/actuator/docs/quickstart/)** or jump directly to any guide:

| Guide | What You'll Learn |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Install, data formats, first training run, reading the Verdict, and resuming checkpoints |
| [Recipes & YAML Catalog](docs/recipes.md) | Using the 31 production YAML configs, presets, engines, multi-GPU FSDP2, and ML-native control |
| [Reinforcement Learning & Agents](docs/rl.md) | 1-GPU GRPO, multi-GPU Async RL, `vf:` verifiers, Harbor containers, and LLM-as-a-judge rewards |
| [Export, Quantize & Transform](docs/export.md) | Auto-judged GGUF/Ollama, vLLM FP8/W4A16, MLX, `actuator merge`, `actuator abliterate`, and Hub push |
| [Desktop App & Web UI](docs/desktop.md) | Cross-platform Tauri 2 desktop app, instant Compare Chat, PDF-to-model workflow, and remote GPU attach |
| [Python SDK & Automation](docs/python-sdk.md) | `actuator.train()`, `actuator.run()`, FastAPI SSE API, exit codes, and `actuator agent-docs` |
| [Full Navigation Hub](docs/usage.md) | Complete CLI verb index and links to every reference page |

---

## License

Actuator is open source. The core (the command line, the Python SDK, the training engines and the recipes) is licensed under [Apache-2.0](LICENSE). Actuator Studio (the web interface and the local server behind it) and the desktop app are licensed under [AGPL-3.0](COPYING). [NOTICE](NOTICE) lists which folders are which, and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) the sample data that keeps its own license.

Neither license covers the models you train with Actuator: those follow the base model's license and your data.
