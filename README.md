# Actuator

**Fine-tune any language or vision model on your own data, on your own hardware, and know immediately whether it actually got better.**

> *“The first principle is that you must not fool yourself—and you are the easiest person to fool.”*
> — Richard Feynman

| World's fastest end-to-end | World's best trained models | World's easiest — with full optionality |
| --- | --- | --- |
| Single-process training and evaluation with Actuator's model-agnostic Triton kernels, FSDP2 scaling, native Apple Silicon MLX, and vLLM RL — fitting 7B–8B QLoRA comfortably on 8–16 GB GPUs and free Colab GPUs. | Coherent, validated defaults across SFT, Vision, DPO/KTO/ORPO, GRPO, and Distillation, backed by an honest **Before/After Verdict** (paired statistics + EOS/repetition checks + side-by-side replies) and optional ML-native preservation control. | Start with the **Desktop App** (Windows, macOS, Linux), **Web UI**, **1-click Colab notebooks**, **1-command CLI**, or **Python SDK** — and tune every lever underneath, including swapping `--engine actuator \| unsloth \| trl \| mlx`. |

---

## Free 1-Click Colab Notebooks

Try Actuator right now on a **free 15 GB Colab GPU** — zero setup, instant Before/After Verdict, interactive Compare Chat, and 1-click GGUF / Ollama export. See all 12 notebooks in [notebooks/](notebooks/README.md).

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

Download the lightweight native **Actuator Desktop** installer (`.exe` for Windows — 1.8 MB, `.dmg` for Apple Silicon macOS — 4.0 MB, `.deb` / `.AppImage` for Linux) from [GitHub Releases](https://github.com/IluvatarLabs/actuator/releases/latest), or read the [Desktop & Web UI Guide](docs/desktop.md). No terminal needed: drop files or PDFs, click **Train**, read the Verdict, compare answers live, and export to Ollama.

### Option B: Python (`pip` or `uv`)

```bash
# NVIDIA GPU (Linux / WSL2)
pip install "actuator[cuda] @ git+https://github.com/IluvatarLabs/actuator.git"

# Apple Silicon Mac (native MLX training + evaluation)
pip install "actuator[mlx] @ git+https://github.com/IluvatarLabs/actuator.git"

# Or install isolated as a CLI tool with uv
uv tool install "actuator[cuda] @ git+https://github.com/IluvatarLabs/actuator.git"
```

Add optional capabilities anytime without reinstalling your environment (append extras inside `actuator[...]`): `[rl]` (vLLM + agentic RL), `[documents]` (PDF/DOCX to Q&A), `[unsloth]` (Unsloth engine), `[merge]` (mergekit), `[heretic]` (refusal removal), `[vllm-export]` (FP8 / W4A16), `[app]` (Web UI). Prefer a guided hardware-detected install? Run `sh scripts/install.sh`.

---

## Quick Start (3 Ways)

### 1. Visual Web UI or Desktop App

```bash
actuator ui
```

Opens locally in your browser (or connect to a remote GPU box over SSH/LAN). Drop JSONL, CSV, Parquet, PDFs, or a Hugging Face dataset, watch live loss and GPU metrics stream in real time, inspect the Verdict, chat side-by-side against the original model in 0 seconds, and export to Ollama or Hugging Face.

### 2. One-Command CLI

```bash
# Train any model on your data (auto-detects format, hardware, and method)
actuator train my-data.jsonl --model Qwen/Qwen3-4B

# Compare your trained model side-by-side against the original
actuator chat runs/my-data/export-native --compare

# Export to auto-judged GGUF and register directly in Ollama
actuator export runs/my-data/export-native --gguf --ollama my-model --out my-model-gguf
ollama run my-model
```

### 3. Python SDK

```python
import actuator

run = actuator.train(
    data="my-data.jsonl",
    model="Qwen/Qwen3-4B",
    preset="balanced",      # "fast" | "balanced" | "best" | "low-memory"
    engine="actuator",      # "actuator" | "unsloth" | "trl" | "mlx"
)
print(run.verdict.summary)
print(run.chat("What is your refund policy?"))
run.export(gguf="q4_k_m", ollama="my-model", out="my-model-gguf")
```

---

## The Verdict: Proof That Your Model Actually Improved

Every training run holds out an unseen slice of your data, scores the base model **before** training (`disable_adapter()`) and your trained model **after** training (`enable_adapter()`) in the exact same loaded process (~5–15 seconds, zero extra VRAM), and prints an honest plain-English Verdict:

```text
Verdict: IMPROVED (advisory pass)
  Held-out score: improved on 178 of 200 unseen examples (Wilcoxon p < 0.001, mean delta -0.34 nats, 95% CI [-0.41, -0.27])
  Generation check: 8/8 greedy samples terminated cleanly with EOS; 0 repetition loops detected.
```

- **Fast by default (`--eval fast`):** In-process scoring + greedy EOS/repetition-loop detection so broken looping models are caught immediately.
- **Advisory by default:** Always saves your model and lets you chat with it; add `--strict-gate` in CI/production pipelines to block exports on regression.
- **Opt-in rigor when you want it:** `--eval strict` (fresh-process serialized export check + SHA-256 receipt), `--eval judge:<model>` (blind position-swapped pairwise LLM judge), `--canary` (48-prompt general-capability forgetting check), or `--no-eval` (100% data, maximum raw speed).

---

## Everything in One Post-Training Stack

- **Model-Agnostic Engine:** Discovers decoder layers, norms, and Gemma-style logit softcapping directly from module traits and `config.json`. Runs across Llama, Qwen3, Qwen3.5, Gemma 4, Mistral, MoE, and Vision architectures without family whitelists — and lets you swap `--engine unsloth`, `trl`, or `mlx` with one flag.
- **Every Method:** SFT (LoRA, QLoRA, full weights), Vision-Language SFT, Preference Alignment (DPO, KTO, ORPO), Reinforcement Learning (1-GPU colocated QLoRA GRPO + multi-GPU decoupled Async GRPO), On-Policy & Off-Policy Distillation, Reward Models, Model Merging (`mergekit`), and Refusal Removal (`heretic`).
- **Agentic RL & Environments:** Six built-in zero-config environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`), native Prime Intellect `verifiers` support (`vf:<env>`), Harbor Docker coding sandboxes (`harbor:<dataset>`), and first-class LLM-as-a-judge rewards (`--reward judge:<model>`).
- **34 Production YAML Recipes:** Ready-to-run configs from 3B to 70B FSDP2 in [recipes/catalog/](recipes/catalog/README.md), browseable with `actuator recipes list` and `actuator recipes fetch <id>`.
- **Optional ML-Native Closed-Loop Control:** Strictly optional PyTorch/TRL hooks with zero calibration passes — gradient NaN/ZClip safety guard, live-batch KL preservation anchor (`--preserve-kl`), replay mixing (`--replay-mix`), adaptive KL/entropy steering, online RL zero-variance curriculum, and plateau early-stopping.
- **Deploy Anywhere:** Auto-judged GGUF (`q4_k_m`, `q5_k_m`, `q8_0`, `--imatrix`) + Ollama, vLLM (`FP8_DYNAMIC`, `W4A16`), MLX, `torchao`, unmerged LoRA adapters, and Hugging Face Hub push with auto-generated model cards.

---

## Documentation

Browse the live documentation site at **[iluvatarlabs.com/actuator](https://iluvatarlabs.com/actuator/)** or jump directly to any guide:

| Guide | What You'll Learn |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Install, data formats, first training run, reading the Verdict, and resuming checkpoints |
| [Recipes & YAML Catalog](docs/recipes.md) | Using the 34 production YAML configs, presets, engines, multi-GPU FSDP2, and ML-native control |
| [Reinforcement Learning & Agents](docs/rl.md) | 1-GPU GRPO, multi-GPU Async RL, `vf:` verifiers, Harbor containers, and LLM-as-a-judge rewards |
| [Export, Quantize & Transform](docs/export.md) | Auto-judged GGUF/Ollama, vLLM FP8/W4A16, MLX, `actuator merge`, `actuator abliterate`, and Hub push |
| [Desktop App & Web UI](docs/desktop.md) | Cross-platform Tauri 2 desktop app, instant Compare Chat, PDF-to-model workflow, and remote GPU attach |
| [Python SDK & Automation](docs/python-sdk.md) | `actuator.train()`, `actuator.run()`, FastAPI SSE API, exit codes, and `actuator agent-docs` |
| [Full Navigation Hub](docs/usage.md) | Complete CLI verb index and links to every reference page |

---

## License

Actuator is source-available under the PolyForm Noncommercial License 1.0.0, free for non-commercial use. See [LICENSE](LICENSE) and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md).
