# Actuator

**Train, compress, verify, and ship any language or vision model on your own data and hardware — and know immediately whether it actually got better.**

> *“The first principle is that you must not fool yourself—and you are the easiest person to fool.”*
> — Richard Feynman

| World's fastest end-to-end | World's best trained & compressed models | Composable Lego blocks — or 1-click recipes |
| --- | --- | --- |
| Single-process training and evaluation with Actuator's model-agnostic Triton kernels, FSDP2 scaling, native Apple Silicon MLX, and vLLM RL — fitting 7B–8B QLoRA comfortably on 8–16 GB GPUs and free Colab GPUs. | Verified defaults across SFT, DPO, GRPO, and Apple Silicon MLX plus full-stack compression (Dynamic GGUF, vLLM `llm-compressor`, Apple Silicon MLX DWQ/GPTQ/AWQ) — backed by honest **Before/After** and **Quantized Verdicts**. | Snap together modular blocks (train, rotate, prune, quantize, judge) with automatic pre-load compatibility checks, or run a preconfigured recipe through the **Desktop App**, **Web UI**, **Colab notebooks**, **CLI**, or **Python SDK**. |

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

Add optional capabilities anytime without reinstalling your environment (append extras inside `actuator-train[...]`): `[openenv]` (lightweight OpenEnv WebSocket/HTTP client), `[rl]` (vLLM + Verifiers + OpenEnv), `[harbor]` (Docker container coding task sets), `[proxy]` (standalone 4-dialect local BYO-agent capture proxy across OpenAI, Anthropic, and Google), `[harness]` (agent-harness tasks, optimizers, and safety guard — Linux + Docker 28+, Python 3.12+), `[science]` (scientific math/chemistry/provenance verifiers), `[documents]` (PDF/DOCX to Q&A), `[merge]` (mergekit), `[app]` (pulls in `actuator-studio` for `actuator ui` / `actuator serve`). Native refusal removal (`actuator abliterate`) runs directly inside Actuator (with optional `heretic` backend), while `heretic`, vLLM export (`actuator export --vllm`, via `llm-compressor`), and the Unsloth engine (`--engine unsloth`) run in isolated environments of their own beside Actuator: the desktop app installs add-ons with one click, and the guided installer makes an Actuator environment that has them (`sh scripts/install.sh --source . --with-heretic --with-llmcompressor --with-unsloth` from a clone), whose `actuator` you then run.

---

## Quick Start (3 Ways)

### 1. Visual Web UI or Desktop App

```bash
actuator ui
```

Opens Actuator's screens in your browser. Drop in JSONL, CSV, Parquet or text files, name a Hugging Face dataset, or have questions and answers written from your PDFs and documents; watch the run as it trains; read the Verdict; chat with your model beside the original; shrink any model to fit target memory in **Shrink a Model**; and export it to Ollama, vLLM, Apple Silicon MLX, or Hugging Face, or **Download** the exported files to the computer you are browsing from (on Colab, or from a GPU server). To train on a GPU computer from your laptop, see [Train on Another Computer](docs/desktop.md#5-train-on-another-computer).

### 2. One-Command CLI

```bash
# Train any model on your data (auto-detects format, hardware, and method)
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-data

# Compare your trained model side-by-side against the original
actuator chat runs/my-data --compare

# Export to auto-judged Dynamic GGUF sized for an 8 GB VRAM + KV-cache budget
# (merges a LoRA adapter first; fetches llama.cpp's tools on first use)
actuator export runs/my-data --gguf --target-vram 8GB --kv-quant q8_0 --imatrix --out my-model-gguf

# Or shrink any Hugging Face or local model with a preconfigured pipeline recipe
actuator run compress/local-agent-8gb --model Qwen/Qwen3-8B --data cal.jsonl --eval-data eval.jsonl --out runs/qwen3-8b-8gb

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

## Agents & Harnesses

Make an AI agent better at tasks that check themselves — online inside containers, offline from captured agent sessions, or natively on Apple Silicon. Pick a pinned agent harness (**Pi**, **OpenCode**, **Hermes** or **Codex**) and choose what to improve: **the model** (a LoRA adapter trained inside the harness), **the harness** (its instructions and skills, rewritten by a reflection model while the model stays as it is), or **both, in turns** (with a matched-budget weights-only comparison arm). You can also record your own agent sessions with `actuator proxy start` (4-dialect local capture across OpenAI Chat/Responses, Anthropic, and Google with `0600` SQLite WAL storage and pre-write secret redaction), import 8 trace formats for localized single-turn repair (`trace_repair` → `trace_sft`) or offline skill consolidation (`skillopt_sleep`), score rollouts with position-debiased relative group judging (`judge:group:<model>`), or train 4-bit affine LoRA harness adapters directly on Apple Silicon MLX without containers. Container task rollouts run on **Linux with Docker 28 or newer** in an isolated offline sandbox with no internet or host access (reaching only the model through Actuator's authenticated relay container), each task's own check is screened before anything trains (with a pre-screened verifier hygiene seed pack bundled for the default task set), and the run ends with a paired Verdict on tasks held back from all of it. On macOS and Windows, agent-task container runs are cleanly refused; regular training, non-container SFT/DPO/GRPO, offline trace repair / SkillOpt-Sleep, `actuator proxy`, and Apple Silicon MLX harness-adapter training run natively.

```bash
pip install "actuator-train[harness]"                   # Linux + Docker 28+, Python 3.12+; add cuda,rl to train on NVIDIA
pip install "actuator-train[proxy]"                     # standalone 4-dialect local BYO-agent capture proxy (Linux/macOS/Windows)
actuator recipes list --category harness                # 11 ready-made agent-harness, trace, MLX & Company Brain recipes
actuator run harness/harness-only-gepa --dry-run        # improve the harness (Linux + Docker 28+)
actuator proxy start --upstream http://127.0.0.1:8000   # record local agent sessions into 0600 SQLite WAL
```

In the app, choose **New Training Run → Agent Tasks** for a guided form, or **Build a Pipeline** to snap modular blocks together visually with live compatibility/order checks, one-click **Fix Order Automatically**, native SVG Verdict charts (Arm Progression, Token-Budget Efficiency Curve, and Effort Frontier), and verified **Download Bundle (.zip)** export (on macOS or Windows, connect to a Linux host via **Train on Another Computer** for container tasks). Everything else is in the [Agent Harnesses guide](docs/harness.md).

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

- **Fast by default (`--eval fast`):** Scoring in the same run, plus greedy replies checked for repetition loops and clean endings, so a model that loops is caught even when its loss went down. `actuator explain runs/my-data` shows the paired tests behind the sentence (Wilcoxon signed-rank p-values, a paired bootstrap 95% interval, and tokenizer-invariant `bits_per_byte`).
- **Advisory by default:** Always saves your model and lets you chat with it; add `--strict-gate` in CI/production pipelines to block the export (exit code 2) when the trained model did measurably worse or its greedy replies failed the loop and clean-ending checks.
- **Opt-in rigor when you want it:** `--eval strict` (scores the saved model again in a fresh process, as it will be used), `--eval judge:<model>` (blind position-swapped pairwise LLM judge), `--canary` (48-prompt general-capability forgetting check, beside the default check; on a Mac the run trains with the general engine to make it), `eval.integrity_audit` (post-eval trajectory shortcut audit), `actuator eval RUN --regrade` (zero-GPU re-scoring of saved held-out answers with another verifier, plus per-group `eval_name` stats), or `--no-eval` (trains on every row, with no evaluation).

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

## Everything in One Modular Post-Training Stack

Snap together only the building blocks you need — or start from a preconfigured YAML recipe where compatible blocks and stage order are already wired for you:

- **Model-Agnostic Engine (TRL 1.19 + Fused Output Layer Fastpath):** Discovers decoder layers, norms, and Gemma-style logit softcapping directly from module traits and `config.json`. Runs across Llama, Qwen3, Qwen3.5, Gemma 4, Mistral, MoE, and Vision architectures without family whitelists — with per-module Triton kernels kept active under FSDP2 and an isolated `--engine unsloth` environment (`--with-unsloth` / Studio add-on) alongside `trl` and `mlx`.
- **Pre-Run Compatibility Checks & One-Click Fixes:** Before downloading weights or allocating GPU memory, `actuator validate`, `--dry-run`, and Studio's Run Preview check block combinations, optimizer numerics, engine constraints, and canonical stage order — refusing conflicting setups loudly with plain-English remedies (and one-click fix buttons in Studio).
- **Every Method + Embeddings/Rerankers, On-Policy Distillation & Agent Harnesses:** SFT (LoRA, QLoRA, continued pretraining, full weights), Vision-Language SFT, **Modular Embeddings & Rerankers (`--goal embed`, `--goal rerank` with MNRL, GradCache, CoSENT, AnglE, Matryoshka truncation, and query-grouped MRR@10/NDCG@10 Verdict)**, Preference Alignment (DPO with 17 TRL loss variants, KTO, ORPO, SimPO), Safety Alignment, Topic Abliteration, Single-GPU Circuit Breakers & GRAFT gradient routing (`--preserve-safety`, `--goal circuit-breaker`, `--mode overrefusal|topic|refusal`), Reinforcement Learning (1-GPU colocated QLoRA GRPO, multi-GPU decoupled Async GRPO with per-reward balancing and merge-aware BF16 LoRA, and backpropagation-free Evolution Strategies `--goal es`), Agent Harnesses & Co-Optimization (`--harness`, `--harness-opt`, `--coopt alternating`), **On-Policy & Off-Policy Distillation (`SDFT`, `--goal sdpo`, `--goal mopd` multi-server async distillation, named multi-teacher `teacher_models`, plus opt-in `TRSD` trust-region stabilization, `SKALD` abstract skill-card teacher views, and `Uni-MOPD` specialist-adapter warm-start)**, Reward Models, Model Merging (`mergekit`, `--lora-soup`, `--super-adapter`), Model Diff (`actuator diff`), and Bidirectional Activation Steering (`actuator steer`).
- **Long-Context Conversion (`actuator convert`):** Rebuilds a dense model with linear-attention layers whose memory stays one fixed size however long a conversation grows (a 28-layer model keeps every fourth attention layer: about 4× less memory for a long conversation), on published recipes, then holds the result back from export unless it still chats like the original, remembers a number hidden in long texts as well as the original does, and does no measurably worse on your own examples. Practical with an NVIDIA GPU (tested on Linux); a Mac or a processor can only try the steps on a tiny budget.
- **Open Environments, Scientific Verifiers & Anti-Hacking RL:** Eleven built-in zero-config environments (`env:math-verify`, `env:python-exec`, `env:json-schema`, `env:tool-call`, `env:sql-exec`, `env:format-follow`, `env:countdown-code`, plus `[science]` verifiers `env:sci-math`, `env:sci-chem`, `env:sci-code`, `env:sci-provenance`), lightweight native **OpenEnv (`openenv:`)**, Prime Intellect **Verifiers (`vf:`)**, **Harbor (`harbor:`)** Docker coding sandboxes, an **External Agent exact-token proxy** for `task.md` tasks, and LLM-as-a-judge rewards across local models, CLI subscriptions (`cli:claude`, `cli:codex`, `cli:agy`), and BYO API keys (`--reward judge:<model>`). Guard RL spend with pre-flight `actuator env check`, difficulty-band filtering (`actuator data filter` / `pre_flight.filter_pass_rate`), deny-only veto rubrics (`--rubric-mode veto`), an online shortcut watch + post-eval integrity audit, and zero-GPU `actuator eval --regrade`.
- **86 Production YAML Recipes (10 Categories):** 64 ready-to-run training, preference, RL/ES, embeddings/rerankers, safety, science, and distillation configs (33M to 70B FSDP2 + single-GPU 8 GB/16 GB packed-GGUF 3-tier streaming + Apple Silicon MLX, including OpenEnv, MoE-stable RL, external agent proxy, veto coding judge, `SDFT`/`SDPO`/`Uni-MOPD`/`MOPD` on-policy distillation, Matryoshka embeddings, cross-encoder rerankers, continued pretraining, and Spellbreaker reasoning-model uncensoring), 11 modular compression & quantization recipes (including dense-to-hybrid conversion to GGUF and Apple Silicon MLX), and 11 agent-harness & Company Brain pipelines (5 Harbor container recipes, local trace-to-Harbor task synthesis via `actuator data synth-tasks`, the two-layer [Company Brain](docs/company-brain.md) safe-split and Stage-1 `SDFT + SKALD` consolidation pipelines via `actuator company-brain`, localized trace repair + SFT, offline SkillOpt-Sleep, and native Apple Silicon MLX harness-adapter GRPO) in [recipes/catalog/](recipes/catalog/README.md), browseable with `actuator recipes list` and `actuator recipes fetch <id>`.
- **Studio UI & Safe Allowlisted MCP Integration:** Use the Desktop App or `actuator ui` for point-and-click training, Agent Tasks, Shrink a Model, live compatibility and environment checks, Verdict integrity/re-scoring, and Compare Chat. Opt in via **Settings › For Experts** or `actuator serve --mcp` (with the restart-proof `actuator mcp` stdio bridge) so local AI coding assistants like Claude Code or Codex can validate setups, run jobs, and read verdicts over an explicit route allowlist — without access to settings, Hugging Face sign-in, or deletions.
- **Optional ML-Native Closed-Loop Control:** Strictly optional PyTorch/TRL hooks with zero calibration passes — gradient NaN/ZClip safety guard, token-weighted step-mean live-batch KL preservation anchor (`--preserve-kl`, DDP/FSDP2 all-reduced), replay mixing (`--replay-mix`), damped adaptive KL steering (`--adaptive-kl`), opt-in A-GEM orthogonal gradient projection (`--agem`, single-GPU CUDA/PyTorch), and dev-set early stopping (`--early-stop`).
  - *Honest note on catastrophic forgetting:* In our 3-seed `Qwen2.5-7B-Instruct` LoRA SFT study (541-prompt `ifeval`, `n=1,623` pooled), **Triton Fused KL** adds **`+0 MiB` VRAM overhead** (eliminating eager KL's `+5.1 GiB` tax) and **Static Fused KL (`--preserve-kl 2.0`)** sits at the maximum-retention end of the Pareto frontier (`71.41%` vs. `71.72%` untouched, `p = 0.756`, vs. `59.09%` uncontrolled `p = 8.06e-31`), while **plain lower LR (`5e-5`)** gives stronger task adaptation (`1.0827` vs. `1.1502` NLL at `70.61%` `ifeval`) and **damped Adaptive KL** remains Pareto-dominated by both — see the full 3-seed numbers in [docs/forgetting-study.md](docs/forgetting-study.md).
- **Modular Compression, Native QAT, Cross-Runtime Quantized Verdict & Hub Push:** Compose standalone blocks or run linear YAML pipelines with automatic pre-load compatibility and ordering checks — **Native QAT & FP8 Training** (`--qat-scheme nvfp4|mxfp4|mxfp8|ste-1.58|ste-2bit`, `--qat-warmup-steps`, `--fp8-training tensorwise|rowwise`, `--distill-teacher self`), **Open Dynamic GGUF** (convex rate-distortion water-filling + `llama.cpp` preset anchor comparison, `--target-vram`, `--max-kld`, `--alloc-mode`, portable `--allocation`, `--kv-quant`, `--cpu-moe`, `assistant-dense` / `assistant-masked` / `assistant-only` calibration) + Ollama, **zero-PyTorch Pure-GGUF Structural Compression** (`actuator compress prune-gguf|slice-mlp|trim-vocab` with mandatory KLD quality gate; trimmed vocabularies are byte-exact on kept rows and honestly report dropped tokens and reduced-vocab KLD scope), **vLLM `llm-compressor`** (`FP8_DYNAMIC`, `FP8_BLOCK`, `W4A16`, `NVFP4`, `MXFP4` with `AutoRound`, `GPTQ`, `AWQ`, `SpinQuant`, `SmoothQuant`, `QuIP`, plus `actuator compress rotate`, `prune` for REAP MoE pruning, `recover` for clean-room EoRA recovery, `draft-head` for SpecForge EAGLE-3/MTP speculative heads, and `search` for Optuna Pareto quantization search), **Apple Silicon MLX** (`convert`, `mixed_4_6`, `mxfp4`, `dynamic-quant`, `gptq`, `dwq` with disk-cached teacher logits, `awq`), `torchao`, unmerged LoRA adapters, Hugging Face Hub push with auto-generated model cards, and **Cross-Runtime Quantized Verdict** (`actuator eval --eval quantized,long-context,agent-env --against`) measuring KLD ± stderr, next-token agreement, greedy rollout divergence, EOS/loop/tool-leak sanity, KV-matched long-context passkey recall, paired agent-loop task accuracy, and tok/s across GGUF, vLLM, MLX, and `torchao`.

On an Apple Silicon Mac, the Mac engine cannot apply the closed-loop control flags, `--early-stop`, `--select-best`, `--canary` or a probe-pack check: a run that asks for one trains with the general engine instead and says so, and a run that names the Mac engine (`--engine mlx`) with one is refused before anything is downloaded.

---

## Documentation

Browse the documentation at **[iluvatarlabs.com/actuator/docs/quickstart](https://iluvatarlabs.com/actuator/docs/quickstart/)** or jump directly to any guide:

| Guide | What You'll Learn |
| --- | --- |
| [Quickstart](docs/quickstart.md) | Install, data formats, first training run, reading the Verdict, and resuming checkpoints |
| [Recipes & YAML Catalog](docs/recipes.md) | 86 YAML recipes across 10 categories (training, preference, RL/ES, embeddings/rerankers, safety, science, distillation, modular compression, and agent harnesses), presets, pre-run compatibility checks, engines, FSDP2, packed-GGUF 3-tier streaming, on-policy distillation (`SDFT`/`SDPO`/`MOPD`), QAT/FP8 training, and ML-native control (`--agem`, KL) |
| [Embeddings & Rerankers](docs/embed.md) | Bi-encoder retrieval embeddings (`--goal embed`, MNRL, GradCache, CoSENT, AnglE, Matryoshka truncation) and cross-encoder rerankers (`--goal rerank`) with query-grouped MRR@10 / NDCG@10 Verdict |
| [Reinforcement Learning & Agents](docs/rl.md) | 1-GPU GRPO, multi-GPU Async RL, self-distillation, `openenv:` / `vf:` / `harbor:` / external agents, veto rubrics, integrity checks, `--regrade`, and LLM-as-a-judge rewards |
| [Evolution Strategies (`--goal es`)](docs/es.md) | Backpropagation-free, inference-memory full-parameter RLVR across vLLM, PyTorch, and Apple Silicon MLX |
| [Agent Harnesses](docs/harness.md) | Train a model inside Pi, OpenCode, Hermes or Codex, improve the harness itself, or both in turns, with a Verdict on held-back tasks |
| [Two-Layer Company Brain](docs/company-brain.md) | Local ACL-pre-filtered SQLite retrieval store (`brightendata` safe split default + opt-in `vtr` accounting), Stage-0 `acl_filter` / `company_brain` blocks, and `revoke <doc_sha>` rebuild lifecycle |
| [Safety, Values & Preference Track](docs/university/safety-and-preference/index.md) | Actuator University tutorials for values/Arete evaluation, safety drift, surgical refusal/topic control, GRAFT, and DPO/KTO/ORPO/SimPO |
| [Modular Compression & Quantization](docs/compress.md) | Water-filling Dynamic GGUF, pure-GGUF `prune-gguf`/`slice-mlp`/`trim-vocab` + mandatory KLD gate, `recover` (EoRA), `draft-head` (SpecForge), `search` (Optuna), QAT/FP8, compatibility checks, and 11 compression recipes |
| [Export, Quantize & Transform](docs/export.md) | Dynamic GGUF/Ollama, vLLM `llm-compressor`, Apple Silicon MLX, `actuator compress`, Quantized Verdict (`quantized,long-context,agent-env`), `merge`, `abliterate`, `actuator convert` for long context, and Hub push |
| [Desktop App & Web UI](docs/desktop.md) | Cross-platform Tauri 2 desktop app, Shrink a Model, live compatibility & environment checks, Verdict re-scoring, Compare Chat, PDF-to-model workflow, remote GPU attach, and allowlisted MCP |
| [Cloud GPUs & Docker](docs/cloud.md) | Run Actuator Studio and training jobs on Docker, RunPod Hub pods, Modal GPUs, Hugging Face Jobs, Google Colab, or any SSH GPU box |
| [Python SDK & Automation](docs/python-sdk.md) | `actuator.train()`, `actuator.run_pipeline()`, `actuator.export()`, `actuator.compress*()`, `check_compatibility()`, FastAPI SSE API, exit codes, and `actuator agent-docs` |
| [Catastrophic Forgetting Study](docs/forgetting-study.md) | 3-seed `Qwen2.5-7B-Instruct` `ifeval` preservation study (Triton Fused KL & Adaptive KL vs. plain baselines) |
| [Full Navigation Hub](docs/usage.md) | Complete CLI verb index and links to every reference page |
| [Changelog](CHANGELOG.md) | Release history (`v0.2.0` through `v0.3.6`) and verified benchmarks |

**Using a coding agent?** Claude Code, Codex, Cursor and other agents can load [SKILL.md](SKILL.md) to install Actuator, check a run before it starts, train, read the Verdict, stop, resume and export.

---

## License

Actuator is open source across two Python packages. The core package (`actuator-train`: command line, Python SDK, training engines, and recipes) is licensed under [Apache-2.0](LICENSE) with no AGPL files. Actuator Studio (`actuator-studio`: the web interface and local server behind `actuator ui` / `actuator serve`, installed directly or via `actuator-train[app]`) and the desktop app are licensed under [AGPL-3.0-only](COPYING). [NOTICE](NOTICE) lists which folders are which, and [THIRD-PARTY-NOTICES.md](THIRD-PARTY-NOTICES.md) lists third-party data and libraries that keep their own licenses.

Neither license covers the models you train with Actuator: those follow the base model's license and your data.
