# Quickstart

Go from raw data to a fine-tuned, evaluated, ready-to-run model in minutes.

## 1. Install

Pick the install path for your machine.

### Python (`pip` or `uv`, Python 3.11+)

Create a virtual environment (Python 3.11 or 3.12 recommended) and install the extra for your hardware:

```bash
python3 -m venv .venv && source .venv/bin/activate

# Linux / WSL2 with an NVIDIA GPU (SM 7.5+ and driver 580+ for CUDA 13)
pip install "actuator-train[cuda]"

# Apple Silicon Mac (Apple M1 / Apple M2 / Apple M3 / Apple M4, native MLX)
pip install "actuator-train[mlx]"

# CPU-only or lightweight validation and receipt inspection
pip install actuator-train
```

With `uv`:

```bash
uv tool install --python 3.12 "actuator-train[cuda]"
```

The `[cuda]` extra installs PyTorch's CUDA 13 build, which requires NVIDIA driver 580 or newer. On a CUDA 12.x driver, use the install script below: it installs PyTorch's CUDA 12.6 build without vLLM, and GRPO generates rollouts with `transformers`.

> **Packages on PyPI:** Core training ships as `actuator-train` (**Apache-2.0**; CLI `actuator`, Python import `import actuator`). Actuator Studio (`actuator ui`, `actuator serve`) ships separately as `actuator-studio` (**AGPL-3.0-only**), installed via `pip install actuator-studio` or `actuator-train[app]`.

Add optional extras anytime without rebuilding your environment:

| Extra | Adds |
| --- | --- |
| `cuda` | PyTorch/Transformers/TRL/PEFT stack (`[trl]`), Triton kernels, 4-bit NF4 (`bitsandbytes`), `flash-linear-attention`, `torchao` |
| `mlx` | Native Apple Silicon training and evaluation (`mlx-lm`, `mlx-lm-lora`) plus `[trl]` for tokenization, chat, and export |
| `rl` | vLLM rollout generation, `math-verify`, and agentic RL environments |
| `harness` | Agent-harness tasks (`[harbor]`), tool-call safety guard (`[safeagents]`), and harness optimizers (`[optimize]`). Linux + Docker 28+, Python 3.12+ |
| `documents` | PDF, DOCX, Markdown, and text extraction (`markitdown`) |
| `merge` | Model merging (`actuator merge` via `mergekit`) |
| `app` | `actuator-studio` (**AGPL-3.0-only**): FastAPI + SSE local server and browser UI (`actuator ui`) |

Refusal removal (`actuator abliterate`), vLLM export (`actuator export --vllm`), and the Unsloth engine (`--engine unsloth`, text and vision) run in isolated companion environments. Install them as add-ons in the desktop app, or pass `--with-heretic`, `--with-llmcompressor`, and `--with-unsloth` to `scripts/install.sh`.

### Guided install script (CUDA, ROCm, or Apple Silicon)

```bash
git clone https://github.com/IluvatarLabs/actuator.git
cd actuator
sh scripts/install.sh --source .
source actuator-env/bin/activate
```

The script supports Apple Silicon Macs (macOS 14+) and x86_64/aarch64 Linux with glibc 2.28+ (on Windows, run inside WSL2). Unsupported platforms, such as musl/Alpine Linux, fail fast before downloading anything. On x86_64 Linux with ROCm, it installs PyTorch's ROCm 7.2 build (see [Supported Hardware](usage.md#supported-hardware)). It downloads a pinned, SHA-256-verified copy of `uv` to manage installation.

Verify your hardware and see which models fit:

```bash
actuator doctor
```

## 2. Prepare Your Data

Actuator reads JSONL, JSON, CSV, Parquet, plain text, PDFs/DOCX, images, and Hugging Face datasets directly. Schemas are detected automatically:

- **Multi-turn chat (`messages`, recommended for instruct/chat models like `Qwen/Qwen3-4B`):** `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}`. Applies the model's chat template, matching `actuator chat`.
- **ShareGPT, Alpaca (`instruction`/`output`), Dolly:** Automatically converted to chat `messages`.
- **Prompt and completion:** `{"prompt": "...", "completion": "..."}`. Trains and evaluates as a one-turn user/assistant chat using the model's chat template. Base models without a chat template train as plain-text continuation. If most prompts in a file are already wrapped in the model's chat-template tags, Actuator trains and evaluates them verbatim and logs that choice. Use `{"text": "..."}` for raw plain text on any model.
- **Vision (images + chat):** Rows with `image` or `images` columns (PIL images or file paths).
- **Preference pairs (DPO / ORPO):** `{"prompt": "...", "chosen": "...", "rejected": "..."}`.
- **Binary feedback (KTO):** `{"prompt": "...", "completion": "...", "label": true}`.
- **Prompts for RL (GRPO):** `{"prompt": "...", "solution": "..."}` or a built-in environment.

Rename non-standard columns with `--columns`, or blend multiple sources with `--mix-weights`:

```bash
actuator train domain.jsonl general.jsonl --mix-weights 0.7,0.3 --model Qwen/Qwen3-4B
```

### Generate Q&A from documents

With the `documents` extra installed, convert PDFs, Word files, or Markdown into training rows using a short spec file:

```yaml
# doc-spec.yaml
backend: transformers   # or ollama, with an Ollama model name
model: Qwen/Qwen3-4B
max_new_tokens: 1024
```

```bash
actuator data generate doc-spec.yaml --documents ./company-docs --out ./doc-qa
actuator train ./doc-qa/generated.jsonl --model Qwen/Qwen3-4B
```

Inspect parsed rows and loss masks before training:

```bash
actuator data validate my-data.jsonl --model Qwen/Qwen3-4B
```

## 3. Train in One Command

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-first-run
```

What happens:

1. **Auto-fit and recipe generation:** Actuator detects your data format and training method, estimates memory from `config.json`, applies hardware-aware defaults, and saves `runs/my-first-run/recipe.yaml`.
2. **Held-out split:** Holds back 10% of distinct examples (min 5, max 200) for evaluation. Skipped automatically below 30 distinct examples or with `--no-eval`. An explicit `--unseen` (or `eval.heldout_fraction`) is always honored, raised to at least 5 rows.
3. **Training:** Uses TRL with Actuator's Triton fast path on NVIDIA GPUs, or `mlx-lm` on Apple Silicon Macs. Rolling checkpoints save automatically (`save_total_limit: 2`).
4. **Scoring and Verdict (`--eval fast`):** Scores the base model and trained model on the same held-out rows. For LoRA on NVIDIA GPUs, this runs in-process by toggling the adapter off and on. Greedy replies are checked for EOS termination and repetition loops, the model is saved, and the Verdict prints.

Preview the generated recipe and memory estimate without writing to disk or training:

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --dry-run
```

## 4. Reading the Verdict

```bash
# Plain-English summary
actuator explain runs/my-first-run --plain

# Full report: metrics, training settings, and sample replies
actuator explain runs/my-first-run
```

The plain summary tells you whether the model improved and is ready to export. The full report includes:

- **Paired statistics:** Exact McNemar test for pass/fail checks; Wilcoxon signed-rank test and paired bootstrap 95% CI on mean delta for continuous loss or margin scores.
- **Generation health check:** Both models answer the first held-out prompts greedily (at least 1,024 tokens, or up to the longest reference reply). Each reply is checked for empty output, corruption, repetition loops, or missing EOS tokens.
  - Empty or corrupted replies fail immediately if the trained model produces more than the base model (at least 2 replies, or 20% of checked samples).
  - Loops and missing EOS tokens flag the run if they occur on at least half of checked replies and at least 2 more than the base model, or reach statistical significance on an exact sign test.
  - If every checked reply fails, the run is always flagged.
- **Answer-only scoring:** Token loss is scored only on your reference answer and its end-of-turn token, never on template boilerplate such as empty thinking tags.
- **Thinking models:** If a model's chat template supports toggling thinking and your dataset contains no reasoning traces, training, evaluation, and `actuator chat` all run with thinking off. Where turning thinking off emits an empty thinking block (such as Qwen3), training includes that block so default-template prompts also reply directly. Set `training.enable_thinking: true` to keep thinking on.
- **Advisory by default:** Models are always saved for inspection and chat. Pass `--strict-gate` in CI to block export and exit with code `2` on regression.

### Evaluation Modes

| Flag | Behavior | When to use |
| --- | --- | --- |
| `--eval fast` *(default)* | In-process paired scoring on held-out rows plus greedy EOS/loop checks | Everyday training and iteration |
| `--eval strict` | Re-scores the saved model in a fresh process | Release certification and audits |
| `--eval judge:<model>` | Blind, position-swapped pairwise LLM judge on unseen replies | Open-ended writing, tone, and style |
| `--canary` | Adds a 48-prompt general-capability canary (uses the general PyTorch engine on Mac) | Guarding against forgetting |
| `--no-eval` | Trains on 100% of rows with zero evaluation overhead | Rapid prototyping or external evals |

## 5. Chat, Compare, Export & Resume

Chat with your trained model or compare it side-by-side against the base model (LoRA runs toggle the adapter on a single loaded model):

```bash
# Run folders work across machines; chat locates the saved model automatically
actuator chat runs/my-first-run --compare

# Export to GGUF (merges LoRA first; downloads llama.cpp tools on first use on Linux/macOS;
# on Windows, export in WSL2)
actuator export runs/my-first-run --gguf --out my-model-gguf

# Also register the exported GGUF in Ollama
# actuator export runs/my-first-run --gguf --ollama my-model --out my-model-gguf
```

Pass `--image photo.jpg` for vision models, or `--thinking` / `--no-thinking` for reasoning models.

Resume an interrupted run from its newest intact checkpoint (CUDA or Mac):

```bash
actuator resume runs/my-first-run --out runs/my-first-run-cont
```

- **Corrupted checkpoints are skipped:** If a crash left the latest checkpoint half-written, `actuator resume` logs the damaged file and resumes from the prior intact checkpoint. An explicitly named `training.resume_from_checkpoint` that is damaged is refused.
- **Out of memory after a checkpoint:** The error output prints what was saved and the exact `actuator resume` command to continue.
- **FSDP offload:** If you trained with `--fsdp-offload`, pass `--fsdp-offload` to `actuator resume` as well.

## Next Steps

- Browse ready-to-run YAML configs in the [Recipes & YAML Guide](recipes.md).
- Train reasoning and tool-using agents in the [Reinforcement Learning Guide](rl.md).
- Optimize agent models and harnesses (Pi, OpenCode, Hermes, Codex; Linux + Docker 28+) in the [Agent Harnesses Guide](harness.md).
- Separate ACL-protected retrieval from cleared workflow training in the [Two-Layer Company Brain Guide](company-brain.md).
- Ship to Ollama, LM Studio, vLLM, or Hugging Face in the [Export & Transform Guide](export.md).
- Prefer a desktop UI? Read the [Desktop App & Web UI Guide](desktop.md).
