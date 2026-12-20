# Quickstart

Go from raw data to a fine-tuned, verified, ready-to-run model in minutes.

---

## 1. Install

Pick the install path that matches your machine:

### Standard Python (`pip` or `uv`, Python 3.11+)

Create a virtual environment (Python 3.11 or 3.12 recommended; `requires-python >= 3.11`), then install the extra for your hardware:

```bash
python3 -m venv .venv && source .venv/bin/activate

# Linux / WSL2 with an NVIDIA GPU (Turing, SM 7.5, and newer; a driver that supports CUDA 13)
pip install "actuator-train[cuda]"

# Apple Silicon Mac (Apple M1 / Apple M2 / Apple M3 / Apple M4, native MLX)
pip install "actuator-train[mlx]"

# CPU-only or lightweight validation / receipt inspection
pip install actuator-train
```

Using `uv`:

```bash
uv tool install --python 3.12 "actuator-train[cuda]"
```

The `[cuda]` line installs PyTorch's CUDA 13 build, which needs an NVIDIA driver that supports CUDA 13 (version 580 or newer). With an older driver (CUDA 12.x), use the guided script below: it picks PyTorch's CUDA 12.6 build for it, without vLLM (GRPO then generates its answers with transformers).

> **Two packages on PyPI:** The core package is `actuator-train` (**Apache-2.0**; CLI `actuator`, Python import `import actuator`). Actuator Studio (`actuator ui`, `actuator serve`) ships separately as `actuator-studio` (**AGPL-3.0-only**), installed directly via `pip install actuator-studio` or pulled in via `actuator-train[app]`.

Add optional features anytime without rebuilding your environment:

| Extra | Adds |
| --- | --- |
| `cuda` | Core PyTorch/Transformers/TRL/PEFT training stack (`[trl]`) + Triton kernels, 4-bit NF4 (`bitsandbytes`), `flash-linear-attention`, `torchao` |
| `mlx` | Native Apple Silicon training and evaluation (`mlx-lm`, `mlx-lm-lora`) plus the core runtime stack (`[trl]`) for tokenization, chat, and export |
| `rl` | vLLM rollout generation, `math-verify`, and agentic RL environments |
| `harness` | Agent-harness tasks (`[harbor]`), tool-call safety guard (`[safeagents]`), and harness optimizers (`[optimize]`) — Linux + Docker 28+, Python 3.12+ |
| `documents` | PDF, DOCX, Markdown, and text extraction (`markitdown`) |
| `merge` | Model merging (`actuator merge` via `mergekit`) |
| `app` | Pulls in `actuator-studio` (**AGPL-3.0-only**): FastAPI + SSE local server and browser Web UI (`actuator ui`) |

Refusal removal (`actuator abliterate`), vLLM export (`actuator export --vllm`) and the Unsloth engine (`--engine unsloth`, text and vision) run heretic, llm-compressor and Unsloth from environments of their own beside Actuator: the desktop app installs them as add-ons, and the guided script below makes an Actuator environment that has them when given `--with-heretic`, `--with-llmcompressor` and `--with-unsloth`.

Prefer a single guided script that detects CUDA, ROCm, or Apple Silicon automatically?

```bash
git clone https://github.com/IluvatarLabs/actuator.git
cd actuator
sh scripts/install.sh --source .
source actuator-env/bin/activate
```

The script runs on Apple Silicon Macs (macOS 14 or newer) and on x86_64 and aarch64 Linux with glibc 2.28 or newer (on Windows, run it in WSL 2); on any other computer, including a Linux that uses musl such as Alpine, it says so before downloading anything. Where it finds ROCm it installs PyTorch's ROCm 7.2 build, on x86_64 only (see [Supported Hardware](usage.md#supported-hardware)). It downloads its own pinned copy of uv, the tool that installs everything else, and uses it only after checking its SHA-256.

Verify your setup and see which models fit your hardware:

```bash
actuator doctor
```

---

## 2. Bring Your Data (As It Is)

Actuator reads **JSONL, JSON, CSV, Parquet, plain text, PDFs/DOCX, images, and Hugging Face datasets** directly. Formats are detected automatically:

- **Multi-turn chat (`messages`, recommended for instruct/chat models like `Qwen/Qwen3-4B`):** `{"messages": [{"role": "user", "content": "..."}, {"role": "assistant", "content": "..."}]}` — applies the model's chat template (matching `actuator chat`).
- **ShareGPT, Alpaca (`instruction`/`output`), Dolly:** converted to chat `messages` automatically without manual templates.
- **Prompt / completion (questions and answers):** `{"prompt": "...", "completion": "..."}` — each row trains, and is judged, as one user turn and one assistant turn through the model's chat template, the form `actuator chat`, the app and every export ask the model in. A model with no chat template (a base model) trains them as plain text continuation, and so does a file whose prompts, most of them, were already written with the model's chat template (each starts with what the template writes before your words, such as `<|im_start|>user`, or ends with what it writes before an answer, such as `<|im_start|>assistant`), which trains and is judged exactly as written (the run says so); a prompt that only mentions such markup in its words still trains as a chat. For plain text on any model, use `{"text": "..."}`.
- **Vision (images + chat):** rows with `image` / `images` columns (PIL images or file paths)
- **Preference pairs (DPO / ORPO):** `{"prompt": "...", "chosen": "...", "rejected": "..."}`
- **Binary feedback (KTO):** `{"prompt": "...", "completion": "...", "label": true}`
- **Prompts for RL (GRPO):** `{"prompt": "...", "solution": "..."}` or a built-in environment

Map non-standard column names with `--columns question=prompt,answer=completion`, or mix multiple sources with `--mix-weights 0.7,0.3`:

```bash
actuator train domain.jsonl general.jsonl --mix-weights 0.7,0.3 --model Qwen/Qwen3-4B
```

Turn a folder of PDFs, Word files, or Markdown docs into training rows first (with the `documents` extra). A small spec names the model that writes the questions and answers:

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

Inspect how rows are parsed and which tokens receive loss before training:

```bash
actuator data validate my-data.jsonl --model Qwen/Qwen3-4B
```

---

## 3. Train in One Command

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --out runs/my-first-run
```

What happens:

1. **Auto-fit & recipe generation:** Actuator detects your data shape and method, estimates memory generically from the model's `config.json`, applies coherent defaults, and writes a plain `recipe.yaml` inside `runs/my-first-run/`.
2. **Held-out split:** Holds back a tenth of your distinct examples, at least 5 and at most 200, unseen for the Verdict (skipped below 30 distinct examples or with `--no-eval`). A share you set (`--unseen`, or `eval.heldout_fraction` in a recipe) is kept as set, raised to 5 where it gives fewer, even below 30 examples.
3. **Training:** On an NVIDIA GPU, TRL with Actuator's model-agnostic fast path, saving rolling checkpoints as it goes (`save_total_limit: 2`); on an Apple Silicon Mac, mlx-lm.
4. **Scoring & Verdict (`--eval fast`):** The original model and your trained model are scored on the same unseen rows (for a LoRA run on an NVIDIA GPU, inside the training process, with the adapter switched off and then on, so no second model is loaded), greedy replies are checked for EOS termination and repetition loops, your model is saved, and the Verdict is printed.

Preview the generated recipe and memory estimate without touching disk or training:

```bash
actuator train my-data.jsonl --model Qwen/Qwen3-4B --dry-run
```

---

## 4. Reading the Verdict

```bash
# The Verdict in plain words
actuator explain runs/my-first-run --plain

# The full account: every check with its numbers, the training settings, and example replies
actuator explain runs/my-first-run
```

The plain words say whether your model got better and whether it can be exported. The full account adds what they rest on:
- **Paired improvement & uncertainty:** Exact McNemar test for pass/fail checks; Wilcoxon signed-rank test + paired bootstrap 95% CI on mean delta for continuous loss/margin scores.
- **Generation health check:** Both models answer the first held-back prompts greedily (the most likely next token each time, up to each model's own longest reply and at least 1,024 tokens), and each reply is checked for being empty, corrupted, looping, or running to that limit without the model's end token. Empty or corrupted replies count at once: more of them than the original gave, two or more or a fifth of those checked, flag the run. Loops and replies that do not stop also happen to a healthy model under greedy decoding, so they count against your model when it has them on half or more of the replies checked and on at least two more than the original did, or on significantly more prompts than the original (an exact sign test, as for the verdict itself): one more among the few replies checked is chance, not a verdict. A model whose every checked reply fails is always flagged, whatever the original did.
- **Scored on the answer itself:** Token fit is measured on your reference answer's own tokens and the end-of-turn token after it, never on text the chat template inserts before an answer (such as an empty thinking block).
- **Thinking models:** Where the model's chat template can turn thinking on and off and none of your answers holds reasoning, both models are judged, and you chat, with thinking off, so both answer directly, whatever the size of your data or the check. Training uses the same setting, so the model learns exactly what it is judged and chatted on: ask it with thinking off, as `actuator chat` and the app do. One exception: where asking with thinking off only adds the empty thinking block the template writes before every answer anyway (such as Qwen3's), training learns each whole answer as the template writes it, that block included, so the trained model also answers directly when asked through the chat template's default. Set `training.enable_thinking: true` to keep thinking on. The receipt records the setting the check and chat use.
- **Advisory by default:** Your model is always saved so you can inspect and chat with it. Pass `--strict-gate` in CI/automation to block export and return exit code `2` on significant regression.

### Evaluation Modes

| Flag | Behavior | When to use |
| --- | --- | --- |
| `--eval fast` *(default)* | Scores the original and the trained model on the held-back rows in the same run + greedy EOS/loop check | Everyday training and fast iteration |
| `--eval strict` | Scores the saved model again in a fresh process, as it will be used | Release certification and audits |
| `--eval judge:<model>` | Blind position-swapped pairwise LLM judge on unseen generations | Open-ended writing, tone, and style tasks |
| `--canary` | Adds a 48-prompt general-capability canary alongside held-out scoring in the default check (on a Mac the run trains with the general engine to make it, and says so) | Guarding against catastrophic forgetting |
| `--no-eval` | Trains on 100% of rows with zero evaluation overhead | Rapid prototyping or external eval pipelines |

---

## 5. Chat, Compare & Resume

Talk to your trained model or compare it side-by-side against the untouched original (for a LoRA adapter, one model is loaded and the adapter is switched off and on):

```bash
# The run's folder works on every computer: chat finds the model the run saved in it
actuator chat runs/my-first-run --compare

# Export to auto-judged GGUF (merges a LoRA adapter first; fetches llama.cpp's tools on first use,
# on Linux or an Apple Silicon Mac; on Windows, export in WSL)
actuator export runs/my-first-run --gguf --out my-model-gguf

# With Ollama installed, add --ollama <name> to add the model to it too:
# actuator export runs/my-first-run --gguf --ollama my-model --out my-model-gguf
```

Add `--image photo.jpg` for vision models, or `--thinking` / `--no-thinking` for reasoning models.

Interrupted a long run, on an NVIDIA GPU or a Mac? Resume from its newest rolling checkpoint:

```bash
actuator resume runs/my-first-run --out runs/my-first-run-cont
```

- **A checkpoint a crash left half-written is skipped.** Resume carries on from the newest checkpoint saved whole and prints which file of the newer one was damaged; a checkpoint you name yourself (`training.resume_from_checkpoint`) that is damaged is refused, naming the file.
- **Out of memory after a checkpoint was saved?** Under the error, the run prints what it kept and the exact `actuator resume` command that carries on from it.
- **Trained with `--fsdp-offload`?** Give it to `actuator resume` again.

---

## Next Steps

- Browse 89 production YAML configs across 10 categories in the [Recipes & YAML Guide](recipes.md).
- Train reasoning and tool-using agents in the [Reinforcement Learning Guide](rl.md).
- Improve an agent in Pi, OpenCode, Hermes or Codex (the model, the harness, or both — Linux + Docker 28+) in the [Agent Harnesses Guide](harness.md).
- Separate ACL-protected retrieval facts from cleared org-wide workflow training in the [Two-Layer Company Brain Guide](company-brain.md).
- Ship to Ollama, LM Studio, vLLM, or Hugging Face in the [Export & Transform Guide](export.md).
- Prefer point-and-click? Read the [Desktop App & Web UI Guide](desktop.md).
