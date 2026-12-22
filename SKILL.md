---
name: actuator
description: Fine-tune a language model on your own data with the actuator command line (LoRA and QLoRA SFT, DPO, KTO, GRPO reinforcement learning, distillation), learn from a before/after Verdict on held-back examples whether it actually got better, and export it to GGUF/Ollama, MLX, vLLM or a merged checkpoint. Use when asked to fine-tune, post-train or train an LLM on a dataset, check whether training helped, stop or resume a training run, or export a trained model.
license: Apache-2.0
---

# Actuator

`actuator` trains a model on your data on this computer, judges it against the model it started
from on examples it never trained on, and exports it. Every step below has a machine-readable
form: act on its JSON and its exit code, not on its prose.

The complete reference is the installed CLI's own: `actuator agent-docs` (`--json` for JSON)
covers every command, flag, recipe key, reward and environment of the installed version, and
`actuator <command> --help` each command's flags. Check there before using anything not shown here.

## 1. Install

```bash
uv venv --python 3.12 && source .venv/bin/activate
uv pip install --torch-backend=auto "actuator-train[cuda]"  # NVIDIA GPU on Linux or WSL 2 (CUDA 12 or 13)
uv pip install "actuator-train[mlx]"                        # Apple Silicon Mac
actuator --version
```

Add extras inside the brackets when needed: `app` (the web UI, `actuator ui`), `documents`
(PDF and DOCX files as training data), `rl` (vLLM for reinforcement learning). For a locked
environment with llama.cpp GGUF tools (or AMD ROCm / isolated Unsloth), use the installer:
`git clone https://github.com/IluvatarLabs/actuator && cd actuator && sh scripts/install.sh --source .`,
then run `actuator-env/bin/actuator`.

## 2. Preflight: check before training

```bash
actuator doctor --json                       # GPUs, memory, installed extras, which models fit
actuator validate recipe.yaml --json         # a YAML recipe checked without loading a model
actuator train data.jsonl --dry-run --json   # the exact recipe train would run; writes nothing
```

- `doctor --json`: read `device`, `gpus`, `packages` and `models` (each with its `fit`).
- `train --dry-run --json`: `refused` is `null` when the run can start; otherwise it holds the
  refusal record (section 8) and the command exits 2. `recipe` is the runnable YAML.
- `validate --json`: `{"ok", "valid", "errors", "warnings", "summary", "refused"}`.

## 3. Prepare or build data (`--json`)

Build or curate training data before spending GPU time; every command emits structured JSON with `--json`:

```bash
actuator data plan concept.yaml --out plan.json --json          # deterministic variety plan; spends 0 tokens
actuator data preview concept.yaml --count 5 --json             # inspect 5 sample rows before full build
actuator data build concept.yaml --out data/run --json          # held-out first, disjoint train, SHA-256 manifest
actuator data distill-prompt --system-prompt @sys.txt \
  --prompts prompts.jsonl --teacher ollama/qwen3:8b \
  --out data/distill --mask-pii --json                          # strips system prompt into train_no_sysprompt.jsonl
actuator data traces agent-logs.jsonl --out data/passing_traces.jsonl [--min-reward 1.0] [--drop-leaked] [--json]  # keep passing runs in a single JSONL file, redact/drop leakage
actuator data search "math reasoning" --json                                              # Hub search with license, size and recipe fit
actuator data push data/run OWNER/NAME [--public] [--dry-run] [--json]                    # validate, write dataset card and push to your Hub account
```

- `build` writes `heldout.jsonl` first so held-out prompts never leak into `train.jsonl`; for GRPO with a verifier, RL tasks are kept only when the reference answer scores `>= 1.0` and an empty answer scores `<= 0.0`.
- `distill-prompt` runs the teacher with your system prompt, strips the system prompt from `train_no_sysprompt.jsonl` (`[user, assistant]` turns only), and writes `heldout_prompts.jsonl`, `distill_recipe.yaml`, and `eval_plan.json` (unprompted trained model vs. prompted base model).
- Teacher/judge providers: local servers (`ollama/<model>`, `vllm/<model>`), local subscription CLIs (`cli:claude`, `cli:codex`, `cli:agy`, `cli:gemini`, `cli:opencode`; `cli:claude` runs in isolated zero-tool mode), or BYO API keys (`openai/<model>`, `anthropic/<model>`, `openrouter/<model>`). Pass `--mask-pii` to redact secrets and personal data before egress.

## 4. Train

```bash
actuator train data.jsonl --out runs/my-run                                  # model and settings fit to this machine
actuator train data.jsonl --model Qwen/Qwen3-4B --fast --out runs/smoke      # a short smoke run
actuator run recipe.yaml                                                     # a YAML recipe, end to end
```

- DATA is a local `.jsonl`, `.json`, `.csv`, `.parquet` or `.txt` file, `example:tiny-sft`, a
  Hugging Face dataset id, or an RL environment such as `env:math-verify`.
- The method follows the rows (`--goal` overrides): `prompt`/`completion` or `messages` train
  SFT, `chosen`/`rejected` DPO, `label` KTO, prompts alone GRPO. Map other column names with
  `--columns question=prompt,answer=completion`.
- `actuator recipes list` and `actuator recipes fetch ID --out recipe.yaml` give tested recipes.
- Training takes minutes to hours: run it in the background with its output in a log file and
  wait for it to exit; the run folder holds `receipt.json` once the run has ended. An existing
  `--out` is refused unless you pass `--overwrite`.

## 5. Inspect the result

```bash
actuator explain runs/my-run --json
```

The Verdict is advisory by default: a run that did not improve still exits 0 and keeps its
model, so read the result instead of trusting the exit code. In the JSON, `plain` says it in
sentences, `heldout` holds the before/after comparison on the held-back examples (`verdict`,
`better`, `worse`, `ties`, `n`, `p_value`), `gate.blocks_export` says whether export is blocked,
and `evidence` lists integrity problems; `explain` exits 2 when either is so. Pass
`--strict-gate` to `train` or `run` to make a significant regression or a generation warning
exit 2 and block export.

## 6. Stop and resume

```bash
actuator stop runs/my-run      # stops after the current step, keeps the model and judges it
actuator resume runs/my-run    # trains on from its newest checkpoint saved whole into runs/my-run-resumed
```

Rolling checkpoints are on by default (`--save-steps`, `--save-total-limit`). A run that
finished (its receipt is written) is refused by both (exit 2): train again with more `--steps`
instead. A run that ended early (Ctrl-C, out of memory, a crash) resumes from its newest whole
checkpoint, where it saved one (else `resume` exits 2); after Ctrl-C or out of memory, its last
lines (`Kept`, `Next`) give the exact command. `resume` starts as many GPUs as saved the
checkpoint (`--gpus N` to change that); FSDP checkpoints are auto-detected on 2+ GPUs (pass
`--fsdp-offload` to force CPU parameter offload explicitly). `stop` is for a run still training: on
a run that ended early it may still exit 0 (it cannot always tell one from a live run, and the
stop it leaves there is never read), so its exit code does not say a run was training.

## 7. Export

```bash
actuator export runs/my-run --gguf --out runs/my-run-gguf                   # q4_k_m GGUF for llama.cpp, Ollama, LM Studio
actuator export runs/my-run --gguf --ollama my-model --out runs/my-run-gguf # and add it to Ollama
actuator export runs/my-run --merged --out runs/my-run-merged               # a standalone Hugging Face checkpoint
actuator export runs/my-run --mlx --out runs/my-run-mlx                     # MLX, for Apple Silicon
```

`--out` must be a new or empty directory. A GGUF is judged against the 16-bit model on the
run's held-back examples unless you pass `--no-judge`.

## 8. Exit codes and refusal records

| Code | Meaning |
| --- | --- |
| 0 | Done (with `--strict-gate`, the Verdict passed). |
| 2 | Refused (bad input, recipe or hardware; the message says what to change), blocked by `--strict-gate`, or a failed integrity check. |
| 3 | Internal error: a traceback is printed and the verdict is unknown. |
| 4 | `actuator search` ended with an indeterminate verdict. |

To get each refusal as JSON, name a file in `ACTUATOR_REFUSAL_FILE`:

```bash
export ACTUATOR_REFUSAL_FILE="$PWD/refusal.json"
```

A refused command writes `{"schema": "actuator.refusal/v1", "code", "message", "facts",
"remedies"}` there (and `plain`, one sentence, where the refusal has a code of its own). Every
command removes the file as it starts, so after a success it is absent.
