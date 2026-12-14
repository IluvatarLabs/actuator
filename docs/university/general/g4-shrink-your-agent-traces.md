# Shrink Your Agent: Train on Passing Runs

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/08-grpo-tool-calling.ipynb)

---

## What You Will Build

Production coding, support, and data-analysis agents often burn thousands of frontier-model tokens per task on repetitive multi-step tool calls. Every time your expensive agent finishes a run and passes your automated tests or acceptance checks, it leaves behind a goldmine: a verified multi-turn execution trace.

In this guide you will convert your own agent logs into a compact 4B–8B specialist model:

1. Import raw agent execution logs with **`actuator data traces`**, keeping **only the runs that passed** and filtering out failed retries, malformed tool arguments, and leaked secrets/PII.
2. Validate multi-turn message alternation and assistant token masking (`actuator data validate --model`).
3. Train a compact `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B` specialist with QLoRA SFT (and optionally compress it to an 8 GB GGUF via `compress/local-agent-8gb`).
4. Verify tool-calling fidelity and EOS/loop sanity on strictly unseen agent tasks.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Agent Traces** | Your own multi-turn agent logs (OpenAI/Anthropic/tool-call JSONL transcripts with pass/fail status) | Yours | Source trajectories filtered down to verified passing runs |
| **Compact Student Model** | `Qwen/Qwen3-4B` (8 GB+ GPU / 16 GB Mac) or `Qwen/Qwen3-8B` (16–24 GB GPU) | Apache-2.0 | Low-latency local agent replacement |
| **Starter Recipes** | `sft/qwen3-4b-qlora` · `compress/local-agent-8gb` · `rl/grpo-python-code-exec` | Apache-2.0 | Specialist SFT + optional 8 GB local compression or RL polish |

---

## Step 1: Import Traces, Keep Passing Runs, and Filter Leakage

Use `actuator data traces` to parse agent transcripts into a single multi-turn SFT `messages` JSONL file. Passing-only filtering (controlled by `--min-reward`, default `1.0` for reward-scored traces) and secret/API-key/PII redaction are **enabled by default** (pass `--drop-leaked` to drop traces containing secrets or PII instead of redacting them):

```bash
actuator data traces raw_agent_logs.jsonl \
  --min-reward 1.0 \
  --out clean_traces/passing_traces.jsonl
```

Validate the multi-turn structure (confirming alternating `user`/`assistant`/`tool` turns, valid tool-call JSON, and that tool outputs are masked out of the training loss) and split cleanly:

```bash
actuator data validate clean_traces/passing_traces.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B

actuator data split clean_traces/passing_traces.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --out prepared_traces
```

> **Why passing-only filtering is on by default:** Training SFT on unfiltered agent logs teaches the student to reproduce blind tool-error loops and abandoned branches. Keeping only passing trajectories (tuning `--min-reward` or passing `--drop-leaked` as needed) — and checking for near-duplicate tasks across train and unseen splits — gives a far cleaner specialist.

---

## Step 2: Fine-Tune the Compact Agent Specialist

```bash
actuator train prepared_traces/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --canary \
  --out runs/compact-agent-qwen3-4b
```

For longer multi-turn traces (4K–8K tokens), fetch a starter recipe (`actuator recipes fetch sft/qwen3-4b-qlora --out agent-sft.yaml`) and raise `training.max_length` (for example `4096`) with `padding_free: true` and `gradient_checkpointing: true`.

---

## Step 3: Verify Tool Calls, Loop Sanity, and Export for Local Serving

```bash
# Inspect held-out Verdict, tool-call format-invariants, and general canary retention
actuator explain runs/compact-agent-qwen3-4b --plain

# Optional: verify quantized agent retention before deploying locally
actuator export runs/compact-agent-qwen3-4b/export-adapter \
  --gguf --quant q4_k_m \
  --out runs/compact-agent-gguf
```

If you also evaluate your agent inside deterministic task environments (such as `env:python-exec` or `env:tool-call`), run Actuator's quantized agent evaluation:

```bash
actuator eval runs/compact-agent-gguf \
  --against runs/compact-agent-qwen3-4b/export-adapter \
  --eval quantized,agent-env \
  --agent-envs tool-call \
  --out runs/compact-agent-eval
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and distill the passing agent runs in ./raw_agent_logs.jsonl into a compact Qwen/Qwen3-4B specialist:
1. Run `actuator doctor --json`.
2. Import and filter traces with `actuator data traces ./raw_agent_logs.jsonl --min-reward 1.0 --out clean_traces/passing_traces.jsonl --json` (passing-only filtering and secret/PII redaction are enabled by default; add `--drop-leaked` to drop traces with secrets/PII instead of redacting them).
3. Run `actuator data validate` with `--model Qwen/Qwen3-4B` to confirm tool outputs are masked from training loss, then split with `--near-duplicates 0.9`.
4. Preview with `actuator train --dry-run --json`, run QLoRA SFT with `--canary`, and report the Verdict from `actuator explain --json`.
```

---

## What to Check in Your Verdict

Inspect the trace import summary, `runs/compact-agent-qwen3-4b/receipt.json`, and `actuator explain runs/compact-agent-qwen3-4b --plain` before replacing your larger agent:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Passing trace keep rate & leakage filter** | `actuator data traces --json` / `actuator data validate` | Only passing trajectories enter training, secrets/PII are redacted or dropped, and tool outputs are masked out of the loss |
| **Held-out task & tool-call Verdict** | `actuator explain --plain` / `receipt.json` | Trained 4B/8B specialist beats the untouched base model on unseen agent prompts with clean JSON tool arguments |
| **General canary & loop sanity** | `receipt.json` (`--canary`, `format-invariants`, EOS checks) | General capability stays intact and the model terminates tool loops cleanly instead of repeating failed calls |
| **Quantized agent check** | `runs/compact-agent-eval/receipt.json` (`--eval quantized,agent-env`) | Paired `agent-env` pass rate and McNemar check show no significant drop between the 16-bit adapter and the exported GGUF |

---

## Next Steps

- Want to improve agent problem-solving beyond static traces using live tool rewards? Explore **[Reinforcement Learning & Agents](../../rl.md)** (`env:python-exec`, `harbor:`).
- Want to eliminate a verbose system prompt inside your agent loop too? Continue to **[Turn a System Prompt Into the Model](g6-system-prompt-distillation.md)**.
