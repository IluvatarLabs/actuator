# Bring Your OpenAI Fine-Tuning Data to Local Open Weights

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/02-llama3.1-8b-sft-qlora.ipynb)

---

## Why Migrate Now

OpenAI stops accepting new self-serve fine-tuning jobs on **December 15, 2026**, leaving teams with proven JSONL fine-tuning datasets looking for a reliable home where they own the weights, control costs, and never worry about model deprecation or silent endpoint drift.

The good news: **your existing OpenAI fine-tuning `.jsonl` file works in Actuator with zero conversion.** Actuator natively ingests OpenAI's `{"messages": [{"role": "system"|"user"|"assistant", "content": "..."}]}` chat format (including tool-call messages and multi-turn conversations), automatically masks non-assistant tokens from the loss, holds back a strictly unseen evaluation split, proves whether your new open-weight model actually learned the task, and exports straight to **vLLM**, **Ollama / GGUF**, or **Apple Silicon MLX** with OpenAI-compatible serving.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Your OpenAI Fine-Tuning JSONL** | Existing `messages` `.jsonl` dataset (`openai_finetune.jsonl`) | Yours | Drop-in SFT training & held-out evaluation rows |
| **Recommended Open Replacements** | `Qwen/Qwen3-8B` (Apache-2.0), `Qwen/Qwen3-4B` (Apache-2.0), `meta-llama/Llama-3.1-8B-Instruct` (Llama Community License — HF login required), or `Qwen/Qwen3-14B` (Apache-2.0) | Apache-2.0 / Llama License | Drop-in local replacements across 8–24 GB VRAM |
| **Starter Recipes** | `sft/qwen3-8b-lora` · `sft/qwen3-4b-qlora` · `sft/llama3.1-8b-qlora` · `sft/apple-silicon-mlx-qwen3-4b` | Apache-2.0 | Validated one-command baselines |

---

## Step 1: Validate Your Existing OpenAI JSONL Without Editing a Line

OpenAI fine-tuning rows look like this:

```json
{"messages": [{"role": "system", "content": "You classify customer billing requests into structured routing tags."}, {"role": "user", "content": "We were double-billed for seat upgrades on invoice #8831."}, {"role": "assistant", "content": "{\"queue\": \"billing_dispute\", \"priority\": \"high\", \"invoice\": \"8831\"}"}]}
```

Point `actuator data validate` directly at your file to check schema integrity, message alternation, PII/secret warnings, and exact token-level assistant masking:

```bash
actuator data validate openai_finetune.jsonl \
  --method sft \
  --model Qwen/Qwen3-8B
```

Check the printed token view (`trained` vs. `not trained`) to confirm that system and user turns are masked out and only assistant responses receive training gradient. Then remove near-duplicates and create a reproducible split:

```bash
actuator data split openai_finetune.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --out prepared_migration
```

---

## Step 2: Train and Compare Open Models on Your Hardware

Check what fits on your machine (`actuator doctor`), then train directly from your split:

```bash
# 16-24 GB GPU: Qwen/Qwen3-8B (Apache-2.0, zero gating)
actuator train prepared_migration/train.jsonl \
  --model Qwen/Qwen3-8B \
  --low-memory \
  --canary \
  --strict-gate \
  --out runs/migrated-qwen3-8b

# 8-15 GB GPU (or free Colab GPU / 16 GB Apple Silicon Mac): Qwen/Qwen3-4B
actuator train prepared_migration/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --canary \
  --strict-gate \
  --out runs/migrated-qwen3-4b
```

If your OpenAI fine-tune also had safety or brand-tone requirements, add `--preserve-safety --eval safety` so domain fine-tuning never erodes guardrails.

---

## Step 3: Verify Parity, Then Serve Behind an OpenAI-Compatible Endpoint

```bash
# 1. Read the Before/After Verdict on strictly unseen examples
actuator explain runs/migrated-qwen3-8b --plain

# 2. Optional: grade your open model head-to-head against saved outputs from your hosted model
actuator eval runs/migrated-qwen3-8b \
  --against Qwen/Qwen3-8B \
  --prompts prepared_migration/unseen.jsonl \
  --judge cli:claude \
  --out runs/migrated-verdict

# 3. Export for local or server OpenAI-compatible serving:
# Option A: Ollama / llama.cpp (OpenAI-compatible /v1/chat/completions)
actuator export runs/migrated-qwen3-8b/export-adapter \
  --gguf --quant q4_k_m \
  --ollama migrated-assistant \
  --out runs/migrated-gguf

# Option B: Merged Hugging Face checkpoint for vLLM OpenAI-compatible server
actuator export runs/migrated-qwen3-8b/export-adapter \
  --merged \
  --out runs/migrated-merged
```

Once served via Ollama (`http://localhost:11434/v1`) or vLLM (`vllm serve runs/migrated-merged`), point your existing OpenAI SDK client's `base_url` at your local endpoint without rewriting application code.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and migrate ./openai_finetune.jsonl from hosted OpenAI fine-tuning to a local open-weight model:
1. Run `actuator doctor --json` to choose the strongest Apache-2.0 model that fits (Qwen/Qwen3-8B or Qwen/Qwen3-4B).
2. Run `actuator data validate ./openai_finetune.jsonl --method sft --model <chosen_model>` to verify OpenAI `messages` compatibility and token masking, then split with `--near-duplicates 0.9`.
3. Preview with `actuator train --dry-run --json`, run SFT with `--canary --strict-gate`, and inspect `actuator explain --json`.
4. If the Verdict passes with zero regressions, export both a judged GGUF (`--gguf`) and a merged vLLM checkpoint (`--merged`).
```

---

## What to Check in Your Verdict

Run `actuator explain runs/migrated-qwen3-8b --plain` (and `runs/migrated-verdict` if you ran pairwise judging) before switching production traffic from your hosted endpoint:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Token masking & split hygiene** | `actuator data validate` & `prepared_migration/split.json` | Only assistant turns receive gradient (`system` and `user` turns masked), with near-duplicates removed before splitting |
| **Held-out task Verdict** | `runs/migrated-qwen3-8b/receipt.json` | Clear paired improvement over the untouched open base model with `--strict-gate` passing (`exit 0`) |
| **`format-invariants` & EOS sanity** | `receipt.json` | Structured JSON, tool calls, and stopping tokens match your application parser with zero repetition loops |
| **General canary retention** | `receipt.json` (`--canary`) | Broad instruction-following stays intact alongside your domain fine-tune |
| **Export & OpenAI-compatible serving** | `runs/migrated-gguf` or `runs/migrated-merged` | Quantized GGUF passes its held-out check against the 16-bit adapter, and `/v1/chat/completions` returns expected output formats |

---

## Next Steps

- Not sure whether SFT alone is enough or whether DPO / GRPO fits your migrated task better? Continue to **[Which Method Fits My Data?](g9-which-method-fits-my-data.md)**.
- Planning hardware for local training and serving? See **[What My Computer Can Train](g10-what-my-computer-can-train.md)**.
