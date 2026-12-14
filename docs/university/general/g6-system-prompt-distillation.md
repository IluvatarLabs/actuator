# Turn a System Prompt Into the Model

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb)

---

## What You Will Build

Teams routinely ship 2,000-to-6,000-token system prompts packed with formatting rules, persona instructions, edge-case rubrics, and few-shot examples. Sending that giant prompt on every single request burns input tokens, slows time-to-first-token, eats context window budget, and leaks proprietary prompt engineering if users run locally.

**Prompt distillation** bakes your system prompt directly into model weights:

1. Use **`actuator data distill-prompt`** to have the prompted model (or a stronger teacher) generate replies across diverse representative user queries, keeping only responses that pass your checks.
2. Strip the long system prompt from the saved training rows so the student learns to behave the same way **with no system prompt (or a one-line prompt)**.
3. Fine-tune with QLoRA SFT and evaluate the **unprompted trained model** directly against the **prompted original model** on strictly unseen queries.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **System Prompt** | Your production system prompt file (`system_prompt.txt`) | Yours | Target behavior to bake into weights |
| **User Query Set** | Representative anonymized user prompts (`queries.jsonl`) | Yours | Inputs for synthesis + unseen evaluation split |
| **Student Model** | `Qwen/Qwen3-4B` or `Qwen/Qwen3-8B` | Apache-2.0 | Prompt-free local model |
| **Optional Teacher / Judge** | Local model (`Qwen/Qwen3-8B` / `vllm://...`), CLI subscription (`cli:claude` / `cli:codex` / `cli:agy`), or BYO API with `--mask-pii` | Per chosen backend | Generates and filters prompted reference replies |
| **Starter Recipe** | `sft/qwen3-4b-qlora` · `distill/distill-qlora-8b-to-3b` | Apache-2.0 | Prompt-distilled SFT (or logit distillation when teacher and student share a vocabulary) |

---

## Step 1: Distill Your System Prompt Into Clean Unprompted Rows

`actuator data distill-prompt` holds back a disjoint evaluation split **before** generating training rows (80/20, or at least 10 held-out prompts when 30+ prompts are supplied) so your final comparison against the prompted baseline is completely unseen:

```bash
actuator data distill-prompt \
  --system-prompt @system_prompt.txt \
  --prompts queries.jsonl \
  --teacher vllm://http://localhost:8000/Qwen/Qwen3-8B \
  --student Qwen/Qwen3-4B \
  --judge cli:claude \
  --rubric @prompt_adherence_rubric.md \
  --out distilled_prompt_data
```

Inspect what `actuator data distill-prompt` wrote:
- `distilled_prompt_data/train_no_sysprompt.jsonl` — prompt-stripped `[user, assistant]` rows ready for SFT.
- `distilled_prompt_data/heldout_prompts.jsonl` — held-out queries built first and kept completely out of training.
- `distilled_prompt_data/distill_recipe.yaml` — validated, ready-to-run SFT recipe pointing at `train_no_sysprompt.jsonl`.
- `distilled_prompt_data/eval_plan.json` — evaluation plan comparing the unprompted trained model against the prompted base model on `heldout_prompts.jsonl`.
- `distilled_prompt_data/manifest.json` — accepted/rejected counts, rejection reasons, PII redaction summary, and SHA-256 digests of every file.

Validate the resulting rows and confirm the system prompt is absent from training inputs:

```bash
actuator data validate distilled_prompt_data/train_no_sysprompt.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B
```

---

## Step 2: Train the Unprompted Student Model

```bash
actuator train distilled_prompt_data/train_no_sysprompt.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --canary \
  --out runs/prompt-distilled-qwen3-4b

# Or run the generated, pre-validated SFT recipe directly:
# actuator run distilled_prompt_data/distill_recipe.yaml
```

> **Same-family teacher and student?** If both teacher and student share a tokenizer (for example `Qwen/Qwen3-8B` → `Qwen/Qwen3-4B`), you can also use logit distillation (`recipes/catalog/distill/distill-qlora-8b-to-3b.yaml`) to transfer token probability distributions directly alongside prompt-distilled text rows.

---

## Step 3: Score Unprompted Trained vs. Prompted Original

Verify two things before retiring your long system prompt:
1. Does the **unprompted trained model** beat the **unprompted base model** cleanly on held-out queries?
2. Does it match (or beat) the **prompted base model** while saving thousands of prompt tokens per turn?

```bash
# 1. Inspect standard Before/After Verdict and general canary retention
actuator explain runs/prompt-distilled-qwen3-4b --plain

# 2. Blind pairwise evaluation against the prompted reference on unseen queries
actuator eval runs/prompt-distilled-qwen3-4b \
  --against Qwen/Qwen3-4B \
  --prompts distilled_prompt_data/heldout_prompts.jsonl \
  --judge cli:claude \
  --rubric @prompt_adherence_rubric.md \
  --out runs/prompt-distilled-verdict
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and bake ./system_prompt.txt into Qwen/Qwen3-4B using representative queries in ./queries.jsonl:
1. Run `actuator doctor --json`.
2. Run `actuator data distill-prompt --system-prompt @system_prompt.txt --prompts ./queries.jsonl --teacher <my-teacher> --student Qwen/Qwen3-4B --out distilled_prompt_data --json` (adding `--judge`/`--rubric` and `--mask-pii` if configured) and verify `distilled_prompt_data/manifest.json` and `distilled_prompt_data/eval_plan.json`.
3. Validate `distilled_prompt_data/train_no_sysprompt.jsonl` with `--model Qwen/Qwen3-4B`, preview with `actuator train --dry-run --json` (or `actuator run distilled_prompt_data/distill_recipe.yaml --dry-run`), and train QLoRA SFT with `--canary`.
4. Run `actuator explain --json` and evaluate on `distilled_prompt_data/heldout_prompts.jsonl` to report prompt-token savings, rule adherence on unseen queries, and general canary retention.
```

---

## What to Check in Your Verdict

Inspect `distilled_prompt_data/manifest.json`, `runs/prompt-distilled-qwen3-4b/receipt.json`, and `runs/prompt-distilled-verdict/receipt.json` (`actuator explain --plain`) before retiring your system prompt:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Distillation acceptance & prompt stripping** | `distilled_prompt_data/manifest.json` & `actuator data validate` | High rubric acceptance rate, clean train/held-out separation, and zero system-prompt tokens remaining in `train_no_sysprompt.jsonl` |
| **Unseen adherence (vs. prompted base)** | `runs/prompt-distilled-verdict/receipt.json` | The unprompted trained model beats the unprompted base cleanly and matches (or beats) the prompted base model on `heldout_prompts.jsonl` |
| **Prompt token reduction** | Request input length in serving | Long system-prompt prefix drops to `0` (or a one-line header), cutting input token cost and time-to-first-token |
| **General canary & EOS sanity** | `runs/prompt-distilled-qwen3-4b/receipt.json` | General capability, `format-invariants`, and EOS termination stay intact without prompt-overfitting artifacts |

---

## Next Steps

- Want to combine prompt distillation with a custom brand persona and human-edit preference alignment? See **[Write Like Us: House Style SFT Then DPO](g5-house-style-then-dpo.md)** or **[Give Your Model a Character You Wrote](../safety-and-preference/p3-character-training.md)**.
- Want a dedicated local model that *scores* adherence to your rubric automatically? Continue to **[Train Your Own Judge](g7-train-your-own-judge.md)**.
