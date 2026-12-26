# Write Like Us: House Style SFT Then DPO

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/06-dpo-alignment.ipynb)

---

## What You Will Build

Style guides in system prompts rarely hold up over long documents: generic open models still slip back into filler intros ("Certainly! Here is a comprehensive overview..."), throat-clearing, and bloated bullet lists. Meanwhile, editorial and customer-support teams already produce the exact training signal needed every day: **first drafts and the final human-edited versions**.

In this guide you will run a clean two-stage pipeline:

1. **Stage 1 — House Style SFT:** Fine-tune on your approved, published examples so the model absorbs your structure, vocabulary, and formatting.
2. **Stage 2 — Human-Edit DPO:** Align on `(prompt, chosen=human_final, rejected=model_or_first_draft)` pairs so the model actively unlearns the specific phrasing habits your editors fix.
3. **Blind Pairwise Win Rate Verdict:** Judge Base vs. SFT vs. SFT+DPO on strictly unseen prompts with `actuator eval` and an **order-swapped blind judge** scoring against your own written style criteria (`--criteria @house_style_criteria.txt`), alongside length-controlled win rate and general canary retention.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Approved Style Examples** | Your published docs, support replies, or editorial samples (`house_style_sft.jsonl`) | Yours | Stage 1 SFT corpus |
| **Human Edit Pairs** | `(prompt, chosen=human_edited, rejected=unedited_draft)` (`house_style_edits.jsonl`) | Yours | Stage 2 DPO preference pairs |
| **Base Model** | `Qwen/Qwen3-8B` (16–24 GB GPU) or `Qwen/Qwen3-4B` (8 GB+ GPU / Apple Silicon Mac) | Apache-2.0 | Model aligned to house voice |
| **Pairwise Judge** | Local (`vllm://...` / `ollama://...`), CLI subscription (`cli:claude` / `cli:codex` / `cli:agy`), or BYO API | Per chosen backend | Blind order-swapped pairwise style judge |
| **Starter Recipes** | `sft/qwen3-8b-lora` · `preference/dpo-qwen3-8b-qlora` · `preference/mac-dpo-qwen3-4b` | Apache-2.0 | Safe SFT + low-LR (`1e-5`) DPO defaults |

---

## Step 1: Validate Both Datasets and Split Cleanly

Make sure your edit pairs use the standard `prompt`, `chosen`, `rejected` columns (or map custom columns with `--columns draft=rejected,final=chosen`):

```bash
# Stage 1 SFT data (approved writing samples)
actuator data validate house_style_sft.jsonl --method sft --model Qwen/Qwen3-8B
actuator data split house_style_sft.jsonl --method sft --near-duplicates 0.9 --out prepared_style_sft

# Stage 2 DPO data (human edits vs. drafts)
actuator data validate house_style_edits.jsonl --method dpo --model Qwen/Qwen3-8B
actuator data split house_style_edits.jsonl --method dpo --near-duplicates 0.9 --out prepared_style_dpo
```

Write a concise 5–8 line `house_style_criteria.txt` describing exactly what your editors reward (for example: direct opening sentence, active voice, concrete numbers, zero filler phrases, crisp paragraph length).

---

## Step 2: Run House Style SFT, Then DPO on Human Edits

You can run the two stages sequentially via CLI or compose them in one validated `PipelineRecipe` YAML:

### Option A — CLI Commands

```bash
# Stage 1: House Style SFT
actuator train prepared_style_sft/train.jsonl \
  --model Qwen/Qwen3-8B \
  --goal sft \
  --low-memory \
  --canary \
  --out runs/house-style-sft

# Stage 2: DPO on human edits starting from the Stage 1 adapter
actuator train prepared_style_dpo/train.jsonl \
  --model runs/house-style-sft/export-adapter \
  --goal preference \
  --low-memory \
  --judge cli:claude \
  --canary \
  --out runs/house-style-dpo
```

### Option B — Composable Linear `PipelineRecipe` (`house-style-pipeline.yaml`)

```yaml
schema: actuator.pipeline/v1
model: Qwen/Qwen3-8B
steps:
  - id: style_sft
    kind: sft
    config:
      dataset: prepared_style_sft/train.jsonl
      quantization: nf4          # with the next line: a small adapter on 4-bit weights
      lora: {}
  - id: style_dpo
    kind: dpo
    inputs:
      adapter: $style_sft.adapter
    config:
      dataset: prepared_style_dpo/train.jsonl
      quantization: nf4
      lora: {}
  - id: eval
    kind: eval_heldout
    inputs:
      adapter: $style_dpo.adapter
    config:
      data: prepared_style_dpo/unseen.jsonl
      canary: true
deliver: $style_dpo.adapter
```

```bash
actuator validate house-style-pipeline.yaml
actuator run house-style-pipeline.yaml --dry-run
actuator run house-style-pipeline.yaml
```

> **Apple Silicon Mac:** Start from `preference/mac-dpo-qwen3-4b` (`Qwen/Qwen3-4B` on native MLX) so both SFT and DPO run locally in unified memory.

---

## Step 3: Read the Blind Pairwise Win Rate & Compare Side by Side

```bash
# Score Base vs. SFT+DPO on unseen prompts against your written house-style criteria
actuator eval runs/house-style-dpo/export-adapter \
  --against Qwen/Qwen3-8B \
  --data prepared_style_dpo/unseen.jsonl \
  --judge cli:claude \
  --criteria @house_style_criteria.txt \
  --out runs/house-style-dpo-eval

# Print full Verdict: logprob margin, blind pairwise win rate, length-controlled win rate,
# position_consistency, and general canary retention
actuator explain runs/house-style-dpo --plain
actuator explain runs/house-style-dpo-eval --plain

# Spot-check real writing prompts side by side against the base model
actuator chat runs/house-style-dpo/export-adapter --compare Qwen/Qwen3-8B
```

Pay close attention to **Length-Controlled Win Rate** and **`position_consistency`**:
- If raw win rate rises only because answers became longer, length-controlled win rate exposes verbosity bias immediately.
- If `position_consistency` is low, tighten `house_style_criteria.txt` and calibrate the judge on 25 hand-graded examples (`--calibrate-judge hand_25.jsonl`).

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and run a House Style SFT -> DPO pipeline on ./house_style_sft.jsonl and ./house_style_edits.jsonl:
1. Run `actuator doctor --json` to pick Qwen/Qwen3-8B (16 GB+ GPU) or Qwen/Qwen3-4B (8–12 GB GPU / Apple Silicon Mac).
2. Validate and split both datasets with `--near-duplicates 0.9`, ensuring no prompt overlap between train and unseen splits.
3. Run Stage 1 SFT (`--goal sft`) with `--canary`, then Stage 2 DPO (`--goal preference`) from the Stage 1 adapter with `--canary`.
4. Score the DPO adapter against the base model with `actuator eval --data prepared_style_dpo/unseen.jsonl --judge <my-judge> --criteria @house_style_criteria.txt --out runs/house-style-dpo-eval`, then run `actuator explain --json` on both runs and the criteria evaluation to compare blind pairwise win rate, length-controlled win rate, and canary retention before recommending export.
```

---

## What to Check in Your Verdict

Compare `actuator explain runs/house-style-sft --plain`, `runs/house-style-dpo`, and `runs/house-style-dpo-eval` (or their `receipt.json` files) before exporting:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **DPO logprob margin** | `runs/house-style-dpo/receipt.json` | Positive held-out margin showing human-edited completions score above unedited drafts |
| **Blind pairwise win rate (vs. Base)** | `runs/house-style-dpo-eval/receipt.json` | Stage 2 (SFT + DPO) beats both untouched Base (`>50%`, significant paired `p`-value) and Stage 1 SFT alone under `@house_style_criteria.txt` |
| **Length-controlled win rate & `position_consistency`** | `runs/house-style-dpo-eval/receipt.json` | Gains hold after controlling for response length, and swapped `(Base, Trained)` orders agree consistently |
| **General canary & EOS sanity** | `receipt.json` (`--canary`, `format-invariants`) | General reasoning, formatting, and clean termination stay intact alongside the voice shift |

---

## Next Steps

- Have only single-response thumbs-up / thumbs-down ratings rather than matched edits? See **[Turn Thumbs Up and Down Into a Better Model](../safety-and-preference/p2-thumbs-up-kto.md)**.
- Want to compare `DPO`, `IPO/APO`, `KTO`, `ORPO`, and `SimPO` head to head? See **[Which Preference Method Fits My Data?](../safety-and-preference/p1-preference-methods.md)**.
