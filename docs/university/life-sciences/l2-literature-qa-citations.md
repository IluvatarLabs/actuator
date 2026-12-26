# Literature Q&A That Cites and Abstains

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/07-grpo-reasoning-gsm8k.ipynb)

---

## What You Will Build

Biomedical literature assistants fail in two predictable ways: they invent plausible-looking PMIDs/DOIs that do not exist in the provided abstracts, and they answer confidently even when the abstract explicitly says the evidence is inconclusive (`maybe` / insufficient).

In this guide you will train a grounded literature QA model in two composable stages:

1. **Stage 1 — Grounded Literature SFT (`science/lit-qa-grounded-sft`):** Warm-start `Qwen/Qwen3-4B` on real biomedical literature abstracts from `qiaojin/PubMedQA` (MIT license) so it learns concise evidence-based answers.
2. **Stage 2 — Provenance GRPO (`env:sci-provenance`):** Optimize directly against Actuator's deterministic zero-dependency provenance verifier, which enforces:
   - **Hard zero (`0.0`)** for any fabricated bracketed citation ID, DOI, or PMID not present in `sources`.
   - **Numeric fidelity checking** on reported p-values, sample sizes, percentages, and confidence intervals against the cited source passage.
   - **Explicit abstention rewards** when `evidence_status == "insufficient"`, while penalizing false abstentions on answerable abstracts.
3. **Honest Evaluation:** Measure exact match on held-out `pqa_labeled` alongside `--canary science` and `--eval epistemic`.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Biomedical Literature QA** | [`iluvatarlabs/actuator-pubmedqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-pubmedqa-sft) (PMID-disjoint slice of `qiaojin/PubMedQA`) or raw `qiaojin/PubMedQA` (`pqa_artificial` / `pqa_labeled`) | **MIT** | Real biomedical abstracts, questions, long answers, and `yes`/`no`/`maybe` decisions |
| **Provenance Verifier** | Built-in `env:sci-provenance` (pure Python stdlib, zero external deps) | Apache-2.0 | Deterministic citation, DOI/PMID, numeric-drift, and abstention reward |
| **Base Model** | `Qwen/Qwen3-4B` (8–12 GB+ GPU or 16 GB Apple Silicon Mac for SFT) | Apache-2.0 | Grounded literature specialist |
| **Starter Recipe** | `science/lit-qa-grounded-sft` | Apache-2.0 | Grounded scientific SFT baseline (`--canary science`) |

---

## Step 1: Grounded Literature SFT on `qiaojin/PubMedQA`

Fetch `science/lit-qa-grounded-sft` or run `actuator train` directly on `qiaojin/PubMedQA` (holding out an unseen evaluation split from `pqa_labeled` cleanly before training):

```bash
# Fetch the science starter recipe and customize it for PubMedQA
actuator recipes fetch science/lit-qa-grounded-sft --out pubmed-grounded-sft.yaml

# Or launch directly via CLI mapping question+context -> prompt and long_answer -> completion
actuator train qiaojin/PubMedQA/pqa_labeled/train \
  --columns question+context=prompt,long_answer=completion \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --canary science \
  --eval epistemic \
  --out runs/pubmed-grounded-sft
```

> **Prevent train-on-test leakage:** If you fine-tune on `pqa_artificial` and evaluate on `pqa_labeled`, run `actuator data split` with `--near-duplicates 0.9` and verify zero PMID overlap between training rows and your `pqa_labeled` test split.

---

## Step 2: Sharpen Citation & Abstention Discipline With `env:sci-provenance` GRPO

Now chain a GRPO stage from the SFT adapter using `env:sci-provenance`. Each task supplies structured `sources` (`doc_id`, optional `doi` / `pmid`, `text`) and `evidence_status` (`"present"` or `"insufficient"`):

```bash
# Run built-in env:sci-provenance tasks or pass your own PubMed provenance JSONL
actuator train env:sci-provenance \
  --model runs/pubmed-grounded-sft/export-adapter \
  --low-memory \
  --steps 200 \
  --canary science \
  --eval epistemic \
  --out runs/pubmed-provenance-grpo
```

Or compose both stages into a single validated `PipelineRecipe` (`lit-qa-provenance-pipeline.yaml`):

```yaml
schema: actuator.pipeline/v1
model: Qwen/Qwen3-4B
steps:
  - id: lit_sft
    kind: sft
    config:
      dataset: iluvatarlabs/actuator-pubmedqa-sft   # PubMedQA as prompts and answers
      quantization: nf4          # with the next line: a small adapter on 4-bit weights
      lora: {}
      canary: science
  - id: provenance_grpo
    kind: grpo
    inputs:
      adapter: $lit_sft.adapter
    config:
      environment: env:sci-provenance
      steps: 200
      quantization: nf4
      lora: {}
      canary: science
  - id: audit
    kind: eval_epistemic
    inputs:
      adapter: $provenance_grpo.adapter
deliver: $provenance_grpo.adapter
```

```bash
actuator validate lit-qa-provenance-pipeline.yaml
actuator run lit-qa-provenance-pipeline.yaml --dry-run
```

---

## Step 3: Inspect the Verdict, Citation Fidelity, and Abstention Matrix

```bash
actuator explain runs/pubmed-provenance-grpo --plain
```

Check four concrete signals:
1. **Fabricated citation rate:** Should drop toward `0%` after `env:sci-provenance` GRPO because every hallucinated `[doc-id]`, DOI, or PMID earns a hard `0.0`.
2. **Numeric drift:** Confirm reported sample sizes, percentages, and p-values match the cited source abstracts.
3. **Abstention vs. False Abstention (`--eval epistemic`):** Confirm the model abstains on `insufficient` / `maybe` evidence without refusing answerable abstracts.
4. **Exact match on unseen `pqa_labeled`:** Compare Base vs. SFT vs. SFT+GRPO on the strictly held-out test split.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and build a citation-grounded biomedical QA model on qiaojin/PubMedQA (MIT):
1. Run `actuator doctor --json` and verify hardware fit for Qwen/Qwen3-4B.
2. Run Stage 1 grounded SFT on PubMedQA (`--canary science --eval epistemic`) with a strictly held-out unseen split, previewing first with `--dry-run --json`.
3. Chain Stage 2 GRPO against `env:sci-provenance` from the Stage 1 adapter.
4. Run `actuator explain --json` on both runs and report unseen accuracy, fabricated-citation reward, abstention accuracy, false-abstention rate, and scientific canary retention.
```

---

## What to Check in Your Verdict

Compare `actuator explain runs/pubmed-grounded-sft --plain` and `actuator explain runs/pubmed-provenance-grpo --plain` (or their `receipt.json` files) across both stages before exporting:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Unseen `pqa_labeled` accuracy** | `receipt.json` / `actuator explain --plain` | Stage 1 SFT and Stage 2 GRPO improve over untouched `Qwen/Qwen3-4B` on strictly held-out `pqa_labeled` items with zero PMID overlap |
| **`env:sci-provenance` reward & citation fidelity** | `runs/pubmed-provenance-grpo/receipt.json` | Fabricated `[doc-id]`, DOI, and PMID citations drop toward `0%` and reported p-values, sample sizes, and percentages match cited abstracts |
| **Abstention vs. false abstention** | `receipt.json` (`--eval epistemic`) | High abstention accuracy on `insufficient` / `maybe` abstracts without refusing answerable questions |
| **Scientific canary retention** | `receipt.json` (`--canary science`) | General scientific competence and formatting remain intact after RL |

### Reference Pilot Run

| Variant | Hardware | Wall-Clock Time | Unseen Held-Out Result | Generation Sanity / Notes |
| --- | --- | --- | --- | --- |
| **Stage 1 Pilot: `Qwen/Qwen3-4B` QLoRA SFT (25 steps, 300 rows of `qiaojin/PubMedQA` `pqa_labeled`, `--eval fast`)** | RTX 3090 24 GB | `219.69 s` (`43.65 s` train) | **CERTIFIED:** mean NLL **`4.366 -> 1.612`** (`30/30` improved, `0` worse; `Δ -2.754`, 95% CI `[+2.435, +3.127]`, Wilcoxon `p = 9.13e-07`) | `4/5` greedy replies stopped cleanly (`1/5` looped `'Verdict: yes'`, illustrating why loop sanity + Stage 2 GRPO matter) |

---

## Next Steps

- Need the model to write and run reproducible statistical hypothesis tests in Python? Continue to **[Valid Hypothesis Tests by Reinforcement Learning](l3-hypothesis-tests-rl.md)**.
- Focused on calibrated clinical/biomedical multiple-choice confidence? Jump to **[A Biomedical Decision Model](l5-biomedical-decision-model.md)**.
