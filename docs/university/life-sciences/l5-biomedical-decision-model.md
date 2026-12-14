# A Biomedical Decision Model

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/04-qwen3.5-4b-sft-qlora.ipynb)

---

## What You Will Build

> **Research & educational use only:** This tutorial demonstrates fine-tuning and epistemic calibration mechanics on public biomedical exam questions. Models trained here are **not** certified clinical tools and must not be used for medical diagnosis or patient care.

In biomedical Q&A and triage research, headline multiple-choice accuracy alone is misleading: a model that gets 5% more questions right while doubling its overconfidence on wrong answers is actively worse in scientific workflows.

In this guide you will train a compact `Qwen/Qwen3.5-4B` (or `Qwen/Qwen3-4B`) biomedical decision model on **`openlifescienceai/medmcqa` (Apache-2.0)** and evaluate both accuracy and calibration via Actuator's **`--eval epistemic`** and **`--canary science`**:

1. Prepare a clean, deduplicated split of `openlifescienceai/medmcqa` (Apache-2.0).
2. Fine-tune with 4-bit QLoRA SFT (`sft/qwen3.5-4b-qlora`).
3. Measure exact paired **10-bin Expected Calibration Error (ECE)**, **multiclass Brier score** (`[0, 2]`, lower is better), **Abstention Accuracy**, and **False Abstention Rate** via exact option log-probabilities (`disable_adapter()` vs. `enable_adapter()`, 1× VRAM, zero sampling noise).

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Biomedical Multiple-Choice QA** | `openlifescienceai/medmcqa` | **Apache-2.0** | Biomedical exam questions, four options, answers, and explanations |
| **Epistemic Calibration Suite** | Built-in `--eval epistemic` + `--canary science` | Apache-2.0 | Zero-download paired ECE, Brier score, abstention matrix, and scientific canary |
| **Base Model** | `Qwen/Qwen3.5-4B` (12 GB+ GPU) or `Qwen/Qwen3-4B` (8 GB+ GPU / 16 GB Apple Silicon Mac) | Apache-2.0 | Compact biomedical specialist |
| **Starter Recipes** | `sft/qwen3.5-4b-qlora` · `science/hypothesis-evidence-dpo` | Apache-2.0 | QLoRA SFT + optional calibrated preference follow-up |

---

## Step 1: Prepare a Clean `medmcqa` Subset and Validate Token Masking

Format `openlifescienceai/medmcqa` rows into clean `prompt` / `completion` JSONL (optionally mixing in explicit "insufficient information" abstention items if you want calibrated abstention on underspecified biomedical questions):

```json
{"prompt": "Question: Which enzyme catalyzes the rate-limiting step of glycolysis?\nOptions:\nA) Hexokinase\nB) Phosphofructokinase\nC) Pyruvate kinase\nD) Aldolase\nAnswer with the option letter and a brief explanation.", "completion": "B — Phosphofructokinase catalyzes the committed, rate-limiting phosphorylation of fructose-6-phosphate in glycolysis."}
```

Validate formatting, check token masking, remove near-duplicates, and split cleanly:

```bash
actuator data validate medmcqa_prepared.jsonl \
  --method sft \
  --model Qwen/Qwen3.5-4B

actuator data split medmcqa_prepared.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --out prepared_medmcqa
```

---

## Step 2: Train QLoRA SFT With `--eval epistemic` and `--canary science`

```bash
actuator train prepared_medmcqa/train.jsonl \
  --model Qwen/Qwen3.5-4B \
  --low-memory \
  --epochs 1 \
  --canary science \
  --eval epistemic \
  --out runs/biomed-decision-qwen35-4b
```

> **Optional calibrated DPO follow-up:** If SFT raises held-out accuracy but nudges Brier score slightly upward (overconfidence), fetch `science/hypothesis-evidence-dpo` (`actuator recipes fetch science/hypothesis-evidence-dpo --out biomed-dpo.yaml`) and align on calibrated vs. overconfident answer pairs with `eval.epistemic: true`.

---

## Step 3: Read the Epistemic Calibration Verdict

```bash
actuator explain runs/biomed-decision-qwen35-4b --plain
```

Evaluate four numbers together before accepting the run:

1. **Held-out biomedical accuracy / NLL:** Did performance improve significantly on unseen `medmcqa` questions?
2. **Multiclass Brier score (`[0, 2]`, lower is better) & Wilcoxon `p`-value:** Did probability calibration improve or hold steady rather than becoming sharply overconfident?
3. **10-bin ECE (lower is better):** Do stated option probabilities align with actual empirical correctness?
4. **Abstention vs. False Abstention & `--canary science`:** Does the model still abstain honestly when evidence is missing and retain broader scientific competence?

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train a calibrated biomedical decision model on openlifescienceai/medmcqa (Apache-2.0):
1. Run `actuator doctor --json` and select Qwen/Qwen3.5-4B (or Qwen/Qwen3-4B on 8 GB VRAM / Apple Silicon Mac).
2. Format, validate (`actuator data validate --model`), and deduplicate (`actuator data split --near-duplicates 0.9`) a clean medmcqa split with zero train/unseen leakage.
3. Preview with `actuator train --dry-run --json`, then run 1-epoch QLoRA SFT with `--canary science --eval epistemic`.
4. Run `actuator explain --json` and report held-out accuracy, Brier score delta, 10-bin ECE delta, abstention accuracy, false-abstention rate, and scientific canary retention.
```

---

## What to Check in Your Verdict

Run `actuator explain runs/biomed-decision-qwen35-4b --plain` (or inspect `receipt.json`) and evaluate accuracy, calibration, and abstention together:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Unseen `medmcqa` accuracy / NLL** | `receipt.json` / `actuator explain --plain` | Clear paired accuracy gain and lower NLL relative to the untouched base model on unseen questions |
| **10-bin ECE & Brier score (`[0, 2]`)** | `receipt.json` (`epistemic`, Wilcoxon `p`-value & 95% CI) | Lower (or steady) Brier score and ECE; if Brier climbs while accuracy rises, lower epochs or follow up with `science/hypothesis-evidence-dpo` |
| **Abstention vs. false abstention** | `receipt.json` (`epistemic` 2×2 matrix) | Honest abstention when evidence is insufficient without over-refusing answerable questions |
| **Scientific canary retention** | `receipt.json` (`--canary science`) | Broader scientific accuracy and formatting remain intact after domain SFT |

---

## Next Steps

- Working with microscopy and histopathology figures instead of text-only questions? Continue to **[Pathology Figure Questions (Vision QLoRA)](l6-pathology-vision-qa.md)**.
- Want to score and rank wet-lab sequence variants directly from experimental assay measurements? Jump to **[Rank Your Assay's Variants](l7-assay-variant-ranking.md)**.
