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
| **Biomedical Multiple-Choice QA** | [`iluvatarlabs/actuator-medmcqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-medmcqa-sft) (topic-disjoint slice of `openlifescienceai/medmcqa`) or full `openlifescienceai/medmcqa` | **Apache-2.0** | Biomedical exam questions, four options, answers, and explanations |
| **12 Clean Permissive Public Sources** | `openFDA MAUDE`, `FDA enforcement & drug labels`, `ClinicalTrials.gov`, `Open Targets`, `CIViC`, `PubMedQA`, `Evidence Inference`, `PHEE`, `DDXPlus`, `OnSIDES`, `BioNLI`, `Chia` | **Public domain / MIT / CC-BY-4.0** | Permissive non-PHI biomedical sources (BioDecision v2 source table) — zero credentialed PHI |
| **External Research-Only Bundle *(Download yourself)*** | `lighteternal/biodecision-v2-data` | **Research-only ("other" license on HF card)** | **Download yourself** for non-commercial evaluation only; never bundled as an Actuator default |
| **Epistemic Calibration Suite** | Built-in `--eval epistemic` + `--canary science` | Apache-2.0 | Zero-download paired ECE, Brier score, abstention matrix, and scientific canary |
| **Base Model** | `Qwen/Qwen3.5-4B` (12 GB+ GPU) or `Qwen/Qwen3-4B` (8 GB+ GPU / 16 GB Apple Silicon Mac) | Apache-2.0 | Compact biomedical specialist |
| **Starter Recipes** | `science/biomed-decision-sft` · `science/hypothesis-evidence-dpo` | Apache-2.0 | 2-stage QLoRA SFT + epistemic eval pipeline, plus optional calibrated preference follow-up |

> **Public records only — zero credentialed PHI:** Never send protected health information (PHI) or credentialed clinical EHR records to third-party APIs or public storage. Keep clinical data strictly local and use `--mask-pii` before any remote call.

---

## Step 1: Prepare a Clean `medmcqa` Subset With Grouped Splits & 5-Split Discipline

Flatten `openlifescienceai/medmcqa` (Apache-2.0) cleanly in Python so each row carries a grouping key (`subject_name` or `topic_name`) alongside `prompt` and `completion` — never rely on raw `--columns` joining on nested fields:

```python
import json
from datasets import load_dataset

ds = load_dataset("openlifescienceai/medmcqa", split="train")
letters = ("A", "B", "C", "D")
with open("medmcqa_prepared.jsonl", "w", encoding="utf-8") as fh:
    for row in ds:
        exp = (row.get("exp") or "").strip()
        cop = row.get("cop")
        if not exp or not isinstance(cop, int) or cop not in (0, 1, 2, 3):
            continue
        prompt = (
            f"Question: {row['question']}\nOptions:\n"
            f"A) {row['opa']}\nB) {row['opb']}\nC) {row['opc']}\nD) {row['opd']}\n"
            "Answer with the option letter and a brief explanation."
        )
        completion = f"{letters[cop]} — {exp}"
        group = (row.get("topic_name") or row.get("subject_name") or "general").strip()
        fh.write(
            json.dumps(
                {"prompt": prompt, "completion": completion, "topic_group": group},
                ensure_ascii=False,
            )
            + "\n"
        )
```

Validate formatting, audit group counts, check token masking, remove near-duplicates, and create a strictly group-stratified split (`0` cross-split topic leakage):

```bash
actuator data validate medmcqa_prepared.jsonl \
  --method sft \
  --group-by topic_group \
  --model Qwen/Qwen3.5-4B

actuator data split medmcqa_prepared.jsonl \
  --method sft \
  --group-by topic_group \
  --near-duplicates 0.9 \
  --out prepared_medmcqa
```

### The 5-Split Discipline & One-Scalar Prevalence Recalibration

When building a serious biomedical decision model from the 12 permissive public sources above, follow three habits that prevent silent deployment failures:

1. **Five disjoint splits (`train`, `dev`, `calibration`, `robustness`, `held-out test`):** Never tune temperature scaling or operating thresholds on your final unseen test split, and enforce `--group-by` plus `--near-duplicates` overlap checks across all splits.
2. **Deterministic robustness variants & cyclic option rotation:** Stress-test held-out items by flipping lab units (`mg/dL` vs. `mmol/L`), shifting numeric cutoffs, rotating answer letters `A/B/C/D` cyclically (catching position bias), and injecting `Not Enough Information (NEI)` cases where key labs are intentionally withheld.
3. **One-scalar log-odds prevalence recalibration:** Clinical System One (4B) demonstrated that when deploying a calibrated screening model to a site with a different disease prevalence, shifting predicted log-odds by a single prior scalar `log(p_target/(1-p_target)) - log(p_train/(1-p_train))` cut cross-site ECE from **`0.203 → 0.014`** without retraining a single weight. Apply this recalibration on a small labeled target-site `calibration` slice before automating any alert.

---

## Step 2: Train QLoRA SFT With `--eval epistemic` and `--canary science`

```bash
# Option A: One-command CLI
actuator train prepared_medmcqa/train.jsonl \
  --model Qwen/Qwen3.5-4B \
  --low-memory \
  --epochs 1 \
  --canary science \
  --eval epistemic \
  --out runs/biomed-decision-qwen35-4b

# Option B: Two-stage catalog PipelineRecipe (train + epistemic eval + science canary)
actuator run recipes/catalog/science/biomed-decision-sft.yaml \
  --data prepared_medmcqa/train.jsonl \
  --out runs/biomed-decision-pipeline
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

### Reference Pilot Run (Why `--eval epistemic` Matters)

| Variant | Hardware | Wall-Clock Time | Unseen Held-Out NLL | 10-Bin ECE (Lower Better) | Brier Score (Lower Better) | Verdict & Takeaway |
| --- | --- | --- | --- | --- | --- | --- |
| **Pilot: `Qwen/Qwen3-4B` QLoRA SFT (25 steps, 300 rows of `openlifescienceai/medmcqa`, `--eval epistemic`)** | RTX 3090 24 GB | `112.28 s` (`34.29 s` train) | `30/30` improved (`Δ -3.287`) | **`0.1049 -> 0.1448`** (worse) | **`0.1899 -> 0.4144`** (`p = 0.00267`) | **`NOT CERTIFIED (regressed)`** — NLL dropped sharply while confidence calibration degraded; `--eval epistemic` caught the overconfidence automatically (remedy: lower LR, `--preserve-kl`, or post-hoc calibration). |

---

## Next Steps

- Working with microscopy and histopathology figures instead of text-only questions? Continue to **[Pathology Figure Questions (Vision QLoRA)](l6-pathology-vision-qa.md)**.
- Want to score and rank wet-lab sequence variants directly from experimental assay measurements? Jump to **[Rank Your Assay's Variants](l7-assay-variant-ranking.md)**.
- Working with lab gels, chemical reaction diagrams, single-cell models, or containerized scientific agents? See **[Lab Imaging, Reaction Schemes, Single-Cell & Scientific Agents](l8-lab-imaging-and-chemistry-parsing.md)**.
