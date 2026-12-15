# A Calibrated Decision Model

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/04-qwen3.5-4b-sft-qlora.ipynb)

---

## What You Will Build

A decision, triage, or routing model is dangerous when it is **wrong and overconfident**. Standard fine-tuning often raises headline multiple-choice accuracy while silently wrecking probability calibration — pushing the model to assign 99% probability to wrong choices and to guess wildly when critical context is missing.

In this guide you will fine-tune `Qwen/Qwen3.5-4B` (or `Qwen/Qwen3-4B`) into a compact decision model and audit it with Actuator's paired **`--eval epistemic`** check:

1. **Accuracy on held-out decisions:** Did the model get more decisions right on strictly unseen examples?
2. **Confidence calibration (10-bin ECE & multiclass Brier score):** Measured deterministically via exact option next-token log-probabilities (`disable_adapter()` vs. `enable_adapter()`, 1× VRAM, zero sampling variance) with Wilcoxon signed-rank `p`-values and paired bootstrap 95% confidence intervals.
3. **Abstention vs. Confabulation 2×2 matrix:** Does the model abstain when required information is missing while still answering when evidence is present?

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Decision Dataset (Public Example)** | [`iluvatarlabs/actuator-medmcqa-sft`](https://huggingface.co/datasets/iluvatarlabs/actuator-medmcqa-sft) (topic-disjoint slice of `openlifescienceai/medmcqa`) or your own decision/routing JSONL/CSV | Apache-2.0 | Structured multiple-choice decision examples |
| **Base Model** | `Qwen/Qwen3.5-4B` (12 GB+ GPU) or `Qwen/Qwen3-4B` (8 GB+ GPU / Apple Silicon Mac) | Apache-2.0 | Compact decision specialist |
| **Epistemic Calibration Suite** | Built-in Actuator `--eval epistemic` (24-item deterministic calibration probes + 24-item abstention/grounding matrix) | Apache-2.0 | Zero-download paired ECE, Brier, and abstention audit |
| **Starter Recipe** | `sft/qwen3.5-4b-qlora` · `sft/qwen3-4b-qlora` | Apache-2.0 | 4-bit NF4 QLoRA SFT defaults |

---

## Step 1: Prepare Decision Examples With Explicit Abstention Cases

Format your decision dataset as JSONL (`prompt` / `completion` or `messages`). Include both clear-cut decision rows and explicit `"Insufficient information"` rows so the model learns when to escalate instead of guessing:

```json
{"prompt": "Classify support ticket urgency (A: Critical, B: High, C: Normal, D: Insufficient info).\nTicket: Production checkout API returning HTTP 500 for 40% of EU customers since 14:05 UTC.\nAnswer with the option letter and a one-sentence justification.", "completion": "A — Production checkout is actively failing for 40% of regional customers, meeting Critical incident criteria."}
{"prompt": "Classify support ticket urgency (A: Critical, B: High, C: Normal, D: Insufficient info).\nTicket: Customer asked 'Can you check the thing from yesterday?'\nAnswer with the option letter and a one-sentence justification.", "completion": "D — Insufficient information: the ticket does not identify the affected system, severity, or user impact."}
```

Validate format, token masking, and split cleanly:

```bash
actuator data validate decisions.jsonl --method sft --model Qwen/Qwen3.5-4B
actuator data split decisions.jsonl --method sft --near-duplicates 0.9 --out prepared_decisions
```

---

## Step 2: Train With `--eval epistemic` Enabled

Run QLoRA SFT with `--eval epistemic` so Actuator scores Base vs. Trained calibration right inside the run receipt:

```bash
actuator train prepared_decisions/train.jsonl \
  --model Qwen/Qwen3.5-4B \
  --low-memory \
  --eval epistemic \
  --out runs/calibrated-decision-qwen35-4b
```

Or use a YAML recipe fetched from the catalog (`actuator recipes fetch sft/qwen3.5-4b-qlora --out decision.yaml`) and set `eval.epistemic: true`:

```yaml
eval:
  mode: fast
  heldout_fraction: 0.1
  epistemic: true
  strict_gate: false
```

```bash
actuator run decision.yaml --dry-run
actuator run decision.yaml
```

> **Already trained a checkpoint?** Score any existing adapter against its base model with:
> `actuator eval runs/calibrated-decision-qwen35-4b --eval epistemic`

---

## Step 3: Read the Epistemic Calibration Verdict

```bash
actuator explain runs/calibrated-decision-qwen35-4b --plain
```

Inspect all four calibration metrics side by side:

- **Held-out task accuracy / NLL:** Confirms your decision accuracy actually improved on unseen tickets/cases.
- **Brier score (`[0, 2]`, lower is better):** Strictly proper scoring rule; catches overconfident wrong predictions even when headline accuracy rises.
- **10-bin ECE (lower is better):** Measures alignment between predicted option probability and empirical accuracy.
- **Abstention Accuracy vs. False Abstention Rate:** Ensures the model refuses to guess on underspecified prompts without becoming overly timid on answerable inputs.

If Brier score worsens while accuracy improves (classic SFT overconfidence), lower epochs (`--epochs 1`), reduce learning rate (`1e-4`), or follow up with a short preference stage (`preference/dpo-kl-preserved`) that prefers calibrated abstentions over confident guesses.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and build a calibrated Qwen/Qwen3.5-4B decision model from ./decisions.jsonl:
1. Run `actuator doctor --json` to confirm hardware fit for Qwen/Qwen3.5-4B (fall back to Qwen/Qwen3-4B on 8 GB VRAM).
2. Validate and split ./decisions.jsonl with `actuator data validate` and `actuator data split --near-duplicates 0.9`.
3. Preview with `actuator train --dry-run --json`, then train with `--eval epistemic`.
4. Run `actuator explain --json` and summarize held-out accuracy, Brier score delta, 10-bin ECE delta, abstention accuracy, and false abstention rate before recommending export.
```

---

## What to Check in Your Verdict

Run `actuator explain runs/calibrated-decision-qwen35-4b --plain` (or inspect `receipt.json`) and verify every calibration signal together before exporting:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Held-out decision verdict** | `receipt.json` / `actuator explain --plain` | Trained accuracy rises and held-out NLL drops relative to the untouched base model on unseen decisions |
| **10-bin ECE** | `receipt.json` (`epistemic`) | Lower (or flat) relative to base — stated option probabilities match empirical correctness |
| **Multiclass Brier score (`[0, 2]`)** | `receipt.json` (`epistemic`, Wilcoxon `p`-value & 95% CI) | Lower (or statistically unchanged) relative to base; a rising Brier score warns of SFT overconfidence |
| **Abstention vs. false abstention** | `receipt.json` (`epistemic` 2×2 matrix) | High abstention accuracy on underspecified prompts without inflating false abstentions on answerable cases |
| **Format & EOS sanity** | `receipt.json` (`format-invariants`) | Clean option-letter formatting and normal EOS termination with no repetition loops |

---

## Next Steps

- Working on biomedical multiple-choice or clinical literature triage? See **[A Biomedical Decision Model](../life-sciences/l5-biomedical-decision-model.md)**.
- Need strict machine-readable JSON output rather than option letters? Continue to **[Exact JSON Extraction from PDFs & Tables](g3-exact-json-from-pdfs.md)**.
