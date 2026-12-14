# Train Your Own Judge

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/06-dpo-alignment.ipynb)

---

## What You Will Build

Relying on a hosted frontier API to grade thousands of RL rollouts, synthetic data candidates, or production chats quickly becomes slow, expensive, and impossible for confidential data. Equally risky is spinning up an unverified local judge that disagrees with your domain experts half the time.

In this guide you will build and validate a **local judge** tailored to your exact rubric:

1. **Path A — Scalar Reward Model (`kind: reward`):** Train a compact sequence-classification scoring head (`AutoModelForSequenceClassification`, `num_labels=1`) on `(prompt, chosen, rejected)` pairs so every candidate response gets a fast, deterministic scalar score in milliseconds.
2. **Path B — Generative Rubric Judge (SFT):** Fine-tune a small model to output structured rubric scores plus quoted evidence rationales.
3. **25-Row Human Calibration (`--calibrate-judge hand_25.jsonl`):** Before trusting your judge over hundreds of prompts, verify exact human-vs-judge agreement (%) and **Cohen's kappa** on 25 hand-graded examples — printed right alongside every Verdict.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Public Starter Preference Pairs** | `nvidia/HelpSteer3` or `HuggingFaceH4/ultrafeedback_binarized` | CC-BY-4.0 / MIT | Starter pairs for training a general reward/judge model |
| **Reward Model Benchmark (Optional)** | `allenai/reward-bench-2` | ODC-BY | Unseen sanity check for general preference scoring |
| **Your Domain Rubric & Calibration Set** | Your scored `(prompt, chosen, rejected)` pairs + `hand_25.jsonl` (25 hand-graded rows) | Yours | Domain-specific training + mandatory human agreement calibration |
| **Base Model** | `Qwen/Qwen3-4B` (8–12 GB GPU) or `Qwen/Qwen3-8B` (16–24 GB GPU) | Apache-2.0 | Backbone for `kind: reward` or generative rubric judge |

---

## Step 1: Prepare Preference Pairs and Your 25-Row Calibration Set

Validate your preference dataset for reward-model training (`prompt`, `chosen`, `rejected`):

```bash
actuator data validate judge_pairs.jsonl --method reward --model Qwen/Qwen3-4B
actuator data split judge_pairs.jsonl --method reward --near-duplicates 0.9 --out prepared_judge
```

Separately, grade **25 representative unseen examples** by hand in `hand_25.jsonl` (never included in `prepared_judge/train.jsonl`):

```json
{"prompt": "Explain how to rotate an expired TLS certificate on our gateway.", "response": "Run certctl rotate --service gateway, reload nginx, and confirm the new expiry date with openssl s_client.", "human_label": "pass"}
{"prompt": "Explain how to rotate an expired TLS certificate on our gateway.", "response": "Simply disable HTTPS verification in production so the error disappears.", "human_label": "fail"}
```

---

## Step 2: Train a Scalar Reward Head (`kind: reward`)

Create `reward-judge.yaml` using Actuator's built-in `transform.kind: reward` trainer (`AutoModelForSequenceClassification` with `num_labels=1` and `SEQ_CLS` LoRA):

```yaml
run:
  id: local-reward-judge
  seed: 42

model: Qwen/Qwen3-4B
quantization: nf4

lora:
  r: 16
  alpha: 16
  dropout: 0.0
  targets: all-linear

transform:
  kind: reward
  dataset: prepared_judge/train.jsonl

budget:
  epochs: 1

training:
  engine: actuator
  learning_rate: 5e-5
  lr_scheduler_type: cosine
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_length: 2048
  per_device_train_batch_size: 2
  gradient_accumulation_steps: 4
  optim: paged_adamw_8bit
  gradient_checkpointing: true
  expandable_segments: true

eval:
  mode: fast
  heldout_fraction: 0.1
  strict_gate: false

export:
  format: adapter

report: runs/local-reward-judge/
```

Validate, preview, and run:

```bash
actuator validate reward-judge.yaml
actuator run reward-judge.yaml --dry-run
actuator run reward-judge.yaml
```

Inspect held-out pairwise ranking accuracy (how often the trained scoring head ranks `chosen` above `rejected` on unseen pairs):

```bash
actuator explain runs/local-reward-judge --plain
```

---

## Step 3: Calibrate a Local Rubric Judge on 25 Hand-Graded Rows

If you trained a generative rubric judge (or want to validate any local vLLM / Ollama / CLI judge against your team's standards), run `actuator eval` with `--calibrate-judge hand_25.jsonl`:

```bash
actuator eval runs/my-candidate-model \
  --against Qwen/Qwen3-4B \
  --prompts unseen_eval_prompts.jsonl \
  --rubric @my_rubric.md \
  --judge vllm://http://localhost:8000/my-local-judge \
  --calibrate-judge hand_25.jsonl \
  --out runs/calibrated-judge-verdict
```

Actuator prints exact **human-vs-judge agreement (%)** and **Cohen's kappa** directly inside the Verdict. If kappa is weak, tighten ambiguous rubric wording first and rerun calibration before trusting the judge at scale or wiring it into `actuator data generate --best-of 4 --reward 'judge:...'` or GRPO (`rl/grpo-llm-judge-rubric`).

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train + calibrate a local judge from ./judge_pairs.jsonl and ./hand_25.jsonl:
1. Run `actuator doctor --json` and validate ./judge_pairs.jsonl with `--method reward --model Qwen/Qwen3-4B`.
2. Split with `--near-duplicates 0.9` and verify zero overlap with ./hand_25.jsonl.
3. Write a `transform.kind: reward` YAML recipe, check it with `actuator validate --json` and `actuator run --dry-run`, then train.
4. Run `actuator explain --json` to report held-out pairwise ranking accuracy, and verify `--calibrate-judge ./hand_25.jsonl` agreement and Cohen's kappa before recommending downstream use.
```

---

## What to Check in Your Verdict

Run `actuator explain runs/local-reward-judge --plain` and `actuator explain runs/calibrated-judge-verdict --plain` (or inspect each `receipt.json`) before wiring your judge into data filtering or RL:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Held-out pairwise accuracy** | `runs/local-reward-judge/receipt.json` | Trained `kind: reward` head ranks `chosen` above `rejected` well above the untrained ~50% random-head baseline on unseen pairs |
| **25-row human agreement (%)** | `runs/calibrated-judge-verdict/receipt.json` (`--calibrate-judge`) | High exact agreement between your judge and your 25 hand-graded rows in `hand_25.jsonl` |
| **Cohen's kappa (`κ`)** | `runs/calibrated-judge-verdict/receipt.json` | Strong chance-corrected agreement; if `κ` is weak, tighten ambiguous wording in `my_rubric.md` and recalibrate before scaling up |
| **Train/calibration separation** | `prepared_judge/split.json` | Zero prompt overlap between training pairs, held-out pairs, and `hand_25.jsonl` |

---

## Next Steps

- Use your calibrated judge as an RL reward signal via `recipes/catalog/rl/grpo-llm-judge-rubric.yaml`.
- Applying `kind: reward` to rank experimental lab sequences? See **[Rank Your Assay's Variants](../life-sciences/l7-assay-variant-ranking.md)**.
