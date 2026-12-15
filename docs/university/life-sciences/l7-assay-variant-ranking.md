# Rank Your Assay's Variants: The Design–Build–Test–Learn Loop

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/06-dpo-alignment.ipynb)

---

## Why This Matters: Turning Wet-Lab Measurements Into a Held-Out Verdict

Every protein engineering, promoter screening, guide-RNA optimization, peptide design, or medicinal-chemistry team runs the same **design–build–test–learn** loop:

1. **Design** a library of candidate variants (promoters, peptides, guide RNAs, or small-molecule SMILES).
2. **Build & Test** them in an experimental assay, producing a table of `(sequence_or_structure, measurement)` rows (for example expression level, catalytic activity, thermostability, or binding affinity).
3. **Learn** from the measurements to pick better candidates for the next experimental round.

The single question that determines whether post-training actually helped your lab is identical to Actuator's **Verdict**:

> **Did training on Round 1's assay measurements make the model rank unseen variants more accurately on measurements it never trained on?**

You do **not** need a complex reinforcement-learning simulator or a frontier API to answer that question. Pairwise experimental comparisons ("Variant A expressed higher than Variant B by more than assay noise") map directly onto Actuator's built-in **`transform.kind: reward`** trainer — which attaches a one-output scalar scoring head (`AutoModelForSequenceClassification`, `num_labels=1`) and optimizes pairwise Bradley-Terry ranking loss.

### Why This Works Even at Small Lab Scales (Profluent 96-Example Proof)

Two published experimental findings anchor this workflow:

1. **Low-N DBTL works (Profluent proof):** Across 13 protein-design tasks, fine-tuning on **just 96 wet-lab examples** captured most of a **`+18.6 percentage-point`** ranking gain on held-out next-round designs. You do not need 100,000 measurements to start closing the design–build–test–learn loop.
2. **Validity beats brute-force throughput:** Raising candidate validity from `10% → 20%` beats generating 100× more unvalidated sequences — and **recording non-binders and failed expressions with the same rigor as hits** gives pairwise ranking the negative examples it needs to separate true signal from noise.

---

## Choosing a Compatible Backbone

- **Causal text backbones (supported today):** Actuator's `transform.kind: reward` loads causal language model backbones via `AutoModelForSequenceClassification` (`num_labels=1`) with `SEQ_CLS` LoRA (`Qwen/Qwen3-4B`, `Qwen/Qwen3-8B`, `meta-llama/Llama-3.1-8B-Instruct`, and similar standard causal text models with tokenizers and chat templates). Representing promoters, peptides, mutations, or SMILES strings inside structured text prompts works out of the box on this path.
- **Specialized DNA / genomic foundation backbones:** Non-chat DNA or genomic sequence models that use custom nucleotide tokenizers, bidirectional encoders, or custom remote model code may require extra validation. Always run `actuator validate` and a small smoke run before committing a full screening library to a specialized genomic architecture.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Catalog Recipe** | `science/assay-variant-reward` (`recipes/catalog/science/assay-variant-reward.yaml`) | Apache-2.0 | `PipelineRecipe` using `method: reward` (`dataset: null` — supply your own grouped assay pairs with `--data`) |
| **Assay Measurements Table** | Your lab's `assay_round1.csv` (`variant_id`, `sequence`, `assay_value`, `replicate_std`) | Yours | Experimental sequences/compounds and quantitative readouts (include non-binders!) |
| **Open Public Small-Molecule Assay Practice Set** | OpenADMET CYP Inhibition Blind Challenge (`openadmet/cyp-challenge-train-test`, ~1,500 dose-response curves + 750-compound analog-expansion test) | Verify exact HF dataset card license before commercial redistribution | Teaches noise-floor-aware evaluation (`MA-ST-RAE`, assigning zero error inside an assay's dose-response credible interval) alongside an honest RDKit/LightGBM baseline |
| **Base Model (Text-Prompted Backbone)** | `Qwen/Qwen3-4B` (8–12 GB GPU) or `Qwen/Qwen3-8B` (16–24 GB GPU) | Apache-2.0 | Backbone for `kind: reward` (`AutoModelForSequenceClassification`, `num_labels=1`) |
| **Candidate Selection (Next Round)** | Trained scoring head + `actuator search` / top-K ranking with diversity filtering | Apache-2.0 | Prioritizes next-round experimental designs |

---

## Step 1: Split Variants *First*, Then Build Better/Worse Pairs

**Never build pairs first and split pairs randomly afterward.** If Variant X appears in a training pair and also in a test pair, your held-out ranking accuracy is leaked. Always partition **unique variants** (or mutation clusters / scaffolds) into `train_variants` and `unseen_variants` *before* forming pairs, and only pair variants whose measurement gap exceeds your assay noise floor (`delta >= 2 * replicate_std`):

```python
# pair_assay_variants.py — build leak-free pairwise ranking data from assay_round1.csv
import csv
import json
import random
from pathlib import Path

PROMPT = (
    "Score the predicted activity of the following bacterial promoter variant "
    "in our GFP expression assay:"
)
MIN_GAP = 0.25  # minimum assay difference above experimental replicate noise
MAX_PAIRS_PER_SPLIT = 2000
SEED = 42

rows = list(csv.DictReader(Path("assay_round1.csv").open(encoding="utf-8")))
rng = random.Random(SEED)
rng.shuffle(rows)

cut = max(1, int(0.8 * len(rows)))
splits = {"train": rows[:cut], "unseen": rows[cut:]}

for split_name, split_rows in splits.items():
    pairs = []
    for i in range(len(split_rows)):
        for j in range(i + 1, len(split_rows)):
            a, b = split_rows[i], split_rows[j]
            va, vb = float(a["assay_value"]), float(b["assay_value"])
            if abs(va - vb) < MIN_GAP:
                continue
            hi, lo = (a, b) if va > vb else (b, a)
            pairs.append({
                "prompt": PROMPT,
                "chosen": f"Sequence: {hi['sequence']}",
                "rejected": f"Sequence: {lo['sequence']}",
            })
    rng.shuffle(pairs)
    out_path = Path(f"assay_pairs_{split_name}.jsonl")
    out_path.write_text(
        "\n".join(json.dumps(p) for p in pairs[:MAX_PAIRS_PER_SPLIT]) + "\n",
        encoding="utf-8",
    )
    print(f"{split_name}: {len(split_rows)} unique variants -> {min(len(pairs), MAX_PAIRS_PER_SPLIT)} pairs")
```

Validate your generated pairs with Actuator before training:

```bash
actuator data validate assay_pairs_train.jsonl --method reward --model Qwen/Qwen3-4B
```

---

## Step 2: Train a Scalar Scoring Head (`transform.kind: reward`)

Create `assay-variant-ranker.yaml`:

```yaml
run:
  id: assay-variant-ranker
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
  dataset: assay_pairs_train.jsonl

budget:
  epochs: 2

training:
  engine: actuator
  learning_rate: 5e-5
  lr_scheduler_type: cosine
  warmup_ratio: 0.1
  weight_decay: 0.01
  max_length: 1024
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 2
  optim: paged_adamw_8bit
  gradient_checkpointing: true
  expandable_segments: true
  save_steps: 50
  save_total_limit: 2

eval:
  mode: fast
  heldout_fraction: 0.1
  strict_gate: false

control:
  safety:
    nan_guard: true
    zclip: true

export:
  format: adapter

report: runs/assay-variant-ranker/
```

Validate, preview, and train (or run the catalog recipe `recipes/catalog/science/assay-variant-reward.yaml` directly with `--data assay_pairs_train.jsonl`):

```bash
# Option A: Run your custom YAML
actuator validate assay-variant-ranker.yaml
actuator run assay-variant-ranker.yaml --dry-run
actuator run assay-variant-ranker.yaml

# Option B: Run the catalog PipelineRecipe directly
actuator run recipes/catalog/science/assay-variant-reward.yaml \
  --data assay_pairs_train.jsonl \
  --out runs/assay-variant-reward
```

---

## Step 3: Measure Ranking Agreement on Strictly Held-Out Variants

Inspect Actuator's Verdict first:

```bash
actuator explain runs/assay-variant-ranker --plain
```

Then score every variant in your **strictly unseen variant set** (`assay_pairs_unseen.jsonl` and its underlying held-out variant table) to compute:

1. **Pairwise concordance (accuracy):** What fraction of unseen `(higher, lower)` variant pairs separated by `>= MIN_GAP` does the trained scoring head order correctly compared to the untrained baseline (~50%)?
2. **Spearman rank correlation (`ρ`) & top-decile enrichment:** Across all unseen variants, how strongly do predicted scalar scores correlate with actual experimental assay measurements, and how many true top-10% performers land in the model's top-10% picks?
3. **Assay noise-floor metric (`MA-ST-RAE`) & trivial LightGBM/RDKit baseline:** On small-molecule SAR sets like `openadmet/cyp-challenge-train-test`, evaluate with `MA-ST-RAE` (zero error inside the assay's dose-response credible interval) and print an honest **RDKit Morgan-fingerprint + LightGBM** (or k-mer/embedding + Ridge/LightGBM for sequences) baseline on the exact same grouped split. On purely tabular numeric SMILES tables with zero protocol context, RDKit + LightGBM is fast and hard to beat; ship the LLM reward head only if it beats or complements the fast baseline on unseen next-round variants.

Only promote the model to prioritize your next wet-lab library if unseen pairwise concordance and top-decile enrichment beat baseline significantly. Once validated, score a large library of proposed mutations or compounds in batch and pair the top-ranked candidates with diversity constraints (or hyperparameter/candidate search via `actuator search`) to design the next experimental round.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and build a leak-free assay variant ranker from ./assay_round1.csv:
1. Run `actuator doctor --json` and confirm hardware fit for Qwen/Qwen3-4B (note: use a causal text backbone today; do not assume native DNA foundation backbones work without first running an explicit compatibility smoke check).
2. Split unique variants (or sequence clusters) 80/20 BEFORE building pairwise `(chosen, rejected)` rows filtered by `MIN_GAP` above assay replicate noise, so zero unseen variants leak into training pairs.
3. Validate `assay_pairs_train.jsonl` with `actuator data validate --method reward --model Qwen/Qwen3-4B`, write a `transform.kind: reward` YAML recipe, check it with `actuator validate --json` and `actuator run --dry-run`, and train.
4. Run `actuator explain --json` and compute unseen pairwise concordance and Spearman rank correlation on the held-out variants before proposing next-round candidates.
```

---

## What to Check in Your Verdict

Inspect `runs/assay-variant-ranker/receipt.json` (`actuator explain runs/assay-variant-ranker --plain`) and your strictly held-out variant table before prioritizing candidates for the next wet-lab round:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Variant-level split hygiene** | Your split script & `assay_pairs_train.jsonl` | Zero sequence or scaffold overlap between `train_variants` and `unseen_variants`, and pairs separated by `>= MIN_GAP` above replicate noise |
| **Unseen pairwise concordance** | `receipt.json` / held-out `assay_pairs_unseen.jsonl` | Trained `kind: reward` head ranks higher-activity variants above lower-activity variants well above the ~50% random-head baseline |
| **Unseen Spearman rank correlation (`ρ`)** | Held-out variant table | Strong positive monotonic correlation between predicted scalar scores and experimental assay readouts across unseen variants |
| **Top-decile enrichment** | Held-out variant table | True top-10% experimental performers are meaningfully enriched inside the model's top-10% ranked picks (`>1.0×` baseline) |

### Reference Backbone Runs (`transform.kind: reward`)

| Variant / Backbone | Hardware | Wall-Clock Time | Unseen Pairwise Concordance | Backbone Compatibility Notes |
| --- | --- | --- | --- | --- |
| **Biological Protein Sequence Model (`facebook/esm2_t6_8M_UR50D`, MIT, 12 steps)** | RTX 3090 24 GB | `17.14 s` (`3.19 s` train) | **`0.000 -> 1.000`** (`8/8` improved, `0` worse) | **CERTIFIED** — standard Hugging Face `AutoModelForSequenceClassification` biological sequence backbones load and train cleanly on `kind: reward`. |
| **Causal LM (`Qwen/Qwen3-0.6B`, 20 steps)** | RTX 3090 24 GB | `99.93 s` (`56.28 s` train) | **`0.125 -> 1.000`** (`7/8` improved, `0` worse) | **CERTIFIED** — causal text backbones train cleanly on paired assay sequences via `kind: reward`. |
| **Custom `trust_remote_code` DNA Backbone (`InstaDeepAI/nucleotide-transformer-v2-50m-multi-species`)** | RTX 3090 24 GB | `426.29 s` (load error) | `—` | Requires `--model-args '{"trust_remote_code": true}'` and currently fails inside upstream `transformers 5.26.0` (`EsmRotaryEmbedding` expects `config.rope_theta`). Prefer `transformers`-native sequence models (such as ESM-2) or causal LMs unless your DNA checkpoint supports `transformers 5.x`. |

---

## Next Steps

- Using `kind: reward` to score natural-language rubrics rather than assay tables? See **[Train Your Own Judge](../general/g7-train-your-own-judge.md)**.
- Exploring chemistry constraints alongside assay ranking? See **[Chemistry & Molecular Design with RDKit Rewards](l4-chemistry-rdkit-rl.md)**.
- Ready for lab gels/blots, detector+VLM reaction-diagram parsing, single-cell perturbation models, or containerized scientific Harbor agents? Continue to **[Lab Imaging, Reaction Schemes, Single-Cell & Scientific Agents](l8-lab-imaging-and-chemistry-parsing.md)**.
