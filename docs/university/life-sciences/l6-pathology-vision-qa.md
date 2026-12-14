# Pathology Figure Questions (Vision QLoRA)

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/05-vision-sft-gemma4.ipynb)

---

## What You Will Build

> **Research & educational use only:** Vision-language fine-tuning in this guide is strictly for biomedical research, figure understanding, and model evaluation — never for clinical pathology diagnosis or patient care.

Biological figures, histology tiles, fluorescence micrographs, and gel/blot images require a vision-language model rather than a text-only LLM. In this guide you will fine-tune an open-weight vision-language model (`Qwen/Qwen2.5-VL-7B-Instruct` or `Qwen/Qwen3.5-4B`) with 4-bit vision QLoRA on microscopy/pathology multiple-choice questions and judge it on a strictly held-out unseen figure split.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Pathology Figure QA (Optional Public Dataset)** | `lighteternal/tissuedecision-data` *(note: some labels are model-written — inspect quality before trusting raw counts)* | **CC-BY-SA-4.0 — download it yourself** | Optional public pathology multiple-choice figure set (never bundled or mirrored by Actuator) |
| **Your Own Microscopy / Lab Figures** | Local folder of `.png` / `.jpg` images + JSONL rows referencing image paths | Yours | Private lab figure Q&A training & held-out evaluation |
| **Vision-Language Base Models** | `Qwen/Qwen2.5-VL-7B-Instruct` (16 GB+ GPU, Apache-2.0) · `Qwen/Qwen3.5-4B` (15 GB+ GPU, Apache-2.0) · `google/gemma-4-E2B-it` (15 GB+ GPU) | Apache-2.0 / Gemma License | Multimodal QLoRA backbones |
| **Starter Recipes** | `vision/qwen2.5-vl-7b-qlora` · `vision/qwen3.5-4b-vision-qlora` · `vision/gemma4-e2b-vision-qlora` | Apache-2.0 | Ready-to-run vision QLoRA baselines |

> **Download-it-yourself & data provenance notice (`lighteternal/tissuedecision-data`):** This dataset is published under **CC-BY-SA-4.0**, and its dataset card notes that portions of its labels were written by a model. Actuator never bundles or mirrors share-alike datasets. Download it yourself from Hugging Face if its license fits your research, inspect a sample of rows before training, and keep a clean, slide-disjoint held-out test split so images from the same specimen never appear in both training and evaluation.

---

## Step 1: Structure Multimodal Image + Question Rows

Format your downloaded pathology dataset (or your own microscopy figures) as multimodal JSONL (`images` + `messages`) with slide-disjoint train and unseen splits:

```json
{"images": ["figures/slide_042_tile_3.png"], "messages": [{"role": "user", "content": "Examine this H&E stained tissue tile. Which histological feature is most prominent?\nA) Normal glandular epithelium\nB) Dense lymphocytic infiltrate\nC) Adipose tissue\nD) Necrotic debris\nAnswer with the option letter and a concise observation."}, {"role": "assistant", "content": "B — Dense clusters of small dark round nuclei indicate prominent lymphocytic infiltration."}]}
```

Validate row structure and ensure no image paths or near-duplicate prompts cross between train and unseen splits:

```bash
actuator data validate pathology_qa.jsonl --method sft
actuator data split pathology_qa.jsonl --method sft --near-duplicates 0.9 --unseen 0.15 --out prepared_pathology
```

> **Important for pathology tiles:** Always split **by whole slide / specimen ID** rather than random tile crops; random tile splitting leaks nearly identical patches from the same slide into your unseen test set and inflates apparent accuracy.

---

## Step 2: Train Vision QLoRA on a Single 15–24 GB GPU

Fetch the vision starter recipe that matches your GPU memory:

```bash
# 16-24 GB GPU (RTX 4080 / RTX 3090 / RTX 4090 / 24 GB L4):
actuator recipes fetch vision/qwen2.5-vl-7b-qlora --out pathology-vision.yaml

# Or 15 GB free Colab GPU:
# actuator recipes fetch vision/qwen3.5-4b-vision-qlora --out pathology-vision.yaml
```

Point `transform.dataset` inside `pathology-vision.yaml` at `prepared_pathology/train.jsonl`, preview, and train:

```bash
actuator run pathology-vision.yaml --dry-run
actuator run pathology-vision.yaml
```

---

## Step 3: Read the Held-Out Vision Verdict and Inspect Side-by-Side Predictions

```bash
# Inspect held-out multiple-choice Verdict, EOS sanity, and paired examples
actuator explain runs/pathology-vision --plain

# Spot-check an unseen figure side by side against the base vision model
actuator chat runs/pathology-vision/export-adapter \
  --compare \
  --image figures/unseen_slide_tile.png
```

Check three things before keeping the checkpoint:
1. **Specimen-disjoint held-out accuracy:** Confirm gains hold on slides the model never saw during training.
2. **Label-noise audit:** Review 20 held-out disagreements between the model and labels (especially when using partially model-written public labels) to distinguish genuine visual errors from noisy ground truth.
3. **Formatting & EOS sanity:** Confirm concise, well-terminated answers with no infinite repetition loops.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and run a vision-language QLoRA experiment on my locally downloaded pathology dataset at ./pathology_qa.jsonl:
1. Run `actuator doctor --json` and choose `vision/qwen2.5-vl-7b-qlora` (16 GB+ GPU) or `vision/qwen3.5-4b-vision-qlora` (15 GB GPU).
2. Verify that train and unseen splits are grouped by slide/specimen ID so no specimen leaks across splits, then validate with `actuator data validate`.
3. Preview with `actuator run --dry-run`, train vision QLoRA, and inspect `actuator explain --json` to report held-out accuracy and format sanity.
```

---

## What to Check in Your Verdict

Run `actuator explain runs/pathology-vision --plain` (or inspect `receipt.json`) and spot-check unseen figures in Compare Chat before keeping the checkpoint:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Specimen-disjoint held-out accuracy** | `runs/pathology-vision/receipt.json` | Trained vision adapter outperforms the untouched base vision model on slides never seen during training |
| **Held-out NLL delta** | `receipt.json` / `actuator explain --plain` | Lower held-out loss relative to base, confirming visual conditioning improved rather than memorizing prompt wording |
| **Label-noise spot-check** | 20 held-out disagreements / Compare Chat (`--image`) | Distinguishes real visual errors from noisy labels (especially on partially model-written public datasets) |
| **Format & EOS sanity** | `receipt.json` (`format-invariants` & EOS checks) | Concise option letters and explanations with clean termination and zero repetition loops |

---

## Next Steps

- Ready to connect experimental lab assay measurements directly into a ranking model for the next experimental round? Continue to **[Rank Your Assay's Variants (Design–Build–Test–Learn)](l7-assay-variant-ranking.md)**.
- Need to export a vision model or customize your recipe YAML? See the **[Recipes & YAML Catalog](../../recipes.md)**.
