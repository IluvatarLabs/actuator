# Your Documents to a Private Expert

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb)

---

## What You Will Build

Most teams start with folders of PDFs, Word `.docx` handbooks, internal Markdown wikis, spreadsheets, or slide decks — not clean training JSONL. Naively asking an LLM to synthesize Q&A pairs from raw chunks produces hallucinated answers, repetitive duplicate questions, uncovered sections, and accidental PII leaks.

In this guide you will turn a local folder of documents into a private domain model with **real verification before training**:

1. Extract text and tables from PDFs, DOCX, Markdown, HTML, PowerPoint, or Excel (`[documents]` extra).
2. Generate Q&A pairs locally (or via your own CLI subscription / API with PII masking), **verify every answer against its source passage**, drop unsupported pairs, remove near-duplicates, scan for personal data and secrets, and print a **document coverage report**.
3. Fine-tune `Qwen/Qwen3-4B` with 4-bit QLoRA (`sft/qwen3-4b-qlora`).
4. Read the Before/After Verdict on strictly held-out questions, inspect side-by-side replies in Compare Chat, and export a single GGUF for Ollama.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Source Documents** | Your local folder (`my_docs/` containing `.pdf`, `.docx`, `.md`, `.txt`, `.html`, `.pptx`, `.xlsx`) | Yours | Private knowledge base |
| **Base Model** | `Qwen/Qwen3-4B` (8 GB+ GPU or 16 GB Apple Silicon Mac) | Apache-2.0 | Student model (and optional local generator) |
| **Optional Teacher / Verifier** | Local `Qwen/Qwen3-4B`, `vllm://...`, `ollama://...`, `cli:claude` / `cli:codex` / `cli:agy`, or BYO API with `--mask-pii` | Per chosen backend | Synthesizes and grounds Q&A against source passages |
| **Starter Recipe & Notebook** | `sft/qwen3-4b-qlora` · [Notebook 09](../../../notebooks/09-own-documents-to-model.ipynb) | Apache-2.0 | Runnable CLI config and 1-click Colab notebook |

---

## Step 1: Install Document Intake Support and Inspect Your Hardware

```bash
uv pip install "actuator-train[cuda,documents]"   # NVIDIA GPU
# uv pip install "actuator-train[mlx,documents]"  # Apple Silicon Mac

actuator doctor
```

Put your source files inside `my_docs/`.

---

## Step 2: Generate Verified, Deduplicated Q&A with PII Scanning

Write a minimal generation spec (`doc_qa_spec.yaml`) for local-only execution (zero cloud egress):

```yaml
backend: transformers
model: Qwen/Qwen3-4B
max_new_tokens: 4096
```

Generate Q&A pairs from `my_docs/`, then validate structure, PII/secrets, and near-duplicate removal before splitting into train/dev/unseen:

```bash
# 1. Generate grounded Q&A rows from your documents
actuator data generate doc_qa_spec.yaml \
  --documents my_docs \
  --count 40 \
  --out generated_qa

# 2. Validate format, token masking, and inspect quality / PII warnings
actuator data validate generated_qa/generated.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B

# 3. Remove near-duplicates and create a reproducible train/dev/unseen split
actuator data split generated_qa/generated.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --out prepared_qa
```

> **Using a remote API or CLI subscription teacher?** Pass `--mask-pii` to `actuator data generate` so detected emails, phone numbers, SSNs, credit cards, keys, and tokens are redacted one-way to `[REDACTED_*]` placeholders before prompts leave your machine (they are not restored afterward).

Inspect `generated_qa/generation.json` and `prepared_qa/split.json` to verify:
- How many generated pairs passed grounding checks against their source passages (and how many unsupported pairs were dropped).
- How many near-duplicate rows were removed before splitting.
- Document coverage: confirm every file in `my_docs/` contributed verified rows rather than one long document dominating the set.

---

## Step 3: Fine-Tune with QLoRA and Verify on Unseen Questions

```bash
actuator train prepared_qa/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --out runs/private-doc-expert
```

Or fetch and customize the starter catalog recipe:

```bash
actuator recipes fetch sft/qwen3-4b-qlora --out private-expert.yaml
# Point transform.dataset at prepared_qa/train.jsonl, then preview and run:
actuator run private-expert.yaml --dry-run
actuator run private-expert.yaml
```

---

## Step 4: Inspect the Verdict, Compare Side by Side, and Export to Ollama

```bash
# Plain-English Before/After Verdict on held-out questions
actuator explain runs/private-doc-expert --plain

# Compare the untouched base model against your trained adapter live
actuator chat runs/private-doc-expert/export-adapter --compare

# Export a judged q4_k_m GGUF + Ollama Modelfile
actuator export runs/private-doc-expert/export-adapter \
  --gguf --quant q4_k_m \
  --ollama private-expert \
  --out runs/private-doc-expert-gguf
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and turn the documents in ./my_docs into a private Qwen/Qwen3-4B model with Actuator:
1. Run `actuator doctor --json` to confirm GPU memory and installed extras.
2. Generate grounded Q&A rows from ./my_docs with `actuator data generate`, check `generation.json` for grounding drop counts and document coverage, and run `actuator data validate` plus `actuator data split --near-duplicates 0.9`.
3. Preview training with `actuator train --dry-run --json` before starting QLoRA SFT.
4. After training, run `actuator explain --json` and report the held-out Verdict, format-invariants, and whether exporting to GGUF is safe.
```

---

## What to Check in Your Verdict

Inspect `generated_qa/generation.json`, `runs/private-doc-expert/receipt.json`, and `actuator explain runs/private-doc-expert --plain` before shipping your private model:

| Signal | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Grounding keep rate & document coverage** | `generated_qa/generation.json` | Unsupported pairs are dropped and every file in `my_docs/` contributes verified rows rather than one long document dominating the set |
| **Held-out NLL / accuracy delta** | `actuator explain --plain` / `receipt.json` | The trained model beats `Qwen/Qwen3-4B` on unseen held-out questions with a clear paired delta (`p <= 0.05`) |
| **Format & EOS sanity** | `receipt.json` (`format-invariants` & EOS checks) | Zero repetition loops or truncated endings — if a small document set overfits, lower epochs (`--epochs 1`) |
| **GGUF export Verdict** | `runs/private-doc-expert-gguf` export report | Quantized `q4_k_m` matches the 16-bit adapter on held-out checks with no KLD or formatting regression |
| **Compare Chat spot-check** | `actuator chat ... --compare` | Answers accurately on two questions covered in `my_docs/` and avoids wild confabulation on a question outside your documents |

---

## Next Steps

- Need strict JSON output from invoices or structured PDFs? Continue to **[Exact JSON Extraction from PDFs & Tables](g3-exact-json-from-pdfs.md)**.
- Worried your fine-tune might answer confidently when a document does not contain the answer? Continue to **[A Calibrated Decision Model](g2-calibrated-decision-model.md)**.
