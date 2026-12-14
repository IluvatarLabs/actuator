# Exact JSON Extraction from PDFs & Tables

*Actuator University — General Post-Training & Data Curation Track · [Back to General Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/01-qwen3-4b-sft-qlora.ipynb)

---

## What You Will Build

Extracting structured fields from invoices, payroll stubs, shipping manifests, or clinical intake forms is one of the highest-ROI fine-tuning jobs in production. Frontier APIs are expensive per document and often drift on edge-case formatting, while an un-tuned small model frequently wraps JSON in prose, drops required keys, or hallucinates totals.

With roughly **300 clean examples**, a 4B local model can outperform a general-purpose model on exact schema adherence and field fidelity at a fraction of the cost. In this guide you will:

1. Parse PDFs and tables into consistent text/Markdown representations (`[documents]` extra, with table-aware extraction).
2. Validate ~300 `(document_text → exact JSON)` training rows and hold back an unseen test split.
3. Fine-tune `Qwen/Qwen3-4B` with QLoRA SFT (and optionally sharpen schema strictness with `env:json-schema` GRPO).
4. Verify strict JSON parse rate and `format-invariants` before exporting to GGUF or vLLM.

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Extraction Examples (~300 rows)** | Your own PDFs/tables paired with verified target JSON objects (invoices, receipts, forms, payroll tables) | Yours | SFT training + held-out extraction benchmark |
| **Base Model** | `Qwen/Qwen3-4B` (8 GB+ GPU or 16 GB Apple Silicon Mac) | Apache-2.0 | Fast, private structured extractor |
| **Schema Checker** | Built-in `format-invariants` + `env:json-schema` | Apache-2.0 | Deterministic JSON & schema validation |
| **Starter Recipe** | `sft/qwen3-4b-qlora` | Apache-2.0 | Low-memory 4-bit QLoRA baseline |

---

## Step 1: Structure ~300 Verified Document-to-JSON Rows

Keep your target schema compact, explicit, and consistent across all rows (use `null` for missing fields — never invent values):

```json
{"messages": [{"role": "system", "content": "Extract invoice fields as strict JSON matching {\"vendor\": str, \"invoice_number\": str, \"date\": str, \"subtotal\": float, \"tax\": float|null, \"total\": float, \"line_items\": [{\"description\": str, \"qty\": float, \"amount\": float}]}. Return JSON only with no markdown fences."}, {"role": "user", "content": "INVOICE #INV-4092\nNorthwind Logistics LLC\nDate: March 12, 2026\n2x Pallet Freight  $420.00\nFuel Surcharge      $35.50\nSubtotal: $455.50\nTotal Due: $455.50"}, {"role": "assistant", "content": "{\"vendor\": \"Northwind Logistics LLC\", \"invoice_number\": \"INV-4092\", \"date\": \"03/12/2026\", \"subtotal\": 455.5, \"tax\": null, \"total\": 455.5, \"line_items\": [{\"description\": \"Pallet Freight\", \"qty\": 2, \"amount\": 420.0}, {\"description\": \"Fuel Surcharge\", \"qty\": 1, \"amount\": 35.5}]}"}]}
```

Validate every row's formatting, token masking (making sure only the assistant JSON completion is trained), PII/secrets, and duplicate documents:

```bash
actuator data validate invoices_300.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B

actuator data split invoices_300.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --unseen 0.15 \
  --out prepared_invoices
```

> **Tip on ~300 examples:** Holding out 15% (`~45` invoices) gives enough unseen documents to catch schema regressions cleanly while leaving ~255 diverse training examples.

---

## Step 2: Train QLoRA SFT (and Optional Schema-Strict GRPO)

Start with QLoRA SFT — for 300 rows, 2–3 epochs with `learning_rate: 2e-4` and `padding_free: true` usually converges quickly without memorizing individual invoice numbers:

```bash
actuator train prepared_invoices/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --epochs 3 \
  --strict-gate \
  --out runs/invoice-json-sft
```

If held-out JSON still occasionally drifts on nested array types or required keys, chain a short reinforcement-learning polish stage against Actuator's deterministic `env:json-schema` verifier:

```bash
actuator train prepared_invoices/schema_tasks.jsonl \
  --model runs/invoice-json-sft/export-adapter \
  --reward env:json-schema \
  --low-memory \
  --steps 100 \
  --out runs/invoice-json-grpo
```

---

## Step 3: Verify `format-invariants` and Export

```bash
# Inspect held-out Verdict, JSON parse checks, and EOS sanity
actuator explain runs/invoice-json-sft --plain

# Export to GGUF for high-throughput local batch extraction
actuator export runs/invoice-json-sft/export-adapter \
  --gguf --quant q4_k_m \
  --out runs/invoice-json-gguf
```

Check `receipt.json` and the `format-invariants` summary:
- **Zero prose wrapper drift:** Verify the model emits raw JSON (no stray markdown fences or conversational preamble).
- **Null honesty:** Spot-check held-out documents with missing optional fields (`tax: null`) to confirm the extractor does not fabricate numbers.
- **Quantized Verdict:** Because `--gguf` judges the quantized file against the 16-bit adapter on your held-out set, you immediately see if 4-bit quantization hurt strict JSON formatting.

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and train a Qwen/Qwen3-4B JSON extractor from ./invoices_300.jsonl:
1. Run `actuator data validate ./invoices_300.jsonl --method sft --model Qwen/Qwen3-4B` and verify every assistant completion is valid JSON with zero schema violations.
2. Run `actuator data split ./invoices_300.jsonl --method sft --near-duplicates 0.9 --unseen 0.15 --out prepared_invoices`.
3. Preview with `actuator train --dry-run --json`, then train QLoRA SFT with `--strict-gate`.
4. Run `actuator explain --json`, inspect held-out metrics and `format-invariants`, and only export to GGUF if `--strict-gate` passed with zero format regressions.
```

---

## What to Check in Your Verdict

Run `actuator explain runs/invoice-json-sft --plain` (and inspect `receipt.json` plus the GGUF export report) before putting your extractor into production:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **Held-out extraction Verdict** | `actuator explain --plain` / `receipt.json` | Clear paired improvement over the base model on unseen invoices/forms with zero `--strict-gate` regressions |
| **Valid JSON & schema adherence** | `receipt.json` (`format-invariants`, or `env:json-schema` reward) | Raw, schema-valid JSON on held-out documents with no stray markdown fences, missing keys, or type drift |
| **Null & field fidelity** | Held-out predictions / Compare Chat spot-check | Missing optional fields (such as `tax: null`) stay `null` rather than invented values, and line-item totals match the document |
| **EOS & loop sanity** | `receipt.json` (sanity checks) | Clean stop right after the closing `}` with zero trailing commentary or repetition |
| **GGUF export Verdict** | `runs/invoice-json-gguf` export report | Quantized `q4_k_m` preserves strict JSON parsing and held-out fidelity relative to the 16-bit adapter |

---

## Next Steps

- Extracting from multi-step tool-calling workflows instead of static PDFs? Continue to **[Shrink Your Agent: Train on Passing Runs](g4-shrink-your-agent-traces.md)**.
- Need to compress your extractor for fast CPU/edge deployment? See the **[Modular Compression Guide](../../compress.md)**.
