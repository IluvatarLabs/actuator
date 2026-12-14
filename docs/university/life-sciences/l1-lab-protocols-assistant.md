# Lab Protocols & SOPs to a Private Assistant

*Actuator University — Scientific AI & Life Sciences Track · [Back to Life Sciences Track](index.md) · [University Hub](../index.md)*

[![Open In Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main/notebooks/09-own-documents-to-model.ipynb)

---

## What You Will Build

Wet-lab SOPs, biosafety manuals, instrument calibration checklists, and reagent preparation tables contain exact concentrations, incubation times, centrifuge speeds, and safety warnings that general LLMs routinely hallucinate. Because internal lab SOPs are proprietary (and often contain staff names, grant IDs, or equipment serials), you also want the entire pipeline to stay private on local hardware.

In this guide you will build a private lab protocol assistant using Actuator's verified document-to-model workflow:

1. Ingest your lab SOP PDFs, Word `.docx` protocols, and Markdown bench notes (`[documents]` extra).
2. Generate Q&A pairs locally with **source-passage grounding verification**, near-duplicate removal, PII/secret scanning, and a **document coverage report** so every SOP section is represented accurately.
3. Fine-tune `Qwen/Qwen3-4B` with QLoRA SFT and `--canary science` + `--eval epistemic` so the assistant reports exact numbers when present and abstains when a protocol step is missing.
4. Optionally evaluate general protocol troubleshooting on an **unseen external benchmark** (`futurehouse/lab-bench` ProtocolQA — download it yourself).

---

## Datasets, Models & License Notes

| Component | Source | License | Role |
| --- | --- | --- | --- |
| **Lab SOPs & Bench Protocols** | Your local folder (`lab_sops/` containing `.pdf`, `.docx`, `.md`, `.txt`) | Yours | Primary training & held-out verification knowledge base |
| **Optional External Protocol Eval** | `futurehouse/lab-bench` (`ProtocolQA` split) | **CC-BY-SA-4.0 — download it yourself** | Optional unseen external troubleshooting check (never trained on, never bundled by Actuator) |
| **Base Model** | `Qwen/Qwen3-4B` (8 GB+ GPU or 16 GB Apple Silicon Mac) | Apache-2.0 | Private local protocol assistant |
| **Starter Recipe** | `science/lit-qa-grounded-sft` · `sft/qwen3-4b-qlora` | Apache-2.0 | Grounded scientific QLoRA SFT with `--canary science` |

> **Download-it-yourself notice (`futurehouse/lab-bench`):** `ProtocolQA` is licensed under **CC-BY-SA-4.0**. Actuator never bundles or mirrors share-alike datasets. If you want to run an external protocol troubleshooting check after training on your own SOPs, download `ProtocolQA` yourself directly from Hugging Face and pass the local evaluation file to `actuator eval`. Never mix external evaluation rows into your training set.

---

## Step 1: Generate Grounded, Deduplicated Q&A From Your Lab SOPs

Create a local-only generation spec (`sop_qa_spec.yaml`) so proprietary protocols never leave your machine:

```yaml
backend: transformers
model: Qwen/Qwen3-4B
max_new_tokens: 4096
```

Run verified Q&A generation, inspect PII/quality validation, and create a deduplicated train/dev/unseen split:

```bash
# 1. Extract SOPs and generate grounded Q&A rows locally
actuator data generate sop_qa_spec.yaml \
  --documents lab_sops \
  --count 40 \
  --out generated_sop_qa

# 2. Validate schema, token masking, and check for PII / staff identifiers
actuator data validate generated_sop_qa/generated.jsonl \
  --method sft \
  --model Qwen/Qwen3-4B

# 3. Remove near-duplicates and hold back unseen SOP questions
actuator data split generated_sop_qa/generated.jsonl \
  --method sft \
  --near-duplicates 0.9 \
  --unseen 0.15 \
  --out prepared_sop_qa
```

Check `generated_sop_qa/generation.json` before training to confirm:
- Unsupported pairs (answers whose buffer volumes, temperatures, or times do not match the source SOP passage) were dropped and counted.
- Every SOP file in `lab_sops/` has verified question coverage.

---

## Step 2: Fine-Tune With `--canary science` and `--eval epistemic`

```bash
actuator train prepared_sop_qa/train.jsonl \
  --model Qwen/Qwen3-4B \
  --low-memory \
  --canary science \
  --eval epistemic \
  --out runs/lab-sop-assistant
```

Or fetch the scientific starter recipe and point `transform.dataset` at `prepared_sop_qa/train.jsonl`:

```bash
actuator recipes fetch science/lit-qa-grounded-sft --out lab-sop-assistant.yaml
actuator run lab-sop-assistant.yaml --dry-run
actuator run lab-sop-assistant.yaml
```

---

## Step 3: Verify on Unseen Questions (and Optional External ProtocolQA)

```bash
# 1. Inspect the paired Verdict, scientific canary, and epistemic calibration
actuator explain runs/lab-sop-assistant --plain

# 2. Spot-check protocol questions side by side against the base model
actuator chat runs/lab-sop-assistant/export-adapter --compare

# 3. Optional: evaluate against a locally downloaded ProtocolQA JSONL (never trained on)
actuator eval runs/lab-sop-assistant/export-adapter \
  --against Qwen/Qwen3-4B \
  --data path/to/protocolqa_eval.jsonl \
  --eval heldout,epistemic \
  --out runs/lab-sop-protocolqa-eval

# 4. Export a single offline GGUF for lab workstation Ollama serving
actuator export runs/lab-sop-assistant/export-adapter \
  --gguf --quant q4_k_m \
  --ollama lab-sop-assistant \
  --out runs/lab-sop-gguf
```

---

## Paste Into Your Coding Agent

```text
Load SKILL.md and turn the lab protocols in ./lab_sops into a private Qwen/Qwen3-4B assistant:
1. Run `actuator doctor --json`.
2. Generate grounded Q&A rows locally from ./lab_sops with `actuator data generate`, check `generation.json` for grounding drop counts and per-protocol coverage, and run `actuator data validate` plus `actuator data split --near-duplicates 0.9 --unseen 0.15`.
3. Preview training with `actuator train --dry-run --json`, then run QLoRA SFT with `--canary science --eval epistemic`.
4. Run `actuator explain --json` and summarize held-out accuracy, abstention accuracy, Brier score, and scientific canary retention before exporting to GGUF.
```

---

## What to Check in Your Verdict

Inspect `generated_sop_qa/generation.json`, `runs/lab-sop-assistant/receipt.json`, and `actuator explain runs/lab-sop-assistant --plain` before deploying your lab assistant:

| Metric | Where to Look | What a Healthy Run Looks Like |
| --- | --- | --- |
| **SOP grounding keep rate & coverage** | `generated_sop_qa/generation.json` | Pairs with mismatched volumes, concentrations, or times are dropped, and every SOP file in `lab_sops/` has verified coverage |
| **Unseen SOP Verdict** | `runs/lab-sop-assistant/receipt.json` | Trained model improves cleanly over untouched `Qwen/Qwen3-4B` on held-out protocol questions |
| **Epistemic calibration & abstention** | `receipt.json` (`--eval epistemic`) | Brier score and 10-bin ECE stay low or improve, and the model abstains when a protocol step is missing rather than inventing parameters |
| **Scientific canary retention** | `receipt.json` (`--canary science`) | Broader scientific reasoning and units stay intact alongside SOP recall |
| **Optional external `ProtocolQA` & GGUF check** | `runs/lab-sop-protocolqa-eval` & `runs/lab-sop-gguf` | External troubleshooting check shows no regression, and quantized GGUF matches the 16-bit adapter |

---

## Next Steps

- Need strict inline citation checking and hard-zero penalties for fabricated PubMed IDs? Continue to **[Literature Q&A That Cites and Abstains](l2-literature-qa-citations.md)**.
- Need to verify statistical analysis code generated for wet-lab experiments? Jump to **[Valid Hypothesis Tests by Reinforcement Learning](l3-hypothesis-tests-rl.md)**.
