#!/usr/bin/env python3
"""Stamp Actuator University Colab/local notebooks from one shared nbformat-4.5 template.

Pure Python standard library (zero third-party dependencies). Every generated notebook uses
standard Python cells (no Colab-only shell magics), so the same ``.ipynb`` file runs unmodified
on Google Colab, Kaggle, JupyterLab, VS Code, or local NVIDIA GPUs.

Examples:
    # Verify all notebook definitions render cleanly, AST-parse, and match tracked repo notebooks
    python3 scripts/stamp-university-notebooks.py --check

    # Stamp every University notebook into an output directory
    python3 scripts/stamp-university-notebooks.py --out /tmp/university-notebooks

    # Refresh the tracked Document Q&A notebook in-place
    python3 scripts/stamp-university-notebooks.py --only own-documents-to-model --out notebooks
"""

from __future__ import annotations

import argparse
import ast
import json
import pathlib
import sys
from dataclasses import dataclass
from typing import Any

REPO_ROOT = pathlib.Path(__file__).resolve().parent.parent
COLAB_BADGE = "https://colab.research.google.com/assets/colab-badge.svg"
COLAB_BASE = "https://colab.research.google.com/github/IluvatarLabs/actuator/blob/main"


@dataclass(frozen=True)
class StepCell:
    """One markdown heading + Python code cell pair inside a stamped notebook."""

    cell_id: str
    heading: str
    description: str
    code: str


@dataclass(frozen=True)
class NotebookSpec:
    """Declarative definition for one stamped Actuator University notebook."""

    slug: str
    filename: str
    title: str
    summary: str
    extras: tuple[str, ...]
    gpu_note: str
    doc_path: str
    steps: tuple[StepCell, ...]
    tracked_repo_path: str | None = None
    blob_subpath: str = "notebooks"
    extra_footer_note: str = ""


def _lines(text: str) -> list[str]:
    """Split text into nbformat source lines preserving trailing newlines cleanly."""
    stripped = text.strip("\n")
    if not stripped:
        return []
    parts = stripped.split("\n")
    return [line + "\n" for line in parts[:-1]] + [parts[-1]]


def _markdown_cell(cell_id: str, text: str) -> dict[str, Any]:
    return {
        "cell_type": "markdown",
        "id": cell_id,
        "metadata": {},
        "source": _lines(text),
    }


def _code_cell(cell_id: str, code: str) -> dict[str, Any]:
    return {
        "cell_type": "code",
        "execution_count": None,
        "id": cell_id,
        "metadata": {},
        "outputs": [],
        "source": _lines(code),
    }


def build_notebook(spec: NotebookSpec) -> dict[str, Any]:
    """Render one ``NotebookSpec`` into a valid nbformat 4.5 notebook dictionary."""
    extras_str = ",".join(spec.extras)
    install_target = f"actuator-train[{extras_str}]" if extras_str else "actuator-train"
    colab_url = f"{COLAB_BASE}/{spec.blob_subpath}/{spec.filename}"

    intro_lines = [
        f"# {spec.title}",
        "",
        f"[![Open In Colab]({COLAB_BADGE})]({colab_url})",
        "",
        spec.gpu_note,
        "",
        spec.summary,
        "",
        f"Companion guide: `{spec.doc_path}`",
    ]
    if spec.extra_footer_note:
        intro_lines.extend(["", spec.extra_footer_note])

    cells: list[dict[str, Any]] = [
        _markdown_cell("intro", "\n".join(intro_lines)),
        _code_cell(
            "install-actuator",
            f"""
# Install Actuator ({install_target})
import subprocess
import sys


def run_cmd(cmd: list[str]) -> None:
    print("$", " ".join(cmd))
    subprocess.run(cmd, check=True)


run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "{install_target}"])
""",
        ),
        _code_cell(
            "check-gpu",
            """
import torch

if not torch.cuda.is_available():
    raise RuntimeError(
        "No GPU detected. In Colab, open Runtime -> Change runtime type -> GPU and run again."
    )

gpu_name = torch.cuda.get_device_name(0)
vram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)
print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")
run_cmd(["actuator", "doctor"])
""",
        ),
    ]

    for step in spec.steps:
        md_body = f"## {step.heading}\n\n{step.description}" if step.description else f"## {step.heading}"
        cells.append(_markdown_cell(f"{step.cell_id}-md", md_body))
        cells.append(_code_cell(step.cell_id, step.code))

    return {
        "cells": cells,
        "metadata": {
            "accelerator": "GPU",
            "kernelspec": {
                "display_name": "Python 3",
                "language": "python",
                "name": "python3",
            },
            "language_info": {
                "name": "python",
                "version": "3.12",
            },
        },
        "nbformat": 4,
        "nbformat_minor": 5,
    }


def serialize_notebook(nb: dict[str, Any]) -> str:
    """Serialize a notebook deterministically with trailing newline."""
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def validate_notebook_dict(nb: dict[str, Any], label: str) -> list[str]:
    """Validate nbformat 4 structure and AST-parse every Python code cell."""
    errors: list[str] = []
    if nb.get("nbformat") != 4:
        errors.append(f"{label}: expected nbformat == 4, got {nb.get('nbformat')!r}")
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        errors.append(f"{label}: notebook has no cells")
        return errors
    seen_ids: set[str] = set()
    for idx, cell in enumerate(cells):
        cid = cell.get("id")
        if not isinstance(cid, str) or not cid:
            errors.append(f"{label}: cell {idx} missing non-empty id")
        elif cid in seen_ids:
            errors.append(f"{label}: duplicate cell id {cid!r}")
        else:
            seen_ids.add(cid)
        ctype = cell.get("cell_type")
        source = cell.get("source")
        if not isinstance(source, list) or not all(isinstance(s, str) for s in source):
            errors.append(f"{label}: cell {cid or idx} source must be list[str]")
            continue
        if ctype == "code":
            code = "".join(source)
            try:
                ast.parse(code, filename=f"{label}#{cid or idx}")
            except SyntaxError as exc:
                errors.append(
                    f"{label}: cell {cid or idx} syntax error at line {exc.lineno}: {exc.msg}"
                )
    return errors


# ---------------------------------------------------------------------------
# University Notebook Catalog
# ---------------------------------------------------------------------------

NOTEBOOK_SPECS: tuple[NotebookSpec, ...] = (
    NotebookSpec(
        slug="own-documents-to-model",
        filename="09-own-documents-to-model.ipynb",
        title="Turn Your Own PDFs, Markdown & Company Docs into a Private Model",
        summary=(
            "No training JSONL required! Drop PDFs, Word `.docx` files, or Markdown handbooks into "
            "a folder — Actuator extracts the text (`[documents]`), synthesizes Q&A rows locally "
            "with source-passage grounding verification, scans for personal data and secrets, "
            "removes near-duplicates, reports per-document coverage, fine-tunes a model on them, "
            "gives you a plain-English Before/After Verdict, and exports a single GGUF file for Ollama."
        ),
        extras=("cuda", "documents"),
        gpu_note="Click **Runtime → Run all** on a free 15 GB Colab GPU (or any 8 GB+ GPU).",
        doc_path="docs/university/general/g1-documents-to-private-expert.md",
        tracked_repo_path="notebooks/09-own-documents-to-model.ipynb",
        steps=(
            StepCell(
                cell_id="create-sample-docs",
                heading="Step 1: Drop Your Documents into `my_docs/`",
                description=(
                    "This cell creates two sample company documents in `my_docs/`. To use your own "
                    "files in Google Colab, upload any `.pdf`, `.docx`, `.md`, or `.txt` files into "
                    "`my_docs/` using the left folder panel."
                ),
                code="""
from pathlib import Path

docs_dir = Path("my_docs")
docs_dir.mkdir(exist_ok=True)

(docs_dir / "handbook.md").write_text(
    \"\"\"# Acme Robotics Support Handbook

## Warranty & Returns
All Acme Rover units include a 24-month hardware warranty covering motors, sensors, and battery cells.
Customers may return unopened units within 45 days for a full refund with zero restocking fee.

## Calibration Procedure
If the LiDAR ring reports error code 402, power-cycle the Rover on a flat matte surface and hold the
Calibration button for 5 seconds until the status LED turns solid green.

## Firmware Updates
Firmware updates are delivered offline as signed `.bin` packages. Copy the package to a standard USB flash drive,
insert it into the rear service port, and reboot while holding the Home button.
\"\"\",
    encoding="utf-8",
)

(docs_dir / "maintenance_checklist.md").write_text(
    \"\"\"# Acme Rover Preventive Maintenance Checklist

## Monthly Inspection
Clean the optical LiDAR lens with a dry microfiber cloth and verify wheel hub bolts are torqued to 6.5 Nm.
Replace the intake dust filter every 500 operating hours or every 6 months, whichever comes first.

## Battery Storage
Store spare battery packs at 40% to 60% state of charge in a dry room between 10 C and 25 C.
Never leave a depleted pack below 15% charge for more than 14 days.
\"\"\",
    encoding="utf-8",
)

print("Documents ready:", [p.name for p in sorted(docs_dir.iterdir())])
""",
            ),
            StepCell(
                cell_id="generate-verified-qa",
                heading="Step 2: Generate Verified Q&A, Check Grounding, PII & Document Coverage",
                description=(
                    "Generate Q&A pairs locally from `my_docs/`, inspect grounding verification and "
                    "document coverage in `generation.json`, run `actuator data validate` (schema, "
                    "token masking, and PII/secret scan), and deduplicate near-copies before splitting."
                ),
                code="""
import json
from pathlib import Path

# Leave `prompts:` out when passing --documents (Actuator builds grounded Q&A prompts from your docs).
spec_path = Path("doc_qa_spec.yaml")
spec_path.write_text(
    \"\"\"backend: transformers
model: Qwen/Qwen3-4B
max_new_tokens: 4096
\"\"\",
    encoding="utf-8",
)

run_cmd([
    "actuator", "data", "generate", str(spec_path),
    "--documents", "my_docs",
    "--count", "35",
    "--out", "generated_qa",
])

gen_report_path = Path("generated_qa") / "generation.json"
if gen_report_path.exists():
    gen_report = json.loads(gen_report_path.read_text(encoding="utf-8"))
    print("Generation summary:")
    for key in (
        "rows",
        "grounded_kept",
        "ungrounded_dropped",
        "near_duplicates_dropped",
        "coverage",
    ):
        if key in gen_report:
            print(f"  {key}: {gen_report[key]}")

# Validate structure, PII/secret checks, and exact assistant token masking
run_cmd([
    "actuator", "data", "validate", "generated_qa/generated.jsonl",
    "--method", "sft",
    "--model", "Qwen/Qwen3-4B",
])

# Remove near-duplicate rows and build a reproducible train/dev/unseen split
run_cmd([
    "actuator", "data", "split", "generated_qa/generated.jsonl",
    "--method", "sft",
    "--near-duplicates", "0.9",
    "--out", "prepared_qa",
])

split_path = Path("prepared_qa") / "split.json"
if split_path.exists():
    split_report = json.loads(split_path.read_text(encoding="utf-8"))
    near = split_report.get("near_duplicates") or {}
    left_out = near.get("left_out") or []
    print(f"Near-duplicates removed before split: {len(left_out)}")
    counts = split_report.get("counts") or {}
    if counts:
        print("Split row counts:", counts)
""",
            ),
            StepCell(
                cell_id="train-run",
                heading="Step 3: Fine-Tune Qwen3-4B on Your Verified Dataset",
                description="",
                code="""
RUN_DIR = "runs/company-docs-model"

run_cmd([
    "actuator", "train", "prepared_qa/train.jsonl",
    "--model", "Qwen/Qwen3-4B",
    "--low-memory",
    "--fast",
    "--out", RUN_DIR,
    "--overwrite",
])
""",
            ),
            StepCell(
                cell_id="inspect-verdict",
                heading="Step 4: Inspect Before/After Verdict",
                description="",
                code="""
import json
from pathlib import Path

# Print Actuator's plain-English Before/After Verdict
run_cmd(["actuator", "explain", "runs/company-docs-model", "--plain"])

# Display side-by-side held-out examples recorded in receipt.json
receipt_path = Path("runs/company-docs-model") / "receipt.json"
if receipt_path.exists():
    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
    examples = (receipt.get("heldout") or {}).get("examples") or []
    for idx, item in enumerate(examples[:5], 1):
        print(f"\\n--- Held-out example {idx} ---")
        print("Prompt:  ", item.get("prompt", ""))
        print("Before:  ", item.get("original", ""))
        print("After:   ", item.get("trained", ""))
""",
            ),
            StepCell(
                cell_id="chat-compare",
                heading="Step 5: Ask Your Document-Trained Model a Question",
                description="",
                code="""
import subprocess

PROMPT = "My Acme Rover LiDAR ring is showing error code 402. How do I recalibrate it?"

# Side-by-side Compare Chat: asks both the original base model and your trained model
# using one warm base model + instant adapter toggling.
result = subprocess.run(
    ["actuator", "chat", "runs/company-docs-model/export-adapter", "--compare"],
    input=PROMPT + "\\n",
    text=True,
    capture_output=True,
    check=True,
)
print(result.stdout)
""",
            ),
            StepCell(
                cell_id="export-and-share",
                heading="Step 6: Export to GGUF & Ollama",
                description="",
                code="""
from pathlib import Path

# 1. Export directly from export-adapter to auto-judged GGUF (q4_k_m) + Ollama Modelfile
run_cmd([
    "actuator", "export", "runs/company-docs-model/export-adapter",
    "--gguf", "--quant", "q4_k_m",
    "--out", "runs/company-docs-gguf",
])

gguf_files = sorted(Path("runs/company-docs-gguf").glob("*.gguf"))
print("Exported GGUF files:", [str(p) for p in gguf_files])
print(
    "To run locally in Ollama: "
    "ollama create acme-support -f runs/company-docs-gguf/Modelfile && ollama run acme-support"
)

# 2. Optional: download the GGUF file directly in Google Colab
DOWNLOAD_IN_COLAB = False
if DOWNLOAD_IN_COLAB and gguf_files:
    try:
        from google.colab import files
        files.download(str(gguf_files[0]))
    except ImportError:
        print("Not running in Google Colab; files remain in runs/company-docs-gguf/")

# 3. Optional: push your trained model (and auto-generated model card) to Hugging Face Hub
PUSH_TO_HUB = False
HF_REPO = "your-username/acme-support-qwen3-4b"
if PUSH_TO_HUB:
    run_cmd(["actuator", "push", "runs/company-docs-model/export-adapter", "--repo", HF_REPO])
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="calibrated-decision-model",
        filename="u-calibrated-decision-model.ipynb",
        title="Actuator University: A Calibrated Decision Model",
        summary=(
            "Fine-tune `Qwen/Qwen3.5-4B` on decision prompts and verify both accuracy and "
            "confidence calibration (`--eval epistemic`: 10-bin ECE, Brier score, and abstention matrix)."
        ),
        extras=("cuda",),
        gpu_note="Runs on a 12–15 GB GPU (free Google Colab GPU or local RTX GPU).",
        doc_path="docs/university/general/g2-calibrated-decision-model.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="prepare-decisions",
                heading="Step 1: Prepare & Validate Decision Examples",
                description="Write a starter decision JSONL with explicit abstention rows and validate it.",
                code="""
import json
from pathlib import Path

rows = [
    {
        "prompt": (
            "Classify support ticket urgency (A: Critical, B: High, C: Normal, D: Insufficient info).\\n"
            "Ticket: Production checkout API returning HTTP 500 for 40% of regional users.\\n"
            "Answer with the option letter and a one-sentence justification."
        ),
        "completion": "A — Production checkout outage affecting 40% of users meets Critical incident criteria.",
    },
    {
        "prompt": (
            "Classify support ticket urgency (A: Critical, B: High, C: Normal, D: Insufficient info).\\n"
            "Ticket: Can you check the thing from yesterday?\\n"
            "Answer with the option letter and a one-sentence justification."
        ),
        "completion": "D — Insufficient information: affected service, severity, and user impact are unspecified.",
    },
]
Path("decisions_sample.jsonl").write_text(
    "\\n".join(json.dumps(r) for r in rows) + "\\n", encoding="utf-8"
)
run_cmd(["actuator", "data", "validate", "decisions_sample.jsonl", "--method", "sft"])
""",
            ),
            StepCell(
                cell_id="train-calibrated",
                heading="Step 2: Train With `--eval epistemic` and Inspect the Verdict",
                description="Swap `decisions_sample.jsonl` for your full decision dataset before production runs.",
                code="""
DATASET = "example:tiny-sft"  # Replace with your validated decision JSONL
RUN_DIR = "runs/calibrated-decision"

run_cmd([
    "actuator", "train", DATASET,
    "--model", "Qwen/Qwen3-4B",
    "--low-memory",
    "--fast",
    "--eval", "epistemic",
    "--out", RUN_DIR,
    "--overwrite",
])
run_cmd(["actuator", "explain", RUN_DIR, "--plain"])
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="exact-json-from-pdfs",
        filename="u-exact-json-from-pdfs.ipynb",
        title="Actuator University: Exact JSON Extraction from PDFs & Tables",
        summary=(
            "Train a compact 4B JSON extractor from structured document examples and verify "
            "strict formatting via `format-invariants` and `--strict-gate`."
        ),
        extras=("cuda", "documents"),
        gpu_note="Runs on an 8–15 GB GPU.",
        doc_path="docs/university/general/g3-exact-json-from-pdfs.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="validate-json-rows",
                heading="Step 1: Validate Document-to-JSON Training Rows",
                description="Replace `invoices_sample.jsonl` with your ~300 labeled invoice/form extractions.",
                code="""
import json
from pathlib import Path

sample = {
    "messages": [
        {
            "role": "system",
            "content": "Extract invoice fields as strict JSON with keys vendor, invoice_number, total. JSON only.",
        },
        {
            "role": "user",
            "content": "INVOICE #INV-4092\\nNorthwind Logistics LLC\\nTotal Due: $455.50",
        },
        {
            "role": "assistant",
            "content": json.dumps(
                {"vendor": "Northwind Logistics LLC", "invoice_number": "INV-4092", "total": 455.5}
            ),
        },
    ]
}
Path("invoices_sample.jsonl").write_text(json.dumps(sample) + "\\n", encoding="utf-8")
run_cmd(["actuator", "data", "validate", "invoices_sample.jsonl", "--method", "sft"])
""",
            ),
            StepCell(
                cell_id="train-json-extractor",
                heading="Step 2: Preview and Run QLoRA SFT",
                description="",
                code="""
DATASET = "example:tiny-sft"  # Replace with prepared_invoices/train.jsonl
run_cmd([
    "actuator", "train", DATASET,
    "--model", "Qwen/Qwen3-4B",
    "--low-memory",
    "--fast",
    "--out", "runs/invoice-json-sft",
    "--overwrite",
])
run_cmd(["actuator", "explain", "runs/invoice-json-sft", "--plain"])
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="openai-finetuning-migration",
        filename="u-openai-finetuning-migration.ipynb",
        title="Actuator University: Bring Your OpenAI Fine-Tuning Data to Open Weights",
        summary=(
            "Drop an existing OpenAI `messages` JSONL fine-tuning file straight into local QLoRA "
            "with zero schema conversion, inspect the Before/After Verdict, and export to GGUF / vLLM."
        ),
        extras=("cuda",),
        gpu_note="Runs on an 8–24 GB GPU (free 15 GB Colab GPU fits Qwen3-4B / Llama-3.1-8B QLoRA).",
        doc_path="docs/university/general/g8-migrate-from-openai-finetuning.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="validate-openai-jsonl",
                heading="Step 1: Validate OpenAI `messages` JSONL Without Converting",
                description="Upload your OpenAI `.jsonl` file and confirm assistant-only token masking.",
                code="""
import json
from pathlib import Path

row = {
    "messages": [
        {"role": "system", "content": "Classify billing requests as strict JSON."},
        {"role": "user", "content": "Double-billed for seat upgrade on invoice #8831."},
        {"role": "assistant", "content": json.dumps({"queue": "billing_dispute", "priority": "high"})},
    ]
}
Path("openai_finetune.jsonl").write_text(json.dumps(row) + "\\n", encoding="utf-8")
run_cmd([
    "actuator", "data", "validate", "openai_finetune.jsonl",
    "--method", "sft",
    "--model", "Qwen/Qwen3-4B",
])
""",
            ),
            StepCell(
                cell_id="train-migrated",
                heading="Step 2: Train Open Replacement & Inspect Verdict",
                description="",
                code="""
DATASET = "example:tiny-sft"  # Replace with your validated openai_finetune.jsonl split
run_cmd([
    "actuator", "train", DATASET,
    "--model", "Qwen/Qwen3-4B",
    "--low-memory",
    "--fast",
    "--out", "runs/migrated-open-model",
    "--overwrite",
])
run_cmd(["actuator", "explain", "runs/migrated-open-model", "--plain"])
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="literature-qa-citations",
        filename="u-literature-qa-citations.ipynb",
        title="Actuator University (Life Sciences): Literature Q&A That Cites and Abstains",
        summary=(
            "Train citation-grounded biomedical literature QA on `qiaojin/PubMedQA` (MIT) and "
            "sharpen inline citation fidelity and abstention with `env:sci-provenance` GRPO."
        ),
        extras=("cuda", "rl", "science"),
        gpu_note="Runs on a 12–16 GB GPU (free 15 GB Colab GPU or local RTX GPU).",
        doc_path="docs/university/life-sciences/l2-literature-qa-citations.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="fetch-lit-recipe",
                heading="Step 1: Fetch the Grounded Literature SFT Recipe & Dry-Run",
                description="Preview the science starter recipe before downloading model weights.",
                code="""
run_cmd(["actuator", "recipes", "fetch", "science/lit-qa-grounded-sft", "--out", "lit-qa.yaml"])
run_cmd(["actuator", "validate", "lit-qa.yaml"])
run_cmd(["actuator", "run", "lit-qa.yaml", "--dry-run"])
""",
            ),
            StepCell(
                cell_id="run-provenance-grpo",
                heading="Step 2: Run `env:sci-provenance` GRPO Dry-Run / Smoke Training",
                description="Set `RUN_TRAINING = True` to run GRPO against Actuator's zero-dep provenance verifier.",
                code="""
RUN_TRAINING = False
cmd = [
    "actuator", "train", "env:sci-provenance",
    "--model", "Qwen/Qwen3-4B",
    "--low-memory",
    "--steps", "20",
    "--canary", "science",
    "--eval", "epistemic",
    "--out", "runs/pubmed-provenance-grpo",
    "--overwrite",
]
if not RUN_TRAINING:
    cmd.append("--dry-run")
run_cmd(cmd)
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="chemistry-rdkit-rl",
        filename="u-chemistry-rdkit-rl.ipynb",
        title="Actuator University (Life Sciences): Chemistry & Molecular Design with RDKit Rewards",
        summary=(
            "Train `Qwen/Qwen3-4B` with GRPO against Actuator's deterministic RDKit chemistry "
            "verifier (`env:sci-chem`) checking canonical SMILES, descriptors, SMARTS, and stoichiometry."
        ),
        extras=("cuda", "rl", "science"),
        gpu_note="Runs on a 12–16 GB GPU (requires the `[science]` extra for RDKit).",
        doc_path="docs/university/life-sciences/l4-chemistry-rdkit-rl.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="fetch-chem-recipe",
                heading="Step 1: Fetch `science/sci-chem-grpo` and Preview",
                description="Validates RDKit availability and previews the GRPO recipe.",
                code="""
run_cmd(["actuator", "recipes", "fetch", "science/sci-chem-grpo", "--out", "sci-chem.yaml"])
run_cmd(["actuator", "validate", "sci-chem.yaml"])
run_cmd(["actuator", "run", "sci-chem.yaml", "--dry-run"])
""",
            ),
            StepCell(
                cell_id="run-chem-grpo",
                heading="Step 2: Run RDKit-Verified GRPO",
                description="Set `RUN_TRAINING = True` to execute training and print the Verdict.",
                code="""
RUN_TRAINING = False
if RUN_TRAINING:
    run_cmd(["actuator", "run", "sci-chem.yaml"])
    run_cmd(["actuator", "explain", "runs/sci-chem-grpo", "--plain"])
else:
    print("Set RUN_TRAINING = True above to launch full RDKit GRPO training.")
""",
            ),
        ),
    ),
    NotebookSpec(
        slug="assay-variant-ranking",
        filename="u-assay-variant-ranking.ipynb",
        title="Actuator University (Life Sciences): Rank Your Assay's Variants (Design–Build–Test–Learn)",
        summary=(
            "Convert a lab assay table of sequences and experimental measurements into leak-free "
            "better/worse pairs, train a `transform.kind: reward` scalar scoring head on a causal "
            "text backbone, and score ranking agreement on strictly held-out variants."
        ),
        extras=("cuda", "science"),
        gpu_note="Runs on an 8–16 GB GPU. Note: native DNA foundation backbones are not yet verified on `kind: reward`.",
        doc_path="docs/university/life-sciences/l7-assay-variant-ranking.md",
        blob_subpath="notebooks/university",
        steps=(
            StepCell(
                cell_id="build-assay-pairs",
                heading="Step 1: Split Unique Variants First, Then Build Better/Worse Pairs",
                description=(
                    "Partitions unique variants before pairing so zero unseen sequences leak into "
                    "training pairs, filtering pairs below assay replicate noise."
                ),
                code="""
import json
import random
from pathlib import Path

# Replace this synthetic example with your lab's assay_round1.csv
demo_variants = [
    {"variant_id": f"var_{i:03d}", "sequence": f"ACGTACGT{'A' if i % 2 == 0 else 'G'}CTA{i:02d}", "assay_value": 0.2 * i}
    for i in range(1, 21)
]
rng = random.Random(42)
rng.shuffle(demo_variants)
cut = int(0.8 * len(demo_variants))
splits = {"train": demo_variants[:cut], "unseen": demo_variants[cut:]}

prompt = "Score the predicted activity of this sequence variant in our expression assay:"
min_gap = 0.25

for name, subset in splits.items():
    pairs = []
    for i in range(len(subset)):
        for j in range(i + 1, len(subset)):
            a, b = subset[i], subset[j]
            if abs(a["assay_value"] - b["assay_value"]) < min_gap:
                continue
            hi, lo = (a, b) if a["assay_value"] > b["assay_value"] else (b, a)
            pairs.append({
                "prompt": prompt,
                "chosen": f"Sequence: {hi['sequence']}",
                "rejected": f"Sequence: {lo['sequence']}",
            })
    Path(f"assay_pairs_{name}.jsonl").write_text(
        "\\n".join(json.dumps(p) for p in pairs) + "\\n", encoding="utf-8"
    )
    print(f"{name}: {len(subset)} unique variants -> {len(pairs)} pairs")

run_cmd(["actuator", "data", "validate", "assay_pairs_train.jsonl", "--method", "reward"])
""",
            ),
            StepCell(
                cell_id="validate-reward-recipe",
                heading="Step 2: Write & Validate a `kind: reward` Scoring Head Recipe",
                description="Set `RUN_TRAINING = True` to train the scalar scoring head and read the Verdict.",
                code="""
from pathlib import Path

recipe_yaml = \"\"\"run:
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
  max_length: 1024
  per_device_train_batch_size: 4
  gradient_accumulation_steps: 2
  optim: paged_adamw_8bit
  gradient_checkpointing: true
eval:
  mode: fast
  heldout_fraction: 0.1
export:
  format: adapter
report: runs/assay-variant-ranker/
\"\"\"
Path("assay-variant-ranker.yaml").write_text(recipe_yaml, encoding="utf-8")
run_cmd(["actuator", "validate", "assay-variant-ranker.yaml"])
run_cmd(["actuator", "run", "assay-variant-ranker.yaml", "--dry-run"])

RUN_TRAINING = False
if RUN_TRAINING:
    run_cmd(["actuator", "run", "assay-variant-ranker.yaml"])
    run_cmd(["actuator", "explain", "runs/assay-variant-ranker", "--plain"])
""",
            ),
        ),
    ),
)

SPECS_BY_SLUG: dict[str, NotebookSpec] = {spec.slug: spec for spec in NOTEBOOK_SPECS}


def _select_specs(only: list[str] | None) -> list[NotebookSpec]:
    if not only:
        return list(NOTEBOOK_SPECS)
    unknown = [slug for slug in only if slug not in SPECS_BY_SLUG]
    if unknown:
        valid = ", ".join(sorted(SPECS_BY_SLUG))
        raise SystemExit(f"unknown notebook slug(s): {', '.join(unknown)} (valid: {valid})")
    return [SPECS_BY_SLUG[slug] for slug in only]


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Stamp and verify Actuator University Colab/local notebooks from one template."
    )
    parser.add_argument(
        "--out",
        type=pathlib.Path,
        default=None,
        help="Output directory where stamped .ipynb files will be written (or checked against with --check).",
    )
    parser.add_argument(
        "--only",
        nargs="+",
        default=None,
        metavar="SLUG",
        help="Stamp or check only the named notebook slug(s).",
    )
    parser.add_argument(
        "--check",
        action="store_true",
        help="Validate every selected notebook's nbformat 4 schema, Python AST, and tracked repo parity.",
    )
    parser.add_argument(
        "--list",
        action="store_true",
        help="List all configured University notebook slugs and exit.",
    )
    args = parser.parse_args(argv)

    if args.list:
        for spec in NOTEBOOK_SPECS:
            tracked = f" (tracked: {spec.tracked_repo_path})" if spec.tracked_repo_path else ""
            print(f"{spec.slug:30s} {spec.filename}{tracked}")
        return 0

    specs = _select_specs(args.only)

    if not args.check and args.out is None:
        parser.error("pass --out DIR to stamp notebooks, --check to validate, or --list")

    errors: list[str] = []
    if args.out is not None and not args.check:
        args.out.mkdir(parents=True, exist_ok=True)

    for spec in specs:
        nb = build_notebook(spec)
        rendered = serialize_notebook(nb)
        errors.extend(validate_notebook_dict(nb, spec.filename))

        if args.check:
            if args.out is not None:
                candidate = args.out / spec.filename
                if not candidate.exists():
                    errors.append(f"missing stamped notebook: {candidate}")
                elif candidate.read_text(encoding="utf-8") != rendered:
                    errors.append(f"out-of-date notebook: {candidate}")
            elif spec.tracked_repo_path is not None:
                tracked = REPO_ROOT / spec.tracked_repo_path
                if not tracked.exists():
                    errors.append(f"missing tracked notebook: {tracked}")
                elif tracked.read_text(encoding="utf-8") != rendered:
                    errors.append(
                        f"tracked notebook {spec.tracked_repo_path} differs from template; "
                        f"run `python3 scripts/stamp-university-notebooks.py --only {spec.slug} --out {tracked.parent}`"
                    )
        else:
            assert args.out is not None
            dest = args.out / spec.filename
            dest.write_text(rendered, encoding="utf-8")
            print(f"stamped {dest}")

    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1

    if args.check:
        print(f"ok: {len(specs)} University notebook spec(s) validated (nbformat 4.5 + Python AST)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
