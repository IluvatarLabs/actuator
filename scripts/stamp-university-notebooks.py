#!/usr/bin/env python3
"""Stamp and validate Actuator University Colab/local notebooks from one nbformat-4.5 template."""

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
_INSTALL_TPL = (
    "# Install uv, then Actuator ({target})\n"
    "# (`uv pip install --system --torch-backend auto` selects cu126 on CUDA 12 drivers and cu130 on R580+ GPUs).\n"
    "import subprocess\nimport sys\n\n\n"
    'def run_cmd(cmd: list[str]) -> None:\n    print("$", " ".join(cmd))\n    subprocess.run(cmd, check=True)\n\n\n'
    'run_cmd([sys.executable, "-m", "pip", "install", "-q", "--upgrade", "uv"])\n'
    'run_cmd([\n    sys.executable, "-m", "uv", "pip", "install", "--system",\n'
    '    "--torch-backend", "auto", "--python", sys.executable, "--upgrade",\n    "{target}",\n])'
)
_GPU_CELL = (
    "import torch\n\nif not torch.cuda.is_available():\n"
    '    raise RuntimeError(\n        "No GPU detected. In Colab, open Runtime -> Change runtime type -> GPU and run again."\n    )\n\n'
    'gpu_name = torch.cuda.get_device_name(0)\nvram_gb = torch.cuda.get_device_properties(0).total_memory / (1024**3)\n'
    'print(f"GPU: {gpu_name} ({vram_gb:.1f} GB VRAM)")\nrun_cmd(["actuator", "doctor"])'
)


@dataclass(frozen=True)
class StepCell:
    cell_id: str
    heading: str
    description: str
    code: str


@dataclass(frozen=True)
class NotebookSpec:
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


def _lines(text: str) -> list[str]:
    stripped = text.strip("\n")
    if not stripped:
        return []
    parts = stripped.split("\n")
    return [f"{p}\n" for p in parts[:-1]] + [parts[-1]]


def _cell(cell_id: str, kind: str, body: str) -> dict[str, Any]:
    if kind == "markdown":
        return {"cell_type": "markdown", "id": cell_id, "metadata": {}, "source": _lines(body)}
    return {"cell_type": "code", "execution_count": None, "id": cell_id, "metadata": {}, "outputs": [], "source": _lines(body)}


def _sft_code(dataset: str, run_dir: str, extra: tuple[str, ...] = ()) -> str:
    flags = ", ".join(f'"{f}"' for f in ("--model", "Qwen/Qwen3-4B", "--low-memory", "--fast", *extra))
    return f'DATASET = "{dataset}"\nRUN_DIR = "{run_dir}"\nrun_cmd(["actuator", "train", DATASET, {flags}, "--out", RUN_DIR, "--overwrite"])\nrun_cmd(["actuator", "explain", RUN_DIR, "--plain"])'


def _recipe_code(recipe: str, yaml_name: str) -> str:
    return f'run_cmd(["actuator", "recipes", "fetch", "{recipe}", "--out", "{yaml_name}"])\nrun_cmd(["actuator", "validate", "{yaml_name}"])\nrun_cmd(["actuator", "run", "{yaml_name}", "--dry-run"])'


def _jsonl_code(filename: str, rows: list[dict[str, Any]], extra: tuple[str, ...] = ()) -> str:
    return (
        f'import json\nfrom pathlib import Path\nrows = json.loads({json.dumps(rows)!r})\n'
        f'Path({filename!r}).write_text("\\n".join(json.dumps(r) for r in rows) + "\\n", encoding="utf-8")\n'
        f'run_cmd(["actuator", "data", "validate", {filename!r}, "--method", "sft", *{list(extra)!r}])'
    )


def _doc_qa_steps() -> tuple[StepCell, ...]:
    s1 = "\n\n".join([
        'from pathlib import Path\n\ndocs_dir = Path("my_docs")\ndocs_dir.mkdir(exist_ok=True)',
        '(docs_dir / "handbook.md").write_text(\n    """# Acme Robotics Support Handbook\n\n## Warranty & Returns\n'
        'All Acme Rover units include a 24-month hardware warranty covering motors, sensors, and battery cells.\n'
        'Customers may return unopened units within 45 days for a full refund with zero restocking fee.\n\n## Calibration Procedure\n'
        'If the LiDAR ring reports error code 402, power-cycle the Rover on a flat matte surface and hold the\n'
        'Calibration button for 5 seconds until the status LED turns solid green.\n\n## Firmware Updates\n'
        'Firmware updates are delivered offline as signed `.bin` packages. Copy the package to a standard USB flash drive,\n'
        'insert it into the rear service port, and reboot while holding the Home button.\n""",\n    encoding="utf-8",\n)',
        '(docs_dir / "maintenance_checklist.md").write_text(\n    """# Acme Rover Preventive Maintenance Checklist\n\n## Monthly Inspection\n'
        'Clean the optical LiDAR lens with a dry microfiber cloth and verify wheel hub bolts are torqued to 6.5 Nm.\n'
        'Replace the intake dust filter every 500 operating hours or every 6 months, whichever comes first.\n\n## Battery Storage\n'
        'Store spare battery packs at 40% to 60% state of charge in a dry room between 10 C and 25 C.\n'
        'Never leave a depleted pack below 15% charge for more than 14 days.\n""",\n    encoding="utf-8",\n)',
        'print("Documents ready:", [p.name for p in sorted(docs_dir.iterdir())])',
    ])
    s2 = "\n\n".join([
        'import json\nfrom pathlib import Path',
        '# Leave `prompts:` out when passing --documents (Actuator builds grounded Q&A prompts from your docs).\n'
        'spec_path = Path("doc_qa_spec.yaml")\nspec_path.write_text(\n    """backend: transformers\nmodel: Qwen/Qwen3-4B\nmax_new_tokens: 4096\n""",\n    encoding="utf-8",\n)',
        'run_cmd([\n    "actuator", "data", "generate", str(spec_path),\n    "--documents", "my_docs",\n    "--count", "35",\n    "--out", "generated_qa",\n])',
        'gen_report_path = Path("generated_qa") / "generation.json"\nif gen_report_path.exists():\n'
        '    gen_report = json.loads(gen_report_path.read_text(encoding="utf-8"))\n    print("Generation summary:")\n'
        '    for key in (\n        "rows",\n        "grounded_kept",\n        "ungrounded_dropped",\n        "near_duplicates_dropped",\n        "coverage",\n    ):\n'
        '        if key in gen_report:\n            print(f"  {key}: {gen_report[key]}")',
        '# Validate structure, PII/secret checks, and exact assistant token masking\nrun_cmd([\n    "actuator", "data", "validate", "generated_qa/generated.jsonl",\n    "--method", "sft",\n    "--model", "Qwen/Qwen3-4B",\n])',
        '# Remove near-duplicate rows and build a reproducible train/dev/unseen split\nrun_cmd([\n    "actuator", "data", "split", "generated_qa/generated.jsonl",\n    "--method", "sft",\n    "--near-duplicates", "0.9",\n    "--out", "prepared_qa",\n])',
        'split_path = Path("prepared_qa") / "split.json"\nif split_path.exists():\n    split_report = json.loads(split_path.read_text(encoding="utf-8"))\n'
        '    near = split_report.get("near_duplicates") or {}\n    left_out = near.get("left_out") or []\n    print(f"Near-duplicates removed before split: {len(left_out)}")\n'
        '    counts = split_report.get("counts") or {}\n    if counts:\n        print("Split row counts:", counts)',
    ])
    s3 = 'RUN_DIR = "runs/company-docs-model"\n\nrun_cmd([\n    "actuator", "train", "prepared_qa/train.jsonl",\n    "--model", "Qwen/Qwen3-4B",\n    "--low-memory",\n    "--fast",\n    "--out", RUN_DIR,\n    "--overwrite",\n])'
    s4 = (
        'import json\nfrom pathlib import Path\n\n# Print Actuator\'s plain-English Before/After Verdict\nrun_cmd(["actuator", "explain", "runs/company-docs-model", "--plain"])\n\n'
        '# Display side-by-side held-out examples recorded in receipt.json\nreceipt_path = Path("runs/company-docs-model") / "receipt.json"\nif receipt_path.exists():\n'
        '    receipt = json.loads(receipt_path.read_text(encoding="utf-8"))\n    examples = (receipt.get("heldout") or {}).get("examples") or []\n'
        '    for idx, item in enumerate(examples[:5], 1):\n        print(f"\\n--- Held-out example {idx} ---")\n        print("Prompt:  ", item.get("prompt", ""))\n        print("Before:  ", item.get("original", ""))\n        print("After:   ", item.get("trained", ""))'
    )
    s5 = (
        'import subprocess\n\nPROMPT = "My Acme Rover LiDAR ring is showing error code 402. How do I recalibrate it?"\n\n'
        '# Side-by-side Compare Chat: asks both the original base model and your trained model\n# using one warm base model + instant adapter toggling.\n'
        'result = subprocess.run(\n    ["actuator", "chat", "runs/company-docs-model/export-adapter", "--compare"],\n    input=PROMPT + "\\n",\n    text=True,\n    capture_output=True,\n    check=True,\n)\nprint(result.stdout)'
    )
    s6 = "\n\n".join([
        'from pathlib import Path',
        '# 1. Export directly from export-adapter to auto-judged GGUF (q4_k_m) + Ollama Modelfile\nrun_cmd([\n    "actuator", "export", "runs/company-docs-model/export-adapter",\n    "--gguf", "--quant", "q4_k_m",\n    "--out", "runs/company-docs-gguf",\n])',
        'gguf_files = sorted(Path("runs/company-docs-gguf").glob("*.gguf"))\nprint("Exported GGUF files:", [str(p) for p in gguf_files])\nprint(\n    "To run locally in Ollama: "\n    "ollama create acme-support -f runs/company-docs-gguf/Modelfile && ollama run acme-support"\n)',
        '# 2. Optional: download the GGUF file directly in Google Colab\nDOWNLOAD_IN_COLAB = False\nif DOWNLOAD_IN_COLAB and gguf_files:\n    try:\n        from google.colab import files\n        files.download(str(gguf_files[0]))\n    except ImportError:\n        print("Not running in Google Colab; files remain in runs/company-docs-gguf/")',
        '# 3. Optional: push your trained model (and auto-generated model card) to Hugging Face Hub\nPUSH_TO_HUB = False\nHF_REPO = "your-username/acme-support-qwen3-4b"\nif PUSH_TO_HUB:\n    run_cmd(["actuator", "push", "runs/company-docs-model/export-adapter", "--repo", HF_REPO])',
    ])
    return (
        StepCell("create-sample-docs", "Step 1: Drop Your Documents into `my_docs/`", "This cell creates two sample company documents in `my_docs/`. To use your own files in Google Colab, upload any `.pdf`, `.docx`, `.md`, or `.txt` files into `my_docs/` using the left folder panel.", s1),
        StepCell("generate-verified-qa", "Step 2: Generate Verified Q&A, Check Grounding, PII & Document Coverage", "Generate Q&A pairs locally from `my_docs/`, inspect grounding verification and document coverage in `generation.json`, run `actuator data validate` (schema, token masking, and PII/secret scan), and deduplicate near-copies before splitting.", s2),
        StepCell("train-run", "Step 3: Fine-Tune Qwen3-4B on Your Verified Dataset", "", s3),
        StepCell("inspect-verdict", "Step 4: Inspect Before/After Verdict", "", s4),
        StepCell("chat-compare", "Step 5: Ask Your Document-Trained Model a Question", "", s5),
        StepCell("export-and-share", "Step 6: Export to GGUF & Ollama", "", s6),
    )


NOTEBOOK_SPECS: tuple[NotebookSpec, ...] = (
    NotebookSpec("own-documents-to-model", "09-own-documents-to-model.ipynb", "Turn Your Own PDFs, Markdown & Company Docs into a Private Model",
                 "No training JSONL required! Drop PDFs, Word `.docx` files, or Markdown handbooks into a folder — Actuator extracts the text (`[documents]`), synthesizes Q&A rows locally with source-passage grounding verification, scans for personal data and secrets, removes near-duplicates, reports per-document coverage, fine-tunes a model on them, gives you a plain-English Before/After Verdict, and exports a single GGUF file for Ollama.",
                 ("cuda", "documents"), "Click **Runtime → Run all** on a free 15 GB Colab GPU (or any 8 GB+ GPU).", "docs/university/general/g1-documents-to-private-expert.md", _doc_qa_steps(), tracked_repo_path="notebooks/09-own-documents-to-model.ipynb"),
    NotebookSpec("calibrated-decision-model", "u-calibrated-decision-model.ipynb", "Actuator University: A Calibrated Decision Model", "Fine-tune `Qwen/Qwen3.5-4B` on decision prompts with `--eval epistemic`.", ("cuda",), "Runs on a 12–15 GB GPU.", "docs/university/general/g2-calibrated-decision-model.md",
                 (StepCell("prepare-decisions", "Step 1: Prepare & Validate Decision Examples", "", _jsonl_code("decisions_sample.jsonl", [{"prompt": "Classify urgency (A/D): Checkout 500.", "completion": "A"}, {"prompt": "Classify urgency (A/D): Check thing?", "completion": "D"}])),
                  StepCell("train-calibrated", "Step 2: Train With `--eval epistemic` and Inspect the Verdict", "", _sft_code("example:tiny-sft", "runs/calibrated-decision", ("--eval", "epistemic")))), blob_subpath="notebooks/university"),
    NotebookSpec("exact-json-from-pdfs", "u-exact-json-from-pdfs.ipynb", "Actuator University: Exact JSON Extraction from PDFs & Tables", "Train a compact 4B JSON extractor from document examples.", ("cuda", "documents"), "Runs on an 8–15 GB GPU.", "docs/university/general/g3-exact-json-from-pdfs.md",
                 (StepCell("validate-json-rows", "Step 1: Validate Document-to-JSON Training Rows", "", _jsonl_code("invoices_sample.jsonl", [{"messages": [{"role": "user", "content": "INVOICE #INV-4092 Total $455.50"}, {"role": "assistant", "content": '{"invoice_number": "INV-4092", "total": 455.5}'}]}])),
                  StepCell("train-json-extractor", "Step 2: Preview and Run QLoRA SFT", "", _sft_code("example:tiny-sft", "runs/invoice-json-sft"))), blob_subpath="notebooks/university"),
    NotebookSpec("openai-finetuning-migration", "u-openai-finetuning-migration.ipynb", "Actuator University: Bring Your OpenAI Fine-Tuning Data to Open Weights", "Drop OpenAI `messages` JSONL straight into local QLoRA.", ("cuda",), "Runs on an 8–24 GB GPU.", "docs/university/general/g8-migrate-from-openai-finetuning.md",
                 (StepCell("validate-openai-jsonl", "Step 1: Validate OpenAI `messages` JSONL", "", _jsonl_code("openai_finetune.jsonl", [{"messages": [{"role": "user", "content": "Double-billed invoice #8831."}, {"role": "assistant", "content": '{"queue": "billing_dispute"}'}]}], ("--model", "Qwen/Qwen3-4B"))),
                  StepCell("train-migrated", "Step 2: Train Open Replacement & Inspect Verdict", "", _sft_code("example:tiny-sft", "runs/migrated-open-model"))), blob_subpath="notebooks/university"),
    NotebookSpec("literature-qa-citations", "u-literature-qa-citations.ipynb", "Actuator University (Life Sciences): Literature Q&A That Cites and Abstains", "Train citation-grounded biomedical QA with `env:sci-provenance` GRPO.", ("cuda", "rl", "science"), "Runs on a 12–16 GB GPU.", "docs/university/life-sciences/l2-literature-qa-citations.md",
                 (StepCell("fetch-lit-recipe", "Step 1: Fetch Grounded Literature SFT Recipe & Dry-Run", "", _recipe_code("science/lit-qa-grounded-sft", "lit-qa.yaml")),
                  StepCell("run-provenance-grpo", "Step 2: Run `env:sci-provenance` GRPO Dry-Run", "", 'RUN_TRAINING = False\ncmd = ["actuator", "train", "env:sci-provenance", "--model", "Qwen/Qwen3-4B", "--low-memory", "--steps", "20", "--canary", "science", "--eval", "epistemic", "--out", "runs/pubmed-provenance-grpo", "--overwrite"]\nif not RUN_TRAINING:\n    cmd.append("--dry-run")\nrun_cmd(cmd)')), blob_subpath="notebooks/university"),
    NotebookSpec("chemistry-rdkit-rl", "u-chemistry-rdkit-rl.ipynb", "Actuator University (Life Sciences): Chemistry & Molecular Design with RDKit Rewards", "Train `Qwen/Qwen3-4B` with GRPO against `env:sci-chem` RDKit rewards.", ("cuda", "rl", "science"), "Runs on a 12–16 GB GPU.", "docs/university/life-sciences/l4-chemistry-rdkit-rl.md",
                 (StepCell("fetch-chem-recipe", "Step 1: Fetch `science/sci-chem-grpo` and Preview", "", _recipe_code("science/sci-chem-grpo", "sci-chem.yaml")),
                  StepCell("run-chem-grpo", "Step 2: Run RDKit-Verified GRPO", "", 'RUN_TRAINING = False\nif RUN_TRAINING:\n    run_cmd(["actuator", "run", "sci-chem.yaml"])\n    run_cmd(["actuator", "explain", "runs/sci-chem-grpo", "--plain"])')), blob_subpath="notebooks/university"),
    NotebookSpec("assay-variant-ranking", "u-assay-variant-ranking.ipynb", "Actuator University (Life Sciences): Rank Your Assay's Variants", "Convert an assay table into leak-free pairs and train a `transform.kind: reward` scoring head.", ("cuda", "science"), "Runs on an 8–16 GB GPU.", "docs/university/life-sciences/l7-assay-variant-ranking.md",
                 (StepCell("build-assay-pairs", "Step 1: Split Unique Variants & Build Pairs", "", 'import json, random\nfrom pathlib import Path\nvariants = [{"s": f"ACGT{\'A\' if i % 2 == 0 else \'G\'}CTA{i:02d}", "y": 0.2 * i} for i in range(1, 21)]\nrandom.Random(42).shuffle(variants)\ncut = int(0.8 * len(variants))\nfor name, sub in (("train", variants[:cut]), ("unseen", variants[cut:])):\n    pairs = [{"prompt": "Score variant:", "chosen": f"Seq: {max(a, b, key=lambda x: x[\'y\'])[\'s\']}", "rejected": f"Seq: {min(a, b, key=lambda x: x[\'y\'])[\'s\']}"} for i, a in enumerate(sub) for b in sub[i + 1:] if abs(a["y"] - b["y"]) >= 0.25]\n    Path(f"assay_pairs_{name}.jsonl").write_text("\\n".join(json.dumps(p) for p in pairs) + "\\n", encoding="utf-8")\nrun_cmd(["actuator", "data", "validate", "assay_pairs_train.jsonl", "--method", "reward"])'),
                  StepCell("validate-reward-recipe", "Step 2: Write & Validate `kind: reward` Recipe", "", 'from pathlib import Path\nPath("assay-variant-ranker.yaml").write_text("run:\\n  id: assay-variant-ranker\\n  seed: 42\\nmodel: Qwen/Qwen3-4B\\nquantization: nf4\\ntransform:\\n  kind: reward\\n  dataset: assay_pairs_train.jsonl\\nbudget:\\n  epochs: 2\\ntraining:\\n  engine: actuator\\neval:\\n  mode: fast\\nexport:\\n  format: adapter\\nreport: runs/assay-variant-ranker/\\n", encoding="utf-8")\nrun_cmd(["actuator", "validate", "assay-variant-ranker.yaml"])\nrun_cmd(["actuator", "run", "assay-variant-ranker.yaml", "--dry-run"])')), blob_subpath="notebooks/university"),
)
SPECS_BY_SLUG: dict[str, NotebookSpec] = {s.slug: s for s in NOTEBOOK_SPECS}


def build_notebook(spec: NotebookSpec) -> dict[str, Any]:
    target = f"actuator-train[{','.join(spec.extras)}]" if spec.extras else "actuator-train"
    intro = f"# {spec.title}\n\n[![Open In Colab]({COLAB_BADGE})]({COLAB_BASE}/{spec.blob_subpath}/{spec.filename})\n\n{spec.gpu_note}\n\n{spec.summary}\n\nCompanion guide: `{spec.doc_path}`"
    cells = [_cell("intro", "markdown", intro), _cell("install-actuator", "code", _INSTALL_TPL.format(target=target)), _cell("check-gpu", "code", _GPU_CELL)]
    for step in spec.steps:
        cells.append(_cell(f"{step.cell_id}-md", "markdown", f"## {step.heading}\n\n{step.description}" if step.description else f"## {step.heading}"))
        cells.append(_cell(step.cell_id, "code", step.code))
    return {"cells": cells, "metadata": {"accelerator": "GPU", "kernelspec": {"display_name": "Python 3", "language": "python", "name": "python3"}, "language_info": {"name": "python", "version": "3.12"}}, "nbformat": 4, "nbformat_minor": 5}


def serialize_notebook(nb: dict[str, Any]) -> str:
    return json.dumps(nb, indent=1, ensure_ascii=False) + "\n"


def validate_notebook_dict(nb: dict[str, Any], label: str) -> list[str]:
    errs = [] if nb.get("nbformat") == 4 else [f"{label}: expected nbformat == 4"]
    cells = nb.get("cells")
    if not isinstance(cells, list) or not cells:
        return [*errs, f"{label}: notebook has no cells"]
    seen: set[str] = set()
    for idx, cell in enumerate(cells):
        cid, src = cell.get("id"), cell.get("source")
        if not isinstance(cid, str) or not cid or cid in seen:
            errs.append(f"{label}: invalid or duplicate cell id {cid!r} at {idx}")
        else:
            seen.add(cid)
        if not isinstance(src, list) or not all(isinstance(s, str) for s in src):
            errs.append(f"{label}: cell {cid or idx} source must be list[str]")
        elif cell.get("cell_type") == "code":
            try:
                ast.parse("".join(src), filename=f"{label}#{cid or idx}")
            except SyntaxError as exc:
                errs.append(f"{label}: cell {cid or idx} syntax error at line {exc.lineno}: {exc.msg}")
    return errs


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Stamp and verify Actuator University Colab/local notebooks.")
    ap.add_argument("--out", type=pathlib.Path, default=None)
    ap.add_argument("--only", nargs="+", default=None, metavar="SLUG")
    ap.add_argument("--check", action="store_true")
    ap.add_argument("--list", action="store_true")
    args = ap.parse_args(argv)
    if args.list:
        for s in NOTEBOOK_SPECS:
            print(f"{s.slug:30s} {s.filename}{f' (tracked: {s.tracked_repo_path})' if s.tracked_repo_path else ''}")
        return 0
    if args.only and (bad := [x for x in args.only if x not in SPECS_BY_SLUG]):
        raise SystemExit(f"unknown notebook slug(s): {', '.join(bad)}")
    specs = [SPECS_BY_SLUG[x] for x in args.only] if args.only else list(NOTEBOOK_SPECS)
    if not args.check and args.out is None:
        ap.error("pass --out DIR to stamp notebooks, --check to validate, or --list")
    if args.out is not None and not args.check:
        args.out.mkdir(parents=True, exist_ok=True)
    errors: list[str] = []
    for spec in specs:
        nb = build_notebook(spec)
        rendered = serialize_notebook(nb)
        errors.extend(validate_notebook_dict(nb, spec.filename))
        if args.check:
            target = (args.out / spec.filename) if args.out else ((REPO_ROOT / spec.tracked_repo_path) if spec.tracked_repo_path else None)
            if target is not None and (not target.exists() or target.read_text(encoding="utf-8") != rendered):
                errors.append(f"notebook missing or differs from template: {target}")
        elif args.out is not None:
            (args.out / spec.filename).write_text(rendered, encoding="utf-8")
            print(f"stamped {args.out / spec.filename}")
    if errors:
        for err in errors:
            print(f"ERROR: {err}", file=sys.stderr)
        return 1
    if args.check:
        print(f"ok: {len(specs)} University notebook spec(s) validated (nbformat 4.5 + Python AST)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
