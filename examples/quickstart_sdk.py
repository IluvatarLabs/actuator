#!/usr/bin/env python3
"""Quickstart Python SDK example: preview, train, evaluate, chat, and export.

Runs a strictly read-only dry run by default so you can inspect the generated
recipe and catalog without needing a GPU or downloading model weights:

    python examples/quickstart_sdk.py

Pass ``--run`` with a local or Hub model to execute the single-process training
and Before/After Verdict pipeline end to end:

    python examples/quickstart_sdk.py --run --model Qwen/Qwen3-4B --out runs/sdk-quickstart

Without ``--model`` it trains a tiny random-weight test model: the whole pipeline runs in
about a minute, and its sample reply is noise.
"""

from __future__ import annotations

import argparse
from pathlib import Path

import actuator
from actuator.recipes.catalog import list_catalog

DEFAULT_DATA = Path(__file__).resolve().parent / "data" / "tiny-sft.jsonl"
DEFAULT_MODEL = (
    "trl-internal-testing/tiny-Qwen2ForCausalLM-2.5@4b10ebee6e13a2669155516652960f50984399fd"
)


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Actuator Python SDK quickstart.")
    parser.add_argument(
        "--data",
        default=str(DEFAULT_DATA),
        help="Training data path or Hugging Face dataset ID.",
    )
    parser.add_argument(
        "--model",
        default=DEFAULT_MODEL,
        help="Model ID or local checkpoint directory.",
    )
    parser.add_argument(
        "--preset",
        default="fast",
        choices=("fast", "balanced", "best", "low-memory"),
        help="Training preset.",
    )
    parser.add_argument(
        "--engine",
        default=None,
        choices=("actuator", "unsloth", "trl", "mlx"),
        help="Training engine (default: the one for this computer, actuator on NVIDIA, mlx on a Mac).",
    )
    parser.add_argument(
        "--out",
        default="runs/sdk-quickstart",
        help="Output run directory (used only when --run is passed).",
    )
    parser.add_argument(
        "--run",
        action="store_true",
        help="Execute real training instead of a read-only dry-run preview.",
    )
    parser.add_argument(
        "--export-gguf",
        default=None,
        help="Optional output directory for an auto-judged GGUF export after training.",
    )
    return parser.parse_args()


def main() -> int:
    args = parse_args()

    catalog = list_catalog()
    print(f"Actuator {actuator.__version__} — {len(catalog)} catalog recipes available.")
    print(f"Sample catalog IDs: {', '.join(item['id'] for item in catalog[:5])}")

    result = actuator.train(
        data=args.data,
        model=args.model,
        preset=args.preset,
        engine=args.engine,
        eval_mode="fast",
        out=args.out,
        overwrite=True,
        dry_run=not args.run,
    )

    print(f"\nExit code: {result.exit_code}")
    print(f"Verdict status: {result.verdict.status}")
    if result.verdict.summary:
        print(f"Verdict summary: {result.verdict.summary}")

    if not args.run:
        preview_lines = (result.recipe or "").splitlines()
        print(f"Compiled recipe preview ({len(preview_lines)} lines):")
        for line in preview_lines[:20]:
            print(f"  {line}")
        if len(preview_lines) > 20:
            print("  ...")
        print("\nPass --run to execute training and compute a live Before/After Verdict.")
        return result.exit_code

    if result.artifact is not None:
        print(f"Saved artifact: {result.artifact}")
        reply = result.chat("Summarize what you learned in one sentence.")
        print(f"Sample reply: {reply}")
        if args.export_gguf:
            exported = result.export(gguf="q4_k_m", out=args.export_gguf)
            print(f"Exported {exported.format} files to {exported.path}: {exported.files}")

    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
