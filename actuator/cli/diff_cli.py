"""``actuator diff ARTIFACT [--against BASE] [--data FILE] [--concepts FILE]`` CLI command.

Pure stdlib at import time so ``actuator --help`` and ``actuator diff --help`` never load
PyTorch or transformers. Produces a digest-verified ``actuator.diff/v1`` report (``diff.json``).
"""

from __future__ import annotations

import argparse
import json

__all__ = ["COMMAND", "HELP", "add_arguments", "run"]

COMMAND = "diff"
HELP = "inspect token KL, activation drift, LoRA intruder dimensions, and concept shifts vs base"


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "artifact",
        metavar="ARTIFACT",
        help="run directory, export-adapter, export-native, or standalone model directory",
    )
    parser.add_argument(
        "--against",
        default=None,
        metavar="BASE",
        help=(
            "base model directory or Hugging Face repo id (auto-resolved from "
            "receipt/adapter when omitted)"
        ),
    )
    parser.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="prompts/rows file to diff on (default: held-out split from run, or built-in probes)",
    )
    parser.add_argument(
        "--concepts",
        default=None,
        metavar="FILE",
        help="custom concept axes JSONL/JSON file ({name, pos, neg, [probes]})",
    )
    parser.add_argument(
        "--max-examples",
        type=int,
        default=16,
        metavar="N",
        help="maximum number of examples to score for token KL and layer drift (default: 16)",
    )
    parser.add_argument(
        "--out",
        default=None,
        metavar="DIR",
        help="output directory or .json path for diff.json (default: <artifact>/diff/diff.json)",
    )
    parser.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="print the full signed actuator.diff/v1 JSON report to stdout",
    )


def run(args: argparse.Namespace) -> int:
    from actuator.cli._main import EXIT_OK
    from actuator.diff.report import format_diff_summary
    from actuator.diff.run import run_diff

    report = run_diff(
        args.artifact,
        against=args.against,
        data=args.data,
        concepts=args.concepts,
        max_examples=args.max_examples,
        out=args.out,
    )
    if getattr(args, "as_json", False):
        print(json.dumps(report, indent=2))
    else:
        print(format_diff_summary(report))
    return EXIT_OK
