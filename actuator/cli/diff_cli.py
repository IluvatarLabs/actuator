"""``actuator diff ARTIFACT [--against BASE] [--data FILE] [--concepts FILE]`` CLI command."""

from __future__ import annotations

import argparse
import json

from actuator.cli.declare import arg, as_json, flag, flags_of

DiffFlags = {
    "artifact": arg(
        "run directory, export-adapter, export-native, or standalone model directory",
        metavar="ARTIFACT",
    ),
    "against": flag(
        "base model directory or Hugging Face repo id (auto-resolved from receipt/adapter when omitted)",
        metavar="BASE",
    ),
    "data": flag(
        "prompts/rows file to diff on (default: held-out split from run, or built-in probes)",
        metavar="FILE",
    ),
    "concepts": flag(
        "custom concept axes JSONL/JSON file ({name, pos, neg, [probes]})", metavar="FILE"
    ),
    "max_examples": flag(
        "maximum number of examples to score for token KL and layer drift (default: 16)", 16, "N"
    ),
    "out": flag(
        "output directory or .json path for diff.json (default: <artifact>/diff/diff.json)",
        metavar="DIR",
    ),
    "as_json": as_json("print the full signed actuator.diff/v1 JSON report to stdout"),
}


def run(args: argparse.Namespace) -> int:
    from actuator.diff.report import format_diff_summary
    from actuator.diff.run import run_diff

    asked = {name: getattr(args, name) for name in flags_of(DiffFlags) if name != "as_json"}
    report = run_diff(asked.pop("artifact"), **asked)
    print(json.dumps(report, indent=2) if args.as_json else format_diff_summary(report))
    return 0
