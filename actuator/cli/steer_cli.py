"""``actuator steer MODEL --out DIR [--preset NAME | --pos FILE --neg FILE]`` CLI command.

Pure stdlib at import time so ``actuator --help`` and ``actuator steer --help`` never import
PyTorch or transformers. Validates every flag combination upfront before loading weights.
"""

from __future__ import annotations

import argparse

__all__ = ["COMMAND", "HELP", "PRESETS", "add_arguments", "run"]

COMMAND = "steer"
HELP = (
    "extract portable activation-steering vectors and optionally bake them into an adapter or model"
)

PRESETS: tuple[str, ...] = ("concise", "direct", "formal", "code-only", "decisive")


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        metavar="MODEL",
        help="Hugging Face model id (owner/name or owner/name@revision) or local model directory",
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help=(
            "new or empty output directory for steering.safetensors, metadata, and optional "
            "baked artifact"
        ),
    )
    parser.add_argument(
        "--preset",
        choices=PRESETS,
        default=None,
        help="built-in contrastive prompt preset (mutually exclusive with --pos/--neg)",
    )
    parser.add_argument(
        "--pos",
        default=None,
        metavar="FILE",
        help="positive contrastive prompts file (JSONL/JSON/TXT; requires --neg)",
    )
    parser.add_argument(
        "--neg",
        default=None,
        metavar="FILE",
        help="negative contrastive prompts file (JSONL/JSON/TXT; requires --pos)",
    )
    parser.add_argument(
        "--strength",
        type=float,
        default=1.0,
        help="default steering multiplier alpha (default: 1.0; negative reverses direction)",
    )
    parser.add_argument(
        "--layers",
        default="auto",
        help=(
            "target layers: 'auto' (middle band), 'START:END', or comma-separated indices "
            "(e.g. 10,12,14)"
        ),
    )
    parser.add_argument(
        "--bake",
        choices=("adapter", "merged"),
        default=None,
        help=(
            "optionally bake the steering vector permanently into a LoRA adapter or merged "
            "16-bit model"
        ),
    )
    parser.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help=(
            "optional evaluation rows file to judge a baked artifact against the original model; one "
            "that does worse is reported as not certified and, under --strict-gate, exits 2"
        ),
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "exit 2 when a baked artifact did worse on --data or on the probe packs (by default "
            "that is reported and the exit code is 0)"
        ),
    )


def run(args: argparse.Namespace) -> int:
    from pathlib import Path

    from actuator.cli._main import EXIT_OK
    from actuator.doors import data_file, judge, new_out
    from actuator.doors.merge_cli import PACK
    from actuator.eval.spec import HELDOUT
    from actuator.surgery.run import run_steer, validate_surgery_request

    validate_surgery_request(
        command="steer",
        preset=args.preset,
        pos=args.pos,
        neg=args.neg,
        strength=args.strength,
        layers=args.layers,
        bake=args.bake,
        data=args.data,
    )
    out = new_out(args.out)
    data = data_file(args.data)
    summary = run_steer(
        args.model,
        out,
        preset=args.preset,
        pos=args.pos,
        neg=args.neg,
        strength=args.strength,
        layers=args.layers,
        bake=args.bake,
        data=data,
    )
    steering_path = summary.get("steering_file") or summary.get("steering_dir", out)
    print(f"  steering vector saved to {steering_path}")
    if summary.get("layers"):
        print(f"  layers: {summary['layers']}  (strength {summary.get('strength', args.strength)})")
    baked = summary.get("baked") or {}
    baked_dir = baked.get("artifact_dir") or summary.get("baked_artifact")
    baked_kind = baked.get("output") or summary.get("bake") or args.bake
    if baked_dir:
        print(f"  baked {baked_kind} artifact saved to {baked_dir}")
        if data is not None:
            return judge(
                Path(baked_dir),
                [args.model],
                out,
                evals=[PACK, HELDOUT],
                data=data,
                strict_gate=bool(getattr(args, "strict_gate", False)),
            )
    return EXIT_OK
