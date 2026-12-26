"""``actuator steer MODEL --out DIR [--preset NAME | --pos FILE --neg FILE]`` CLI command."""

from __future__ import annotations

import argparse
from pathlib import Path

from actuator.cli.declare import arg, flag
from actuator.doors import data_file, judge, new_out
from actuator.doors.merge_cli import PACK
from actuator.eval.spec import HELDOUT

PRESETS = ("concise", "direct", "formal", "code-only", "decisive")
_ASKED = ("preset", "pos", "neg", "strength", "layers", "bake")
SteerFlags = {
    "model": arg(
        "Hugging Face model id (owner/name or owner/name@revision) or local model directory",
        metavar="MODEL",
    ),
    "out": flag(
        "new or empty output directory for steering.safetensors, metadata, and optional baked artifact",
        metavar="DIR",
        required=True,
    ),
    "preset": flag(
        "built-in contrastive prompt preset (mutually exclusive with --pos/--neg)", choices=PRESETS
    ),
    "pos": flag(
        "positive contrastive prompts file (JSONL/JSON/TXT; requires --neg)", metavar="FILE"
    ),
    "neg": flag(
        "negative contrastive prompts file (JSONL/JSON/TXT; requires --pos)", metavar="FILE"
    ),
    "strength": flag(
        "default steering multiplier alpha (default: 1.0; negative reverses direction)", 1.0
    ),
    "layers": flag(
        "target layers: 'auto' (middle band), 'START:END', or comma-separated indices (e.g. 10,12,14)",
        "auto",
    ),
    "bake": flag(
        "optionally bake the steering vector permanently into a LoRA adapter or merged 16-bit model",
        choices=("adapter", "merged"),
    ),
    "data": flag(
        "optional evaluation rows file to judge a baked artifact against the original model; one "
        "that does worse is reported as not certified and, under --strict-gate, exits 2",
        metavar="FILE",
    ),
    "strict_gate": flag(
        "exit 2 when a baked artifact did worse on --data or on the probe packs (by default that "
        "is reported and the exit code is 0)",
        False,
    ),
}


def run(args: argparse.Namespace) -> int:
    from actuator.surgery.run import check_steer, run_steer

    asked = {name: getattr(args, name) for name in _ASKED}
    check_steer(data=args.data, **asked)
    out = new_out(args.out)
    data = data_file(args.data)
    made = run_steer(args.model, out, data=data, **asked)
    print(
        f"  steering vector saved to {made.get('steering_file') or made.get('steering_dir', out)}"
    )
    if made.get("layers"):
        print(f"  layers: {made['layers']}  (strength {made.get('strength', args.strength)})")
    baked = made.get("baked") or {}
    folder = baked.get("artifact_dir") or made.get("baked_artifact")
    if not folder:
        return 0
    print(
        f"  baked {baked.get('output') or made.get('bake') or args.bake} artifact saved to {folder}"
    )
    if data is None:
        return 0
    return judge(
        Path(folder),
        [args.model],
        out,
        evals=[PACK, HELDOUT],
        data=data,
        strict_gate=args.strict_gate,
    )
