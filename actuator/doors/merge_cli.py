"""``actuator merge CONFIG.yml --out DIR [--data FILE]``, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py`` registers;
mergekit and the judge are imported inside ``run``, so this module imports on the base install.
The user's mergekit YAML is used unchanged (:func:`actuator.doors.mergekit.merge`); the merged
model goes to ``DIR/model`` and is judged against each model it merged
(:func:`actuator.doors.judge`).
"""

from __future__ import annotations

import argparse
from pathlib import Path

from actuator.errors import ActuatorRefusal

__all__ = ["COMMAND", "HELP", "PACK", "add_arguments", "run"]

COMMAND = "merge"
HELP = (
    "merge models as your mergekit YAML says (used as is), then judge the result against each "
    "model it merged"
)

PACK = "format-invariants"
"""The judgement without ``--data``: the shipped probe pack that checks a model still answers
in the format each prompt asks for (``actuator/probes/packs/format-invariants``), which needs no
rows of the user's and no download, and is what a broken merge fails first."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "config",
        metavar="CONFIG.yml",
        help="a mergekit configuration, the YAML mergekit-yaml reads; used unchanged",
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help=(
            "a new or empty directory: the merged model goes in DIR/model, and the verdict "
            "against each model it merged in DIR/against-1, DIR/against-2, ..."
        ),
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help=(
            f"your own rows: the merged model and each input answer them; one that does worse on "
            f"them is reported as not certified and, under --strict-gate, exits 2 (default: the "
            f"{PACK} probe pack)"
        ),
    )
    parser.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "exit 2 when the merged model did worse on --data or on the probe pack (by default "
            "that is reported and the exit code is 0)"
        ),
    )


def run(args: argparse.Namespace) -> int:
    from actuator.doors import data_file, judge, new_out
    from actuator.doors.mergekit import merge
    from actuator.eval.spec import HELDOUT

    config = Path(args.config)
    if not config.is_file():
        raise ActuatorRefusal(
            f"{config}: no such file. Give a mergekit configuration (the YAML mergekit-yaml "
            f"reads). Nothing was merged."
        )
    out = new_out(args.out)
    data = data_file(args.data)
    model = out / "model"
    inputs = merge(config, model)
    print(f"  merged into {model}")
    return judge(
        model,
        inputs,
        out,
        evals=[HELDOUT] if data else [PACK],
        data=data,
        strict_gate=bool(getattr(args, "strict_gate", False)),
    )
