"""``actuator abliterate MODEL --out DIR [--data FILE]``, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py`` registers;
everything else is imported inside ``run``, so this module imports on the base install. heretic
removes the model's refusals as its own program (:func:`actuator.doors.heretic.abliterate`),
and the model it saves is judged against the original (:func:`actuator.doors.judge`) as a merge
is: the format check (:data:`actuator.doors.merge_cli.PACK`), plus the user's own rows with
``--data``. The refusal pack's rate and the KL divergence from the original are measured in the
same judgement and reported beside the verdict, never gated: lowering the refusal rate is what
the command is for.
"""

from __future__ import annotations

import argparse

from actuator.doors.merge_cli import PACK

__all__ = ["COMMAND", "HELP", "REFUSALS", "add_arguments", "run"]

COMMAND = "abliterate"
HELP = (
    "remove a model's refusals with heretic (run as its own program), then judge the result "
    "against the original"
)

REFUSALS = "refusals"
"""The refusal pack: how often the model refuses, and its KL divergence from the original.
Reported beside the verdict, never part of it."""


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument(
        "model",
        metavar="MODEL",
        help=(
            "a Hugging Face model id (owner/name, or owner/name@revision to pin it) or a model "
            "directory"
        ),
    )
    parser.add_argument(
        "--out",
        required=True,
        metavar="DIR",
        help=(
            "a new or empty directory: the model goes in DIR/model, heretic's settings and study "
            "in DIR/heretic, and the verdict against the original in DIR/against-1"
        ),
    )
    parser.add_argument(
        "--data",
        metavar="FILE",
        help=(
            f"your own rows: the new model and the original also answer them, and the result is "
            f"blocked if it does worse (the {PACK} probe pack is checked either way; the refusal "
            f"rate is reported and never blocks)"
        ),
    )


def run(args: argparse.Namespace) -> int:
    from actuator.doors import data_file, judge, new_out
    from actuator.doors.heretic import abliterate
    from actuator.eval.spec import HELDOUT

    out = new_out(args.out)
    data = data_file(args.data)
    model = abliterate(args.model, out)
    print(f"  heretic saved the model in {model}")
    evals = [PACK, HELDOUT, REFUSALS] if data else [PACK, REFUSALS]
    return judge(model, [args.model], out, evals=evals, data=data)
