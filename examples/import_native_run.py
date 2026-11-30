"""Pin a completed native run into an Actuator workflow without rerunning it.

The host keeps ownership of training, checkpoints, exports, and evaluation. This
helper only inspects operator-supplied local paths and writes the existing strict
native result and workflow documents. The generated workflow has no evaluator,
so running it admits the evidence with an indeterminate qualification outcome.

The implementation lives in the installed package: ``actuator import-native-run``
is the front door, ``actuator.recipes.intake`` the shared function, and this
script is a thin caller of that function that prints its result as JSON.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from actuator.errors import ActuatorRefusal
from actuator.recipes.intake import (
    ARTIFACT_KINDS,
    INTAKE_VERIFICATION_BUDGET_SECONDS,
    import_native_run,
)


def _build_parser() -> argparse.ArgumentParser:
    # The same options as the installed CLI's `import-native-run` subcommand
    # (actuator/cli/_main.py). No test compares the two, so a flag added to one
    # must be added to the other by hand.
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--host", required=True, help="Native host or environment name")
    parser.add_argument("--input-model", required=True, type=Path)
    parser.add_argument("--input-tokenizer", required=True, type=Path)
    parser.add_argument("--artifact", required=True, type=Path)
    parser.add_argument("--artifact-kind", required=True, choices=ARTIFACT_KINDS)
    parser.add_argument("--tokenizer", required=True, type=Path)
    parser.add_argument("--config", action="append", default=[], type=Path)
    parser.add_argument("--data", action="append", default=[], type=Path)
    parser.add_argument("--evidence", action="append", required=True, type=Path)
    parser.add_argument("--output", required=True, type=Path)
    parser.add_argument("--reason", required=True)
    parser.add_argument(
        "--budget-seconds",
        default=INTAKE_VERIFICATION_BUDGET_SECONDS,
        type=float,
        help="Wall-clock limit for identity verification only (default: 86400)",
    )
    return parser


def main() -> None:
    args = _build_parser().parse_args()
    try:
        written = import_native_run(
            host=args.host,
            input_model=args.input_model,
            input_tokenizer=args.input_tokenizer,
            artifact=args.artifact,
            artifact_kind=args.artifact_kind,
            tokenizer=args.tokenizer,
            config=tuple(args.config),
            data=tuple(args.data),
            evidence=tuple(args.evidence),
            output=args.output,
            reason=args.reason,
            budget_seconds=args.budget_seconds,
        )
    except ActuatorRefusal as exc:
        argparse.ArgumentParser(description=__doc__).error(str(exc))
    print(json.dumps(written))


if __name__ == "__main__":
    main()
