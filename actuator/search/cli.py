"""The ``search`` CLI command registration."""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.runtime._process import stops_on_sigterm
from actuator.search.document import explain_search_dir

COMMAND = "search"
HELP = (
    "search a recipe's declared space; choose a model on development items and "
    "report it on unseen items"
)


def add_arguments(parser: argparse.ArgumentParser) -> None:
    parser.add_argument("spec", help="a search spec (YAML): base recipe, space, objective, budget")
    parser.add_argument(
        "--out", required=True, help="a new directory for the trial runs and search.json"
    )


def exit_code(document: Mapping[str, Any]) -> int:
    from actuator.cli._main import EXIT_BLOCKED, EXIT_INDETERMINATE, EXIT_OK

    if document.get("integrity_problems"):
        return EXIT_BLOCKED
    if document.get("status") == "qualified":
        return EXIT_OK
    return EXIT_INDETERMINATE if document.get("status") == "indeterminate" else EXIT_BLOCKED


def explain(out_dir: str | Path) -> int:
    from actuator.cli._main import _integrity_refusal

    lines, document = explain_search_dir(out_dir)
    print("\n".join(lines))
    if document.get("integrity_problems"):
        print(_integrity_refusal("the search", "the MISMATCH lines above"), file=sys.stderr)
    return exit_code(document)


def run(args: argparse.Namespace) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        raise ActuatorRefusal(
            f"WORLD_SIZE={world_size}: `actuator search` is one process; run multi-GPU recipes "
            "with `actuator run RECIPE --gpus N`. Nothing was run."
        )
    from actuator.search.driver import run_search

    with stops_on_sigterm():
        run_search(args.spec, args.out)
    return explain(args.out)
