"""The ``search`` command, in the CLI's registration shape.

``COMMAND``/``HELP``/``add_arguments``/``run`` are what ``actuator/cli/_main.py``
registers. ``run`` raises :class:`~actuator.errors.ActuatorRefusal` for the
caller's refusal handling (exit 2), like every other command handler; a written
search maps to the exit contract in :func:`exit_code`. The exit constants and
the CLI's integrity sentence are imported inside the functions so that ``_main``
can import this module at its top level without a cycle.
"""

from __future__ import annotations

import argparse
import os
import sys
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.search.document import explain_search_dir

__all__ = ["COMMAND", "HELP", "add_arguments", "exit_code", "explain", "run"]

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
    """0 qualified · 2 not qualified, failed or integrity mismatch · 4 indeterminate."""
    from actuator.cli._main import EXIT_BLOCKED, EXIT_INDETERMINATE, EXIT_OK

    if document.get("integrity_problems"):
        return EXIT_BLOCKED
    if document.get("status") == "qualified":
        return EXIT_OK
    if document.get("status") == "indeterminate":
        return EXIT_INDETERMINATE
    return EXIT_BLOCKED


def explain(out_dir: str | Path) -> int:
    """Render a search directory (verified) and return its exit code."""
    from actuator.cli._main import _integrity_refusal

    lines, document = explain_search_dir(out_dir)
    for line in lines:
        print(line)
    if document.get("integrity_problems"):
        print(_integrity_refusal("the search", "the MISMATCH lines above"), file=sys.stderr)
    return exit_code(document)


def run(args: argparse.Namespace) -> int:
    world_size = int(os.environ.get("WORLD_SIZE", "1"))
    if world_size > 1:
        # Each trial is a child `actuator run` that inherits this environment: under a
        # launcher every process's trials would join one another's into one multi-process
        # run, and the trial on rank 1 would write no receipt into its own directory.
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"WORLD_SIZE={world_size}: `actuator search` is one process, and its trials "
            f"are one-process runs. Run the search as one process; a recipe trains on several "
            f"GPUs with `actuator run RECIPE --gpus N`. Nothing was run."
        )
    from actuator.cli.launch import stops_on_sigterm
    from actuator.search.driver import run_search

    # A SIGTERM (the Job API's cancel, sent to this process's group only) is raised here, so the
    # driver's `finally` stops the current trial's own process group before this process ends.
    with stops_on_sigterm():
        run_search(args.spec, args.out)
    return explain(args.out)
