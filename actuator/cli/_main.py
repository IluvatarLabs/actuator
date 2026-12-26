"""``actuator`` CLI entry point: parse, dispatch, and render refusals or crashes cleanly."""

from __future__ import annotations

import gc
import logging
import os
import signal
import sys
import traceback
from typing import Any

from actuator.audit.report import verify_pipeline_receipt as verify_pipeline_receipt
from actuator.cli._render import render_refusal
from actuator.cli.commands import (
    EXIT_BLOCKED as EXIT_BLOCKED,
    EXIT_CRASH,
    EXIT_INDETERMINATE as EXIT_INDETERMINATE,
    EXIT_OK as EXIT_OK,
    EXIT_REFUSED,
    record_refusal,
    runs,
)
from actuator.cli.commands.doctor import (
    PROCESSOR_NOTE as PROCESSOR_NOTE,
    _doctor as _doctor,
    _doctor_models as _doctor_models,
    _doctor_plain as _doctor_plain,
    processor_note,
)
from actuator.cli.commands.explain import _integrity_refusal as _integrity_refusal
from actuator.cli.commands.parser import PRIMARY_COMMANDS, build_parser as build_parser
from actuator.cli.commands.runs import (
    is_pipeline_run_dir,
    pipeline_resume_point as pipeline_resume_point,
    resume_point as resume_point,
)
from actuator.cli.commands.train import run_train
from actuator.cli.live import reader_gone
from actuator.errors import ActuatorRefusal, own_refusal_file, plain_error
from actuator.recipes.pipeline import write_run_refused
from actuator.runtime import launch

_train = run_train
_processor_note = processor_note
_is_pipeline_run_dir = is_pipeline_run_dir

_QUIET = ("train", "run", "resume", "export", "chat")
_RUNS = ("train", "run", "resume")


def main(argv: list[str] | None = None) -> int:
    try:
        try:
            code = _command(argv)
        finally:
            for stream in (sys.stdout, sys.stderr):
                if stream is not None and not stream.closed:
                    stream.flush()
        if launch.inside_launch():
            gc.collect()
        return code
    except BrokenPipeError:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGPIPE)
        return 128 + signal.SIGPIPE


def _refused(args: Any, exc: BaseException, message: str) -> int:
    record_refusal(exc)
    if args.command in _RUNS and not launch.inside_launch():
        write_run_refused(args.claimed, message)
        runs.kept_after_out_of_memory(args, exc)
    return EXIT_REFUSED


def _command(argv: list[str] | None) -> int:
    os.environ.setdefault("DO_NOT_TRACK", "1")
    if not launch.inside_launch():
        own_refusal_file()
    parser = build_parser()
    try:
        args, extras = parser.parse_known_args(argv)
        if extras and not getattr(args, "_missing_stub", False):
            parser.parse_args(argv)
    except SystemExit as exc:
        return exc.code if isinstance(exc.code, int) else EXIT_REFUSED
    if args.command is None:
        parser.print_usage(sys.stderr)
        needed = ActuatorRefusal(f"a command is required ({', '.join(PRIMARY_COMMANDS)}, ...)")
        print(f"error: {needed}", file=sys.stderr)
        record_refusal(needed)
        return EXIT_REFUSED
    args.argv = list(sys.argv[1:] if argv is None else argv)
    args.claimed = None
    args.created = None
    verbose = bool(getattr(args, "verbose", False))
    if args.command in _QUIET and not verbose and not launch.inside_launch():
        if not sys.warnoptions:
            logging.captureWarnings(True)
        logging.disable(logging.CRITICAL)
    else:
        logging.basicConfig(
            level=logging.INFO if verbose else logging.WARNING,
            format="%(levelname)s %(name)s: %(message)s",
        )
    try:
        try:
            code = args._handler(args)
        except ActuatorRefusal as exc:
            print("\n".join(render_refusal(exc, verbose=verbose)), file=sys.stderr)
            return _refused(args, exc, str(exc))
        except Exception as exc:
            if isinstance(exc, BrokenPipeError) and reader_gone(1, 2):
                raise
            plain = plain_error(exc)
            if plain is None or verbose:
                traceback.print_exc()
            if plain is not None:
                print(f"error: {plain}", file=sys.stderr)
                return _refused(args, exc, plain)
            print(
                "actuator: INTERNAL ERROR. This is a defect in Actuator, not a refusal, and this "
                "run's verdict is UNKNOWN. Do not read the exit code as a verdict about your recipe.",
                file=sys.stderr,
            )
            return EXIT_CRASH
        if code == EXIT_REFUSED and args.command in _RUNS and not launch.inside_launch():
            runs.kept_after_out_of_memory(args, None)
        return code
    except KeyboardInterrupt:
        if args.command not in _RUNS:
            raise
        if getattr(args, "dry_run", False):
            return 128 + signal.SIGINT
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        if not launch.inside_launch():
            print("\n".join(runs.stopped_account(args)))
        sys.stdout.flush()
        sys.stderr.flush()
        signal.signal(signal.SIGINT, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGINT)
        return 128 + signal.SIGINT
