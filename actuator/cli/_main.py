"""Argument parsing and top-level dispatch for ``actuator``. Stdlib argparse only."""

from __future__ import annotations

import gc
import logging
import os
import select
import signal
import sys
import traceback

from actuator.cli import agent_docs as agent_docs_cli
from actuator.cli import artifact as artifact_cli
from actuator.cli import chat as chat_cli
from actuator.cli import company_brain_cli, corpus_cli, diff_cli, steer_cli
from actuator.cli import compress as compress_cli
from actuator.cli._render import render_refusal
from actuator.cli.commands.doctor import (
    _doctor as _doctor,
    _doctor_models as _doctor_models,
    _doctor_plain as _doctor_plain,
    cmd_doctor as _cmd_doctor,
)
from actuator.cli.commands.explain import (
    _integrity_refusal as _integrity_refusal,
    _render_pipeline_plain as _render_pipeline_plain,
    cmd_explain as _cmd_explain,
    comparison_line as comparison_line,
    pipeline_verdicts as pipeline_verdicts,
    verdict_item as verdict_item,
    verify_pipeline_receipt as verify_pipeline_receipt,
)
from actuator.cli.commands.parser import (
    COMMANDS,
    DEFAULT_EVAL_MODE as DEFAULT_EVAL_MODE,
    DEFAULT_EXPORT_MODE as DEFAULT_EXPORT_MODE,
    EVAL_MODES as EVAL_MODES,
    EXIT_BLOCKED,
    EXIT_CRASH,
    EXIT_INDETERMINATE,
    EXIT_OK,
    EXIT_REFUSED,
    EXPORT_MODES as EXPORT_MODES,
    MORE_COMMANDS,
    PRIMARY_COMMANDS,
    build_parser,
    mcp_cli as mcp_cli,
    parse_control_flags as parse_control_flags,
    preprocess_canary_argv as preprocess_canary_argv,
    proxy_cli_mod,
    record_refusal as _record,
    resolve_eval_flags as resolve_eval_flags,
    search_cli_mod,
    serve_cli as serve_cli,
)
from actuator.cli.commands import run as _run_cmd
from actuator.cli.commands import train as _train_cmd
from actuator.cli.commands import validate as _validate_cmd
from actuator.cli.commands.run import (
    MAC_PROCESSOR_NOTE as MAC_PROCESSOR_NOTE,
    PROCESSOR_NOTE as PROCESSOR_NOTE,
    cmd_resume as _cmd_resume,
    cmd_run as _cmd_run,
    cmd_stop as _cmd_stop,
    end_by_ctrl_c as _end_by_ctrl_c,
    kept_after_out_of_memory as _kept_after_out_of_memory,
    pipeline_resume_point as pipeline_resume_point,
    resume_point as resume_point,
    stopped_account as _stopped,
)
from actuator.cli.commands.train import (
    cmd_train as _cmd_train,
)
from actuator.cli.commands.validate import (
    cmd_env as _cmd_env,
    cmd_eval as _cmd_eval,
    cmd_kernel_opt as _cmd_kernel_opt,
    cmd_recipes as _cmd_recipes,
    cmd_validate as _cmd_validate,
)
from actuator.data import cli as data_cli
from actuator.doors import abliterate_cli, convert_cli, merge_cli
from actuator.errors import ActuatorRefusal, own_refusal_file, plain_error

_apply_pipeline_reflection_overrides = _run_cmd.apply_pipeline_reflection_overrides
_is_pipeline_run_dir = _run_cmd.is_pipeline_run_dir
_processor_note = _run_cmd.processor_note
_train = _train_cmd.run_train
_fetch_catalog_text = _validate_cmd.fetch_catalog_text

__all__ = [
    "COMMANDS",
    "EXIT_BLOCKED",
    "EXIT_CRASH",
    "EXIT_INDETERMINATE",
    "EXIT_OK",
    "EXIT_REFUSED",
    "MORE_COMMANDS",
    "PRIMARY_COMMANDS",
    "build_parser",
    "main",
]

_QUIET = ("train", "run", "resume", "export", chat_cli.COMMAND)
_STOPPED_BY_CTRL_C = ("train", "run", "resume")


def _reader_gone(*fds: int) -> bool:
    poller = select.poll()
    for fd in fds:
        try:
            os.write(fd, b"")
        except BrokenPipeError:
            return True
        except OSError:
            pass
        poller.register(fd, 0)
    return any(events & select.POLLERR for _, events in poller.poll(0))


def main(argv: list[str] | None = None) -> int:
    """Entry point. Returns a process exit code; never raises for anticipated user error."""
    try:
        try:
            code = _command(argv)
        finally:
            for stream in (sys.stdout, sys.stderr):
                if stream is not None and not getattr(stream, "closed", False):
                    stream.flush()
        from actuator.cli import launch

        if launch.inside_launch():
            gc.collect()
        return code
    except BrokenPipeError:
        signal.signal(signal.SIGPIPE, signal.SIG_DFL)
        os.kill(os.getpid(), signal.SIGPIPE)
        return 128 + signal.SIGPIPE


def _command(argv: list[str] | None) -> int:
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from actuator.cli import launch

    if not launch.inside_launch():
        own_refusal_file()
    parser = build_parser()
    try:
        args, extras = parser.parse_known_args(argv)
        if extras and not getattr(args, "_missing_stub", False):
            parser.parse_args(argv)
    except SystemExit as exc:
        return int(exc.code) if isinstance(exc.code, int) else EXIT_REFUSED
    if args.command is None:
        parser.print_usage(sys.stderr)
        required = f"a command is required ({', '.join(name for name, _ in PRIMARY_COMMANDS)}, ...)"
        print(f"error: {required}", file=sys.stderr)
        _record(ActuatorRefusal(required))
        return EXIT_REFUSED

    args.argv = list(sys.argv[1:] if argv is None else argv)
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

    handlers = {
        "ui": serve_cli.run,
        "train": _cmd_train,
        "run": _cmd_run,
        chat_cli.COMMAND: chat_cli.run,
        "export": artifact_cli.export,
        "eval": _cmd_eval,
        "push": artifact_cli.push,
        merge_cli.COMMAND: merge_cli.run,
        "recipes": _cmd_recipes,
        "doctor": _cmd_doctor,
        convert_cli.COMMAND: convert_cli.run,
        abliterate_cli.COMMAND: abliterate_cli.run,
        steer_cli.COMMAND: steer_cli.run,
        diff_cli.COMMAND: diff_cli.run,
        compress_cli.COMMAND: compress_cli.run,
        company_brain_cli.COMMAND: company_brain_cli.run,
        corpus_cli.COMMAND: corpus_cli.run,
        "data": data_cli.run,
        "proxy": lambda a: proxy_cli_mod().run(a),
        "env": _cmd_env,
        "kernel-opt": _cmd_kernel_opt,
        "serve": serve_cli.run,
        mcp_cli.COMMAND: mcp_cli.run,
        "stop": _cmd_stop,
        "resume": _cmd_resume,
        "explain": _cmd_explain,
        agent_docs_cli.COMMAND: agent_docs_cli.run,
        "validate": _cmd_validate,
        "search": lambda a: search_cli_mod().run(a),
    }
    try:
        try:
            code = handlers[args.command](args)
        except ActuatorRefusal as exc:
            for line in render_refusal(exc, verbose=verbose):
                print(line, file=sys.stderr)
            _record(exc)
            if args.command in _STOPPED_BY_CTRL_C and not launch.inside_launch():
                from actuator.recipes.pipeline import write_run_refused

                write_run_refused(getattr(args, "claimed", None), str(exc))
            _kept_after_out_of_memory(args, exc, stopped_cmds=_STOPPED_BY_CTRL_C)
            return EXIT_REFUSED
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            if isinstance(exc, BrokenPipeError) and _reader_gone(1, 2):
                raise
            plain = plain_error(exc)
            if plain is not None:
                if verbose:
                    traceback.print_exc()
                print(f"error: {plain}", file=sys.stderr)
                _record(exc)
                if args.command in _STOPPED_BY_CTRL_C and not launch.inside_launch():
                    from actuator.recipes.pipeline import write_run_refused

                    write_run_refused(getattr(args, "claimed", None), plain)
                _kept_after_out_of_memory(args, exc, stopped_cmds=_STOPPED_BY_CTRL_C)
                return EXIT_REFUSED
            traceback.print_exc()
            print(
                (
                    "actuator: INTERNAL ERROR. This is a defect in Actuator, not a refusal, "
                    "and this run's verdict is UNKNOWN. Do not read the exit code as a "
                    "verdict about your recipe."
                ),
                file=sys.stderr,
            )
            return EXIT_CRASH

        if not isinstance(code, int):
            print(
                f"actuator: INTERNAL ERROR — {args.command} returned {code!r}, not an exit code.",
                file=sys.stderr,
            )
            return EXIT_CRASH
        if code == EXIT_REFUSED:
            _kept_after_out_of_memory(args, None, stopped_cmds=_STOPPED_BY_CTRL_C)
        return code
    except KeyboardInterrupt:
        if args.command not in _STOPPED_BY_CTRL_C:
            raise
        if getattr(args, "dry_run", False):
            return 128 + signal.SIGINT
        while True:
            try:
                signal.signal(signal.SIGINT, signal.SIG_IGN)
                break
            except KeyboardInterrupt:
                continue
        if not launch.inside_launch():
            for line in _stopped(args):
                print(line)
        return _end_by_ctrl_c()
