"""Argument parsing and dispatch for ``actuator``. Stdlib argparse — zero CLI framework deps.

Organizes ``actuator --help`` into 10 primary verbs up front (``ui``, ``train``, ``run``,
``chat``, ``export``, ``eval``, ``push``, ``merge``, ``recipes``, ``doctor``) and a clean
``More commands`` group for secondary utilities (``abliterate``, ``data``, ``serve``,
``stop``, ``resume``, ``explain``, ``agent-docs``, ``validate``, ``search``, ``watch``).
"""

from __future__ import annotations

import argparse
import contextlib
import difflib
import gc
import importlib.util
import inspect
import json
import logging
import math
import os
import re
import select
import shlex
import shutil
import signal
import sys
import tempfile
import time
import traceback
from collections.abc import Mapping, Sequence
from importlib import resources
from pathlib import Path
from typing import Any, NoReturn

from actuator.cli import agent_docs as agent_docs_cli
from actuator.cli import artifact as artifact_cli
from actuator.cli import chat as chat_cli
from actuator.cli._render import (
    explain_plain,
    labelled,
    render_account,
    render_plan,
    render_refusal,
    render_validation,
)
from actuator.data import cli as data_cli
from actuator.data import rows
from actuator.doors import abliterate_cli, merge_cli
from actuator.errors import (
    ActuatorRefusal,
    own_refusal_file,
    plain_error,
    refusal_record,
    relay_refusal,
    write_refusal,
)
from actuator.server import cli as serve_cli


def _load_optional_cli(module_name: str, command: str, help_text: str) -> Any:
    """Import a subpackage CLI module, degrading gracefully if a sibling lane is unmerged."""
    import importlib

    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        err = str(exc)

        def _add_arguments(parser: argparse.ArgumentParser) -> None:
            parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)

        def _run(_args: argparse.Namespace) -> int:
            raise ActuatorRefusal(f"`actuator {command}` is unavailable: {err}")

        return argparse.Namespace(
            COMMAND=command,
            HELP=help_text,
            add_arguments=_add_arguments,
            run=_run,
            exit_code=lambda _doc: EXIT_OK,
        )


def _eval_cli() -> Any:
    return _load_optional_cli(
        "actuator.eval.cli",
        "eval",
        "score a saved model, or judge it against another, the way a run judges its own",
    )


def _search_cli() -> Any:
    return _load_optional_cli(
        "actuator.search.cli",
        "search",
        "search training hyperparameters with Optuna and report the best candidate",
    )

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

EXIT_OK = 0
"""The command succeeded (with ``--strict-gate``, the Verdict passed)."""

EXIT_REFUSED = 2
"""Anticipated refusal: invalid inputs/recipe, or failed evidence integrity check."""

EXIT_BLOCKED = 2
"""Completed work whose Verdict blocked export (``--strict-gate``) or search failed."""

EXIT_CRASH = 3
"""Internal error: traceback printed; run verdict is unknown."""

EXIT_INDETERMINATE = 4
"""Completed search whose verdict is indeterminate."""

EVAL_MODES = ("fast", "strict", "none")
EXPORT_MODES = ("adapter", "merged")
DEFAULT_EVAL_MODE = "fast"
DEFAULT_EXPORT_MODE = "adapter"
_EXAMPLE_PREFIX = "example:"
_RECIPE_FILENAME = "recipe.yaml"
_DEFAULT_GOALS = ("auto", "sft", "dpo", "orpo", "kto", "grpo", "distill", "reward")
_DEFAULT_PRESETS = ("fast", "balanced", "best", "low-memory")
_DEFAULT_PRESET_MODES = ("fast", "balanced", "best")
_DEFAULT_PRESET_ABOUT = {
    "fast": "quick 20-step sanity check",
    "balanced": "default coherent training recipe",
    "best": "multi-epoch training with best-checkpoint selection",
    "low-memory": "4-bit NF4 QLoRA + paged 8-bit AdamW for smaller GPUs",
}

_FILES = f"{', '.join(rows.SUFFIXES[:-1])} or {rows.SUFFIXES[-1]}"

PRIMARY_COMMANDS: tuple[tuple[str, str], ...] = (
    ("ui", "open the web UI in your browser"),
    ("train", "auto-fit hardware, train a model on your data, and compute its Verdict"),
    ("run", "execute a YAML recipe end-to-end (--dry-run for read-only preview)"),
    (chat_cli.COMMAND, chat_cli.HELP),
    (
        "export",
        "export a trained model: GGUF/Ollama, vLLM, MLX, torchao, or LoRA adapter",
    ),
    (
        "eval",
        "score a saved model, or judge it against another, the way a run judges its own",
    ),
    ("push", "upload a trained model and model card to Hugging Face Hub (private by default)"),
    (merge_cli.COMMAND, merge_cli.HELP),
    ("recipes", "browse presets and list or fetch production YAML recipes from the catalog"),
    ("doctor", "inspect GPUs, VRAM, installed extras, and which models fit this machine"),
)
"""The 10 primary CLI verbs shown up front in ``actuator --help``."""

MORE_COMMANDS: tuple[tuple[str, str], ...] = (
    (abliterate_cli.COMMAND, abliterate_cli.HELP),
    (data_cli.COMMAND, data_cli.HELP),
    (serve_cli.COMMAND, serve_cli.HELP),
    ("stop", "ask a running job to stop after the current step, keep its model, and judge it"),
    ("resume", "continue training from a run's latest rolling checkpoint"),
    ("explain", "verify and print the Verdict and receipt of a run (--plain/--md/--json)"),
    (agent_docs_cli.COMMAND, agent_docs_cli.HELP),
    ("validate", "validate a YAML recipe without loading models or using a GPU"),
    ("search", "search training hyperparameters with Optuna and report the best candidate"),
    ("watch", "follow a run's live event log"),
)
"""Secondary and utility commands shown under ``More commands`` in ``actuator --help``."""

COMMANDS: tuple[tuple[str, str], ...] = (*PRIMARY_COMMANDS, *MORE_COMMANDS)
_PRIMARY_NAMES = frozenset(name for name, _ in PRIMARY_COMMANDS)
_MORE_NAMES = frozenset(name for name, _ in MORE_COMMANDS)


def _load_named() -> Any:
    """Import ``actuator.recipes.named`` lazily (graceful fallback if unavailable)."""
    try:
        from actuator.recipes import named

        return named
    except (ImportError, ModuleNotFoundError):
        return None


def _load_train_constants() -> tuple[tuple[str, ...], str]:
    try:
        from actuator.recipes.train import EXAMPLE, GOALS

        return tuple(GOALS), str(EXAMPLE)
    except (ImportError, ModuleNotFoundError):
        return _DEFAULT_GOALS, _EXAMPLE_PREFIX


class _GroupedHelpFormatter(argparse.HelpFormatter):
    """Formats top-level ``actuator --help`` into ``Primary commands`` and ``More commands``."""

    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction):
            choices = list(action._get_subactions())
            primary = [c for c in choices if c.dest in _PRIMARY_NAMES]
            more = [c for c in choices if c.dest in _MORE_NAMES]
            if primary and more:
                lines: list[str] = []
                for subaction in primary:
                    lines.append(super()._format_action(subaction))
                lines.append("\nMore commands:\n")
                for subaction in more:
                    lines.append(super()._format_action(subaction))
                return "".join(lines)
        return super()._format_action(action)


class _Parser(argparse.ArgumentParser):
    """argparse subclass that records usage refusals alongside every other exit-2 refusal."""

    def error(self, message: str) -> NoReturn:
        _record(ActuatorRefusal(f"{self.prog}: error: {message}"))
        super().error(message)


def _add_v2_execution_flags(parser: argparse.ArgumentParser, *, is_train: bool) -> None:
    """Add crisp v2 evaluation, export, overwrite, and ML-native control flags."""
    eval_group = parser.add_argument_group("evaluation & export")
    eval_group.add_argument(
        "--eval",
        dest="eval",
        default=DEFAULT_EVAL_MODE if is_train else None,
        metavar="{fast,strict,none}",
        help=(
            "evaluation mode: fast (default: 1-process in-memory adapter-toggled scoring + "
            "greedy EOS/loop check), strict (fresh-process verification of serialized export "
            "bytes), none (skip eval, train on 100%% of rows), or judge:<model> (blind A/B "
            "pairwise LLM judge)"
            + ("; train also accepts heldout, lm-eval:<task>, or a probe pack" if is_train else "")
        ),
    )
    eval_group.add_argument(
        "--no-eval",
        action="store_true",
        help="alias for --eval none: train on 100%% of rows and skip evaluation",
    )
    eval_group.add_argument(
        "--verify-export",
        action="store_true",
        help="alias for --eval strict: verify serialized export bytes in a fresh process",
    )
    eval_group.add_argument(
        "--strict-gate",
        action="store_true",
        help=(
            "block export and exit 2 on significant regression or generation warning "
            "(default: advisory — always saves the model and prints the Verdict)"
        ),
    )
    eval_group.add_argument(
        "--export",
        dest="export_mode",
        choices=EXPORT_MODES,
        default=DEFAULT_EXPORT_MODE if is_train else None,
        help="artifact to write after training: adapter (default, <1s) or merged (full 16-bit)",
    )
    eval_group.add_argument(
        "--canary",
        action="store_true",
        help="run the 48-prompt general-capability forgetting canary alongside held-out eval",
    )
    eval_group.add_argument(
        "--judge",
        default=None,
        metavar="MODEL",
        help="blind position-swapped pairwise LLM judge model (e.g. openai/gpt-4o-mini)",
    )
    eval_group.add_argument(
        "--overwrite",
        action="store_true",
        help="reuse or replace an existing --out directory instead of refusing",
    )

    ctrl = parser.add_argument_group(
        "optional ML-native control (omitted when not passed; zero calibration passes)"
    )
    ctrl.add_argument(
        "--preserve-kl",
        type=float,
        default=None,
        metavar="FLOAT",
        help="live-batch KL-to-reference preservation penalty via LoRA disable_adapter()",
    )
    ctrl.add_argument(
        "--replay-mix",
        type=str,
        default=None,
        metavar="PATH:RATIO",
        help="mix a general-instruct replay dataset at RATIO (e.g. general.jsonl:0.1)",
    )
    ctrl.add_argument(
        "--adaptive-kl",
        type=float,
        default=None,
        metavar="FLOAT",
        help="multiplicative dual controller steering KL divergence toward TARGET",
    )
    ctrl.add_argument(
        "--early-stop",
        action="store_true",
        help="stop early on dev-loss plateau via TRL EarlyStoppingCallback (enables select_best, patience=3)",
    )


def _add_fallback_train_flags(parser: argparse.ArgumentParser) -> None:
    """Register core training override flags when ``recipes.named`` is unavailable."""
    group = parser.add_argument_group("training overrides")
    existing = {opt for action in parser._actions for opt in action.option_strings}
    specs: tuple[tuple[str, dict[str, Any]], ...] = (
        ("--engine", {"dest": "training.engine", "default": argparse.SUPPRESS, "choices": ("actuator", "unsloth", "trl", "mlx")}),
        ("--steps", {"dest": "budget.steps", "type": int, "default": argparse.SUPPRESS}),
        ("--epochs", {"dest": "budget.epochs", "type": float, "default": argparse.SUPPRESS}),
        ("--quant", {"dest": "quantization", "default": argparse.SUPPRESS}),
        ("--learning-rate", {"dest": "training.learning_rate", "type": float, "default": argparse.SUPPRESS}),
        ("--max-length", {"dest": "training.max_length", "type": int, "default": argparse.SUPPRESS}),
        ("--per-device-train-batch-size", {"dest": "training.per_device_train_batch_size", "type": int, "default": argparse.SUPPRESS}),
        ("--gradient-accumulation-steps", {"dest": "training.gradient_accumulation_steps", "type": int, "default": argparse.SUPPRESS}),
        ("--lora-r", {"dest": "lora.r", "type": int, "default": argparse.SUPPRESS}),
        ("--lora-alpha", {"dest": "lora.alpha", "type": int, "default": argparse.SUPPRESS}),
        ("--lora-dropout", {"dest": "lora.dropout", "type": float, "default": argparse.SUPPRESS}),
        ("--save-steps", {"dest": "training.save_steps", "type": int, "default": argparse.SUPPRESS}),
        ("--system-prompt", {"dest": "transform.system_prompt", "default": argparse.SUPPRESS}),
    )
    for flag_name, kwargs in specs:
        if flag_name not in existing:
            group.add_argument(flag_name, **kwargs)


def build_parser() -> argparse.ArgumentParser:
    goals, _ = _load_train_constants()
    named_mod = _load_named()
    presets = named_mod.available() if named_mod is not None else _DEFAULT_PRESETS
    preset_modes = named_mod.modes() if named_mod is not None else _DEFAULT_PRESET_MODES
    default_preset = named_mod.DEFAULT if named_mod is not None else "balanced"

    parser = _Parser(
        prog="actuator",
        formatter_class=_GroupedHelpFormatter,
        usage="actuator [-h] [-V] COMMAND ...",
        description=(
            "Fine-tune a language model on your own data, on your own machine, and find out "
            "whether it got better."
        ),
    )
    import actuator

    parser.add_argument(
        "-V",
        "--version",
        action="version",
        version=f"%(prog)s {actuator.__version__}",
    )
    help_of = dict(COMMANDS)
    sub = parser.add_subparsers(
        dest="command",
        title="Primary commands",
        metavar="COMMAND",
    )

    # ------------------------------------------------------------------ 10 Primary Verbs
    ui = sub.add_parser("ui", help=help_of["ui"])
    serve_cli.add_arguments(ui)
    ui.set_defaults(open=True)

    train = sub.add_parser(
        "train",
        help=help_of["train"],
        description=(
            "Auto-fit hardware, compile your data into a clean recipe.yaml, train in one "
            "process by default, and compute a Before/After Verdict. Pass --dry-run for a "
            "strictly read-only preview that writes nothing to disk."
        ),
    )
    data_help = (
        f"a local {_FILES} file, example:<name> (e.g. example:tiny-sft), a Hub dataset id, "
        f"or an RL environment (env:<name>, vf:<env>, harbor:<dataset>); pass several to mix"
    )
    train.add_argument("data", nargs="*", default=[], metavar="DATA", help=data_help)
    train.add_argument(
        "--data", dest="data_flag", action="append", default=None, metavar="DATA", help=data_help
    )
    train.add_argument(
        "--mix-weights",
        default=None,
        metavar="W1,W2,...",
        help="relative weights when mixing multiple DATA sources",
    )
    train.add_argument(
        "--dev",
        type=float,
        default=None,
        metavar="F",
        help=f"fraction of distinct rows held out for dev (default: {data_cli.SPLIT_DEFAULTS['dev']} with select_best, else 0)",
    )
    train.add_argument(
        "--unseen",
        type=float,
        default=None,
        metavar="F",
        help=f"fraction of distinct rows held out unseen for Verdict (default: {data_cli.SPLIT_DEFAULTS['unseen']})",
    )
    train.add_argument(
        "--model",
        default=None,
        help="model to train: owner/repo[@revision] or local path (default: auto-picked for hardware)",
    )
    train.add_argument(
        "--columns",
        default=None,
        metavar="SRC=DST[,SRC=DST]",
        help=f"map columns onto {', '.join(rows.TARGETS)} (e.g. question=prompt,answer=completion)",
    )
    train.add_argument(
        "--goal",
        choices=goals,
        default="auto",
        help="auto (default) detects method from data: preference -> DPO, labels -> KTO, prompts -> GRPO, else SFT",
    )
    train.add_argument(
        "--recipe",
        dest="recipes",
        action="append",
        choices=presets,
        metavar="NAME",
        help=f"named preset ({', '.join(presets)}); repeatable; {default_preset} applies by default",
    )
    lengths = train.add_mutually_exclusive_group()
    for name in presets:
        about_text = named_mod.about(name) if named_mod is not None else _DEFAULT_PRESET_ABOUT.get(name, name)
        (lengths if name in preset_modes else train).add_argument(
            f"--{name}",
            dest="recipes",
            action="append_const",
            const=name,
            help=f"--recipe {name}: {about_text}",
        )
    train.add_argument("--teacher", default=None, help="frozen teacher model (for --goal distill)")
    train.add_argument(
        "--full-finetuning",
        action="store_true",
        help="train all model weights instead of a LoRA adapter",
    )
    train.add_argument(
        "--reward",
        default=None,
        metavar="REWARD",
        help=(
            "reward for GRPO prompts: trl:accuracy_reward, format-invariants, judge:<model>, "
            "or FILE.py:FUNCTION (comma-separated, optional =WEIGHT)"
        ),
    )
    train.add_argument(
        "--out",
        default=None,
        help="output run directory (default: runs/<data>-<date>-<time>)",
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="strictly read-only preview: print runnable YAML without writing anything to disk",
    )
    train.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="with --dry-run: print structured JSON preview (recipe, settings, estimate, refusal)",
    )
    _add_v2_execution_flags(train, is_train=True)
    if named_mod is not None:
        named_mod.add_flags(train)
    else:
        _add_fallback_train_flags(train)

    run = sub.add_parser("run", help=help_of["run"], allow_abbrev=False)
    run.add_argument("recipe", help="path to a recipe YAML (or catalog recipe id)")
    run.add_argument("--out", default=None, help="override the recipe's report directory")
    run.add_argument("--dry-run", action="store_true", help="read-only validation and resolved YAML preview")
    run.add_argument(
        "--no-cache",
        action="store_true",
        help="re-measure the reference even if a cached baseline matches",
    )
    run.add_argument(
        "--live",
        action="store_true",
        help="follow the run live in this terminal, then print its Verdict",
    )
    run.add_argument(
        "--new-run-id",
        default=None,
        metavar="NAME",
        help="branch this run into <report>/NAME instead of reusing the directory",
    )
    _add_v2_execution_flags(run, is_train=False)

    chat_cli.add_arguments(sub.add_parser(chat_cli.COMMAND, help=help_of[chat_cli.COMMAND]))
    artifact_cli.add_export_arguments(sub.add_parser("export", help=help_of["export"]))
    eval_cli = _eval_cli()
    evaluate = sub.add_parser("eval", help=help_of["eval"])
    eval_cli.add_arguments(evaluate)
    artifact_cli.add_push_arguments(sub.add_parser("push", help=help_of["push"]))
    merge = sub.add_parser(merge_cli.COMMAND, help=help_of[merge_cli.COMMAND])
    merge_cli.add_arguments(merge)

    recipes = sub.add_parser("recipes", help=help_of["recipes"])
    recipes_sub = recipes.add_subparsers(dest="recipes_action", metavar="{list,fetch}")
    recipes_list = recipes_sub.add_parser("list", help="list production YAML recipes in the catalog")
    recipes_list.add_argument(
        "--category",
        default=None,
        metavar="CAT",
        help="filter by category (sft, vision, preference, rl, distill, transform)",
    )
    recipes_list.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")
    recipes_fetch = recipes_sub.add_parser("fetch", help="print or copy a catalog YAML recipe")
    recipes_fetch.add_argument("recipe_id", metavar="ID", help="catalog recipe id (e.g. sft/qwen3-4b-qlora)")
    recipes_fetch.add_argument("--out", default=None, metavar="PATH", help="write YAML to PATH instead of stdout")
    recipes_fetch.add_argument(
        "--overwrite", action="store_true", help="overwrite PATH if it already exists"
    )

    doctor = sub.add_parser("doctor", help=help_of["doctor"])
    doctor.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")

    # ------------------------------------------------------------------ More Commands
    abliterate = sub.add_parser(abliterate_cli.COMMAND, help=help_of[abliterate_cli.COMMAND])
    abliterate_cli.add_arguments(abliterate)
    data = sub.add_parser(data_cli.COMMAND, help=help_of[data_cli.COMMAND])
    data_cli.add_arguments(data)
    serve = sub.add_parser(serve_cli.COMMAND, help=help_of[serve_cli.COMMAND])
    serve_cli.add_arguments(serve)

    stop = sub.add_parser("stop", help=help_of["stop"])
    stop.add_argument("run", metavar="RUN", help="the run's directory (--out)")

    resume = sub.add_parser(
        "resume",
        help=help_of["resume"],
        allow_abbrev=False,
        description=(
            "Train on from RUN's latest rolling checkpoint (in RUN/checkpoints) into a new "
            "run directory, leaving RUN untouched."
        ),
    )
    resume.add_argument("run", metavar="RUN", help="directory of an interrupted run")
    resume.add_argument("--out", default=None, metavar="DIR", help="output directory (default: RUN-resumed)")
    resume.add_argument("--overwrite", action="store_true", help="reuse/replace existing --out directory")
    resume.add_argument("--gpus", type=int, default=None, metavar="N", help="train on N GPUs")

    explain = sub.add_parser("explain", help=help_of["explain"])
    explain.add_argument("run_dir", help="report directory written by train, run, or search")
    explain.add_argument("--json", dest="as_json", action="store_true", help="emit structured JSON brief")
    explain.add_argument("--md", dest="as_md", action="store_true", help="emit Markdown brief")
    explain.add_argument("--plain", dest="as_plain", action="store_true", help="emit plain sentences")

    agent_docs = sub.add_parser(agent_docs_cli.COMMAND, help=help_of[agent_docs_cli.COMMAND])
    agent_docs_cli.add_arguments(agent_docs)

    validate = sub.add_parser("validate", help=help_of["validate"])
    validate.add_argument("recipe", help="path to a recipe YAML")

    search_cli = _search_cli()
    search = sub.add_parser("search", help=help_of["search"])
    search_cli.add_arguments(search)

    watch = sub.add_parser("watch", help=help_of["watch"])
    watch.add_argument("report", help="a run's report directory")

    # Shared GPU / FSDP / verbosity flags
    for p in (train, run):
        p.add_argument(
            "--gpus",
            type=int,
            default=1,
            metavar="N",
            help="number of GPUs (1: single-process fast path; 2+: accelerate DDP/FSDP2)",
        )
    for p in (train, run, resume):
        p.add_argument(
            "--fsdp-offload",
            action="store_true",
            help="with --gpus >= 2: offload FSDP2 parameters to CPU RAM",
        )
    every = (
        "stage details, full report, library warnings, and per-step loss/lr/speed/memory progress"
    )
    for p, effect in (
        (train, f"print every detail instead of the short account: {every}"),
        (run, f"print every detail instead of the short account: {every}"),
        (resume, f"print every detail instead of the short account: {every}"),
        (validate, "also print the parsed recipe document"),
        (explain, "also print each evidence bundle's comparison details"),
    ):
        p.add_argument("-v", "--verbose", action="store_true", help=effect)
    return parser


def resolve_eval_flags(args: Any) -> tuple[str, str | None, str | None]:
    """Resolve ``--eval``, ``--no-eval``, ``--verify-export``, and ``--judge`` into ``(eval_mode, judge, eval_spec)``.

    Raises :class:`ActuatorRefusal` on conflicting combinations or empty ``judge:`` targets.
    """
    no_eval = bool(getattr(args, "no_eval", False))
    verify_export = bool(getattr(args, "verify_export", False))
    raw_eval = getattr(args, "eval", None)
    raw_judge = getattr(args, "judge", None)
    explicit_judge: str | None = None
    if raw_judge is not None and str(raw_judge).strip():
        explicit_judge = str(raw_judge).strip().removeprefix("judge:").strip()
        if not explicit_judge:
            raise ActuatorRefusal(
                "--judge needs a model identifier (e.g. --judge openai/gpt-4o-mini)."
            )

    if no_eval and verify_export:
        raise ActuatorRefusal(
            "--no-eval and --verify-export conflict: pick --no-eval (skip evaluation) or "
            "--verify-export (strict fresh-process export verification)."
        )

    if no_eval:
        if raw_eval not in (None, "", DEFAULT_EVAL_MODE, "none", "heldout"):
            raise ActuatorRefusal(
                f"--no-eval conflicts with --eval {raw_eval!r}: leave out one of them."
            )
        return "none", None, None

    if verify_export:
        if raw_eval not in (None, "", DEFAULT_EVAL_MODE, "strict", "heldout"):
            raise ActuatorRefusal(
                f"--verify-export conflicts with --eval {raw_eval!r}: leave out one of them."
            )
        return "strict", explicit_judge, "heldout"

    if raw_eval is None or raw_eval == "":
        return DEFAULT_EVAL_MODE, explicit_judge, "heldout"

    text = str(raw_eval).strip()
    if text in EVAL_MODES:
        return text, (None if text == "none" else explicit_judge), (None if text == "none" else "heldout")
    if text.startswith("judge:"):
        judge_model = text.removeprefix("judge:").strip()
        if not judge_model:
            raise ActuatorRefusal(
                "--eval judge:<model> needs a model identifier (e.g. --eval judge:openai/gpt-4o-mini)."
            )
        if explicit_judge is not None and explicit_judge != judge_model:
            raise ActuatorRefusal(
                f"--eval judge:{judge_model} conflicts with --judge {explicit_judge}: pass one."
            )
        return "fast", judge_model, "heldout"
    if text == "heldout":
        return "fast", explicit_judge, "heldout"
    if getattr(args, "command", None) == "run":
        raise ActuatorRefusal(
            f"--eval {text!r} is not supported by `actuator run`; use fast, strict, none, or judge:<model>."
        )
    # Probe pack or lm-eval:<task> on `train`
    return "fast", explicit_judge, text


def parse_control_flags(args: Any) -> dict[str, Any] | None:
    """Translate optional CLI ML-native control flags into a ``ControlConfig.from_dict`` dict.

    Returns ``None`` when no control flags were passed (complete omission). Note that
    ``--early-stop`` maps directly to TRL's ``training.select_best`` +
    ``training.early_stopping_patience`` rather than ``control``.
    """
    preserve_kl = getattr(args, "preserve_kl", None)
    replay_mix = getattr(args, "replay_mix", None)
    adaptive_kl = getattr(args, "adaptive_kl", None)

    if preserve_kl is None and replay_mix is None and adaptive_kl is None:
        return None

    cfg: dict[str, Any] = {"enabled": True}
    preserve: dict[str, Any] = {}

    if preserve_kl is not None:
        if not math.isfinite(preserve_kl) or preserve_kl < 0.0:
            raise ActuatorRefusal(
                f"--preserve-kl must be a finite number >= 0, got {preserve_kl!r}."
            )
        preserve["kl_coef"] = float(preserve_kl)

    if replay_mix is not None:
        raw = str(replay_mix).strip()
        if ":" not in raw:
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r} requires PATH:RATIO (e.g. general.jsonl:0.1); "
                f"provide a replay dataset file or Hub id followed by :RATIO."
            )
        replay_path, ratio_text = raw.rsplit(":", 1)
        replay_path = replay_path.strip()
        if not replay_path:
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r} needs PATH:RATIO (e.g. general.jsonl:0.1)."
            )
        try:
            ratio = float(ratio_text)
        except ValueError:
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r}: RATIO must be a number in (0, 1) (e.g. general.jsonl:0.1)."
            ) from None
        if not math.isfinite(ratio) or not (0.0 < ratio < 1.0):
            raise ActuatorRefusal(
                f"--replay-mix {replay_mix!r}: RATIO must satisfy 0 < RATIO < 1, got {ratio}."
            )
        preserve["replay_ratio"] = ratio
        preserve["replay_dataset"] = replay_path
        cfg["replay_dataset"] = replay_path

    if preserve:
        cfg["preserve"] = preserve

    if adaptive_kl is not None:
        if not math.isfinite(adaptive_kl) or adaptive_kl < 0.0:
            raise ActuatorRefusal(
                f"--adaptive-kl must be a finite number >= 0, got {adaptive_kl!r}."
            )
        init_kl = float(preserve_kl) if preserve_kl is not None and preserve_kl > 0 else 0.05
        cfg["adaptive_kl"] = {"target": float(adaptive_kl), "init_value": init_kl}

    return cfg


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


def _reader_gone(*fds: int) -> bool:
    """Whether the reader of any of ``fds`` has gone (pipe closed / peer disconnected)."""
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


def _command(argv: list[str] | None) -> int:
    os.environ.setdefault("DO_NOT_TRACK", "1")
    from actuator.cli import launch

    if not launch.inside_launch():
        own_refusal_file()
    parser = build_parser()
    try:
        args = parser.parse_args(argv)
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
        "eval": lambda a: _eval_cli().run(a),
        "push": artifact_cli.push,
        merge_cli.COMMAND: merge_cli.run,
        "recipes": _cmd_recipes,
        "doctor": _cmd_doctor,
        abliterate_cli.COMMAND: abliterate_cli.run,
        "data": data_cli.run,
        "serve": serve_cli.run,
        "stop": _cmd_stop,
        "resume": _cmd_resume,
        "explain": _cmd_explain,
        agent_docs_cli.COMMAND: agent_docs_cli.run,
        "validate": _cmd_validate,
        "search": lambda a: _search_cli().run(a),
        "watch": _cmd_watch,
    }
    try:
        try:
            code = handlers[args.command](args)
        except ActuatorRefusal as exc:
            for line in render_refusal(exc, verbose=verbose):
                print(line, file=sys.stderr)
            _record(exc)
            return EXIT_REFUSED
        except (KeyboardInterrupt, SystemExit):
            raise
        except BaseException as exc:
            if isinstance(exc, BrokenPipeError) and _reader_gone(1, 2):
                raise
            plain = plain_error(exc)
            if plain is not None:
                if getattr(args, "verbose", False):
                    traceback.print_exc()
                print(f"error: {plain}", file=sys.stderr)
                _record(exc)
                return EXIT_REFUSED
            traceback.print_exc()
            print(
                "actuator: INTERNAL ERROR. This is a defect in Actuator, not a refusal, "
                "and this run's verdict is UNKNOWN. Do not read the exit code as a "
                "verdict about your recipe.",
                file=sys.stderr,
            )
            return EXIT_CRASH

        if not isinstance(code, int):
            print(
                f"actuator: INTERNAL ERROR — {args.command} returned {code!r}, not an exit code.",
                file=sys.stderr,
            )
            return EXIT_CRASH
        return code
    except KeyboardInterrupt as exc:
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
        if not isinstance(exc, _RunStopped) and not launch.inside_launch():
            for line in _stopped(args):
                print(line)
        return _end_by_ctrl_c()


def _record(exc: BaseException) -> None:
    from actuator.cli import launch

    if not launch.inside_launch():
        write_refusal(exc)


_QUIET = ("train", "run", "resume", "export", chat_cli.COMMAND)
_STOPPED_BY_CTRL_C = ("train", "run", "resume")


class _RunStopped(KeyboardInterrupt):
    """Ctrl-C in ``run --live``, whose child already printed its status."""


def _stopped(args: Any) -> list[str]:
    """What Ctrl-C left of a run and how to resume it."""
    import yaml

    from actuator.cli import launch

    try:
        from actuator.recipes.pipeline import (
            ADAPTER_DIR,
            PHASES_FILE,
            PROGRESS_FILE,
            RUN_ARTIFACTS,
            SCORED_EXPORT,
            TRAINED_FILE,
        )
    except ImportError:
        try:
            from actuator.recipes.flows import (
                ADAPTER_DIR,
                PHASES_FILE,
                PROGRESS_FILE,
                RUN_ARTIFACTS,
                SCORED_EXPORT,
                TRAINED_FILE,
            )
        except ImportError:
            ADAPTER_DIR = "adapter"
            PHASES_FILE = "phases.jsonl"
            PROGRESS_FILE = "metrics.jsonl"
            RUN_ARTIFACTS = ("receipt.json", "audit.jsonl", "metrics.jsonl", "trained.json")
            SCORED_EXPORT = "export-native.scoring"
            TRAINED_FILE = "trained.json"

    folder = getattr(args, "claimed", None)
    if folder is None or not folder.is_dir() or not any(folder.iterdir()):
        return [
            *labelled("Stopped", ["before training began; nothing was trained"]),
            *labelled("Next", ["the same command again"]),
        ]
    if (folder / "receipt.json").is_file():
        return labelled("Next", [explain_plain(folder)])
    last: dict[str, Any] = {}
    rows_file = folder / PROGRESS_FILE
    for line in rows_file.read_text(encoding="utf-8").splitlines() if rows_file.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and isinstance(row.get("step"), int):
            last = row
    total = last.get("max_steps")
    step = f"step {last.get('step')}" + (f" of {total}" if isinstance(total, int) else "")
    checkpoint = _last_checkpoint(folder / launch.CHECKPOINTS_DIR)
    if (folder / "final-completions.json").is_file():
        what = "after training and measuring your model, before its result was written"
    elif any((folder / name).exists() for name in (TRAINED_FILE, ADAPTER_DIR, SCORED_EXPORT)):
        at = f" ({step})" if last else ""
        what = f"after training{at}, before your model was measured, so it was not judged"
    elif last or checkpoint is not None:
        reached = step if last else f"step {checkpoint.name.split('-')[-1]}"
        what = f"training after {reached}; your model was not measured or judged"
    elif _training_began(folder / PHASES_FILE):
        what = "before training's first steps were counted; no model was saved"
    else:
        what = "before training began; no model was saved"
    origin = (
        _last_checkpoint(Path(args.run) / launch.CHECKPOINTS_DIR)
        if args.command == "resume"
        else None
    )
    if checkpoint is not None:
        at = checkpoint.name.split("-")[-1]
        kept = f"{folder}, and its checkpoint at step {at}"
        if (folder / _RECIPE_FILENAME).is_file():
            then = f"actuator resume {folder}   (trains on from step {at})"
        else:
            then = f"{_resume_by_recipe(args.recipe, checkpoint.resolve())} (it trains on from step {at})"
    elif origin is not None:
        at = origin.name.split("-")[-1]
        kept = f"{folder}, with no checkpoint of its own; {args.run} keeps its checkpoint at step {at}"
        then = f"actuator resume {args.run}   (trains on from step {at})"
    else:
        written = folder / _RECIPE_FILENAME
        document = yaml.safe_load(written.read_text(encoding="utf-8")) if written.is_file() else {}
        every = ((document or {}).get("training") or {}).get("save_steps")
        if every:
            kept = f"{folder}, but no checkpoint had been saved yet (it saves one every {every} steps)"
        else:
            save = " (--save-steps N saves one every N steps)" if args.command == "train" else ""
            kept = f"{folder}, but no checkpoint to resume from{save}"
        reusable = args.command == "run" and not any(
            (folder / name).exists() for name in RUN_ARTIFACTS
        )
        then = (
            "the same command again"
            if reusable
            else "start over: the same command, with --overwrite or a new --out"
        )
    return [*labelled("Stopped", [what]), *labelled("Kept", [kept]), *labelled("Next", [then])]


def _training_began(phases: Path) -> bool:
    for line in phases.read_text(encoding="utf-8").splitlines() if phases.is_file() else ():
        try:
            row = json.loads(line)
        except ValueError:
            continue
        if isinstance(row, dict) and row.get("phase") == "train":
            return True
    return False


def _resume_by_recipe(recipe: object, checkpoint: object) -> str:
    return (
        f"in {recipe}, under training:, set resume_from_checkpoint: {checkpoint} and run it "
        f"with a new --out"
    )


def _end_by_ctrl_c() -> int:
    sys.stdout.flush()
    sys.stderr.flush()
    signal.signal(signal.SIGINT, signal.SIG_DFL)
    os.kill(os.getpid(), signal.SIGINT)
    return 128 + signal.SIGINT


# ---------------------------------------------------------------------------
# Catalog discovery (uses actuator.recipes.catalog when present, else reads index.json)
# ---------------------------------------------------------------------------


def _catalog_root() -> Path | None:
    """Locate ``recipes/catalog`` either in packaged wheel data or in the repository tree."""
    try:
        packaged = Path(str(resources.files("actuator.recipes") / "catalog_data"))
        if (packaged / "index.json").is_file():
            return packaged
    except Exception:
        pass
    repo_catalog = Path(__file__).resolve().parents[2] / "recipes" / "catalog"
    if (repo_catalog / "index.json").is_file():
        return repo_catalog
    cwd_catalog = Path.cwd() / "recipes" / "catalog"
    if (cwd_catalog / "index.json").is_file():
        return cwd_catalog
    return None


def _list_catalog_entries(category: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Return ``(entries, categories)`` from ``actuator.recipes.catalog`` or ``index.json``."""
    try:
        from actuator.recipes.catalog import list_catalog

        entries = list(list_catalog(category=category))
        cats = sorted({str(e.get("category", "")) for e in entries if e.get("category")})
        return entries, cats
    except (ImportError, ModuleNotFoundError):
        pass

    root = _catalog_root()
    if root is None:
        raise ActuatorRefusal(
            "The production recipe catalog (recipes/catalog/index.json) was not found in this installation."
        )
    data = json.loads((root / "index.json").read_text(encoding="utf-8"))
    categories = list(data.get("categories") or ())
    recipes_list = list(data.get("recipes") or ())
    if category is not None:
        wanted = category.strip().lower()
        if categories and wanted not in categories:
            raise ActuatorRefusal(
                f"Unknown catalog category {category!r}. Available categories: {', '.join(categories)}."
            )
        recipes_list = [r for r in recipes_list if str(r.get("category", "")).lower() == wanted]
    return recipes_list, categories


def _fetch_catalog_text(recipe_id: str) -> tuple[str, str]:
    """Return ``(canonical_id, yaml_text)`` for ``recipe_id``."""
    try:
        from actuator.recipes.catalog import fetch_catalog

        content = fetch_catalog(recipe_id, dest=None)
        if isinstance(content, Path):
            return recipe_id, content.read_text(encoding="utf-8")
        if isinstance(content, str):
            return recipe_id, content
    except (ImportError, ModuleNotFoundError):
        pass

    entries, _ = _list_catalog_entries(None)
    cleaned = recipe_id.strip().removesuffix(".yaml")
    match = next((e for e in entries if e.get("id") == cleaned), None)
    if match is None:
        stem_matches = [e for e in entries if str(e.get("id", "")).rsplit("/", 1)[-1] == cleaned]
        if len(stem_matches) == 1:
            match = stem_matches[0]
        elif len(stem_matches) > 1:
            ids = ", ".join(str(e["id"]) for e in stem_matches)
            raise ActuatorRefusal(
                f"Catalog id {recipe_id!r} is ambiguous; pick one of: {ids}."
            )
    if match is None:
        all_ids = [str(e.get("id", "")) for e in entries]
        close = difflib.get_close_matches(cleaned, all_ids, n=3, cutoff=0.4)
        hint = f" Did you mean: {', '.join(close)}?" if close else ""
        raise ActuatorRefusal(
            f"Unknown catalog recipe {recipe_id!r}.{hint} Run `actuator recipes list` to see all recipes."
        )

    root = _catalog_root()
    assert root is not None
    rel = str(match.get("path", "")).removeprefix("recipes/catalog/")
    yaml_path = root / rel
    if not yaml_path.is_file():
        yaml_path = root / f"{match['id']}.yaml"
    if not yaml_path.is_file():
        raise ActuatorRefusal(f"Catalog recipe file for {match['id']!r} is missing at {yaml_path}.")
    return str(match["id"]), yaml_path.read_text(encoding="utf-8")


def _cmd_recipes(args: Any) -> int:
    """``actuator recipes [list [--category CAT] | fetch ID [--out PATH]]``."""
    action = getattr(args, "recipes_action", None)
    if action == "list":
        entries, categories = _list_catalog_entries(getattr(args, "category", None))
        if getattr(args, "as_json", False):
            print(json.dumps({"count": len(entries), "categories": categories, "recipes": entries}, indent=2))
            return EXIT_OK
        cat_label = f" (category: {args.category})" if getattr(args, "category", None) else ""
        print(f"Production YAML recipes{cat_label} ({len(entries)} total):")
        if not entries:
            print("  (none)")
            return EXIT_OK
        id_w = max(len(str(e.get("id", ""))) for e in entries)
        method_w = max(len(str(e.get("method", ""))) for e in entries)
        for entry in entries:
            vram = entry.get("min_vram_gb")
            vram_s = f"{vram:>2} GB" if vram is not None else "  n/a"
            print(
                f"  {str(entry.get('id', '')):<{id_w}}  "
                f"{str(entry.get('method', '')):<{method_w}}  "
                f"{vram_s}  {entry.get('title', entry.get('model', ''))}"
            )
        print("\nFetch any recipe: actuator recipes fetch <id> [--out my-recipe.yaml]")
        return EXIT_OK

    if action == "fetch":
        canonical_id, text = _fetch_catalog_text(args.recipe_id)
        if args.out is None:
            print(text, end="" if text.endswith("\n") else "\n")
            return EXIT_OK
        out = Path(args.out)
        _write_file(out, text, overwrite=bool(getattr(args, "overwrite", False)))
        print(f"  wrote {out} ({canonical_id})")
        print(f"  next: actuator run {out} --dry-run")
        return EXIT_OK

    # Default `actuator recipes` (no subcommand): show named presets + catalog hint
    named_mod = _load_named()
    if named_mod is not None:
        names = named_mod.available()
        print(
            f"  named presets: actuator train --recipe NAME (or --NAME); "
            f"{named_mod.DEFAULT} is the default"
        )
        width = max(map(len, names))
        for name in names:
            keys = " ".join(
                f"{key}={named_mod.as_yaml(value)}" for key, value in named_mod.read(name).items()
            )
            print(f"    {name:<{width}}  {named_mod.about(name)}  [{keys}]")
    else:
        width = max(map(len, _DEFAULT_PRESETS))
        print("  named presets: actuator train --recipe NAME (or --NAME); balanced is the default")
        for name in _DEFAULT_PRESETS:
            print(f"    {name:<{width}}  {_DEFAULT_PRESET_ABOUT[name]}")
    print("  production catalog: actuator recipes list [--category sft|vision|preference|rl|distill|transform]")
    print("  fetch a recipe:     actuator recipes fetch <id> [--out recipe.yaml]")
    return EXIT_OK


def _write_file(out: Path, text: str, *, overwrite: bool = False) -> None:
    """Write ``text`` to ``out``, refusing existing files unless ``overwrite=True``."""
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        mode = "w" if overwrite else "x"
        with out.open(mode, encoding="utf-8") as stream:
            stream.write(text)
    except FileExistsError:
        raise ActuatorRefusal(
            f"--out already exists, not overwriting: {out}. Pass --overwrite to replace it, "
            f"choose another --out path, or omit --out to print to stdout."
        ) from None
    except OSError as exc:
        raise ActuatorRefusal(
            f"--out is not writable: {out}: {exc.strerror or exc}."
        ) from exc


# ---------------------------------------------------------------------------
# validate
# ---------------------------------------------------------------------------


def _cmd_validate(args: Any) -> int:
    """``actuator validate RECIPE.yaml`` — read-only recipe check without loading torch."""
    import yaml

    recipe_path = Path(args.recipe)
    if not recipe_path.is_file():
        raise ActuatorRefusal(f"{recipe_path}: no such file. Give a path to a recipe YAML.")
    raw_text = recipe_path.read_text(encoding="utf-8")
    try:
        parsed = yaml.safe_load(raw_text)
    except yaml.YAMLError as exc:
        raise ActuatorRefusal(f"{recipe_path}: invalid YAML syntax: {exc}") from None
    if not isinstance(parsed, dict):
        raise ActuatorRefusal(f"{recipe_path}: recipe YAML must be a mapping at the top level.")

    recipe: Any = None
    report: Any = None
    try:
        from actuator.recipes.schema import load_recipe

        recipe = load_recipe(recipe_path)
        try:
            from actuator.recipes.pipeline import validate_document

            _, report = validate_document(recipe)
        except ImportError:
            try:
                from actuator.recipes.flows import validate_document

                _, report = validate_document(recipe)
            except ImportError:
                report = None
    except ModuleNotFoundError:
        recipe = _namespace_recipe_from_dict(parsed, source=str(recipe_path))

    for line in render_validation(recipe, report=report):
        print(line)
    if getattr(args, "verbose", False):
        print("\n  PARSED RECIPE")
        print(yaml.safe_dump(parsed, sort_keys=False))
    ok = getattr(report, "ok", True) if report is not None else True
    return EXIT_OK if ok else EXIT_REFUSED


def _namespace_recipe_from_dict(raw: Mapping[str, Any], *, source: str) -> Any:
    """Minimal validated structural view of a recipe YAML when schema module is unavailable."""
    model = raw.get("model")
    if not isinstance(model, str) or not model.strip():
        raise ActuatorRefusal(f"{source}: missing required string key 'model'.")
    transform_raw = raw.get("transform")
    if not isinstance(transform_raw, Mapping):
        raise ActuatorRefusal(f"{source}: missing required mapping key 'transform'.")
    kind = str(transform_raw.get("kind", "sft"))
    dataset = transform_raw.get("dataset")
    environment = transform_raw.get("environment")
    if not dataset and not environment:
        raise ActuatorRefusal(f"{source}: transform must set 'dataset' or 'environment'.")
    budget_raw = dict(raw.get("budget") or {})
    training_raw = dict(raw.get("training") or {})
    eval_raw = dict(raw.get("eval") or {}) if isinstance(raw.get("eval"), Mapping) else {}
    export_raw = dict(raw.get("export") or {}) if isinstance(raw.get("export"), Mapping) else {}
    run_raw = dict(raw.get("run") or {})
    return argparse.Namespace(
        source=source,
        model=model,
        quantization=raw.get("quantization"),
        lora=raw.get("lora"),
        transform=argparse.Namespace(
            kind=kind,
            dataset=dataset,
            environment=environment,
            backend=str(transform_raw.get("backend", "trl")),
        ),
        budget=argparse.Namespace(
            steps=budget_raw.get("steps"),
            epochs=budget_raw.get("epochs"),
        ),
        trainer_settings=argparse.Namespace(
            engine=training_raw.get("engine", "actuator"),
            device=training_raw.get("device"),
            dtype=training_raw.get("dtype"),
            select_best=bool(training_raw.get("select_best", False)),
            use_vllm=bool(training_raw.get("use_vllm", False)),
            vllm_mode=training_raw.get("vllm_mode", "colocate"),
        ),
        run=argparse.Namespace(id=run_raw.get("id", "run"), seed=run_raw.get("seed", 0)),
        eval_mode=raw.get("eval_mode") or eval_raw.get("mode") or DEFAULT_EVAL_MODE,
        strict_gate=bool(raw.get("strict_gate", eval_raw.get("strict_gate", False))),
        export_mode=raw.get("export_mode") or export_raw.get("format") or DEFAULT_EXPORT_MODE,
        canary=bool(raw.get("canary", eval_raw.get("canary", False))),
        judge=raw.get("judge"),
        control=raw.get("control"),
        preserve=list(raw.get("preserve") or ()),
        report=str(raw.get("report", "runs/run")),
    )


# ---------------------------------------------------------------------------
# train (with strictly read-only --dry-run and --overwrite support)
# ---------------------------------------------------------------------------


def _cmd_train(args: Any) -> int:
    """``actuator train`` (or ``--dry-run --json`` machine preview)."""
    if not getattr(args, "as_json", False):
        return _train(args)
    if not args.dry_run:
        raise ActuatorRefusal(
            "--json goes with --dry-run: it prints the preview of a run instead of starting it. "
            "Add --dry-run, or leave out --json. Nothing was written."
        )
    preview: dict[str, Any] = dict.fromkeys(
        ("recipe", "settings", "split", "command", "out", "estimate", "refused")
    )
    try:
        with contextlib.redirect_stdout(sys.stderr):
            _train(args, preview)
    except ActuatorRefusal as exc:
        preview["refused"] = refusal_record(exc)
        _record(exc)
    except Exception as exc:
        if plain_error(exc) is None:
            raise
        preview["refused"] = refusal_record(exc)
        _record(exc)
    print(json.dumps(preview, indent=2))
    return EXIT_OK if preview["refused"] is None else EXIT_REFUSED


def _inject_v2_document_fields(
    document: dict[str, Any],
    *,
    eval_mode: str,
    strict_gate: bool,
    export_mode: str,
    canary: bool,
    judge: str | None,
    control: dict[str, Any] | None,
) -> dict[str, Any]:
    """Attach v2 evaluation, export, and optional control settings onto a compiled recipe dict."""
    doc = dict(document)
    doc["eval_mode"] = eval_mode
    doc["strict_gate"] = strict_gate
    doc["export_mode"] = export_mode
    if canary:
        doc["canary"] = True
    if judge:
        doc["judge"] = judge
    if control is not None:
        doc["control"] = control
    if eval_mode == "none":
        doc["preserve"] = []
    return doc


def _infer_goal_from_local_file(data_spec: str) -> str:
    """Best-effort local data shape detection for read-only dry-run fallback."""
    if data_spec.startswith(("env:", "vf:", "harbor:")):
        return "grpo"
    path = Path(data_spec).expanduser()
    if data_spec.startswith(_EXAMPLE_PREFIX):
        name = data_spec.removeprefix(_EXAMPLE_PREFIX)
        if "dpo" in name:
            return "dpo"
        if "kto" in name:
            return "kto"
        if "grpo" in name:
            return "grpo"
        return "sft"
    if not path.is_file():
        return "sft"
    try:
        first_row: dict[str, Any] | None = None
        if path.suffix.lower() == ".jsonl":
            for line in path.read_text(encoding="utf-8").splitlines():
                if line.strip():
                    obj = json.loads(line)
                    if isinstance(obj, dict):
                        first_row = obj
                        break
        elif path.suffix.lower() == ".json":
            obj = json.loads(path.read_text(encoding="utf-8"))
            if isinstance(obj, list) and obj and isinstance(obj[0], dict):
                first_row = obj[0]
        if first_row is not None:
            keys = set(first_row)
            if {"chosen", "rejected"} <= keys:
                return "dpo"
            if {"prompt", "completion", "label"} <= keys:
                return "kto"
            if "prompt" in keys and not ({"completion", "response", "messages", "output", "text"} & keys):
                return "grpo"
    except Exception:
        pass
    return "sft"


def _dry_run_fallback(
    args: Any,
    *,
    out: Path,
    eval_mode: str,
    strict_gate: bool,
    export_mode: str,
    canary: bool,
    judge: str | None,
    control: dict[str, Any] | None,
    preview: dict[str, Any] | None,
) -> int:
    """Strictly read-only recipe synthesis used when ``actuator.recipes.train`` is unavailable."""
    import yaml

    data_source = args.data[0]
    goal = args.goal if args.goal != "auto" else _infer_goal_from_local_file(data_source)
    presets = list(args.recipes or ())
    low_mem = "low-memory" in presets
    full = bool(getattr(args, "full_finetuning", False))
    model = args.model or "Qwen/Qwen3-4B"
    engine = getattr(args, "training.engine", "actuator")

    is_env = data_source.startswith(("env:", "vf:", "harbor:"))
    transform: dict[str, Any] = {"kind": goal}
    if is_env:
        transform["environment"] = data_source
    else:
        transform["dataset"] = data_source
    if getattr(args, "reward", None):
        transform["reward"] = args.reward
    if getattr(args, "teacher", None):
        transform["teacher_model"] = args.teacher

    budget: dict[str, Any] = {}
    if hasattr(args, "budget.steps"):
        budget["steps"] = getattr(args, "budget.steps")
    elif hasattr(args, "budget.epochs"):
        budget["epochs"] = getattr(args, "budget.epochs")
    elif "fast" in presets:
        budget["steps"] = 20
    elif "best" in presets:
        budget["epochs"] = 3
    else:
        budget["epochs"] = 1

    default_lr = 1e-5 if goal in ("dpo", "kto", "orpo") else (5e-6 if goal == "grpo" else (2e-5 if full else 2e-4))
    training: dict[str, Any] = {
        "engine": engine,
        "learning_rate": getattr(args, "training.learning_rate", default_lr),
        "lr_scheduler_type": "cosine",
        "weight_decay": 0.01,
        "max_length": getattr(args, "training.max_length", 2048),
        "per_device_train_batch_size": getattr(args, "training.per_device_train_batch_size", 2),
        "gradient_accumulation_steps": getattr(args, "training.gradient_accumulation_steps", 4),
        "save_steps": getattr(args, "training.save_steps", 100),
        "save_total_limit": 2,
    }
    if low_mem:
        training["optim"] = "paged_adamw_8bit"
        training["gradient_checkpointing"] = True

    doc: dict[str, Any] = {
        "run": {"id": out.name, "seed": 42},
        "model": model,
    }
    if low_mem and not full:
        doc["quantization"] = getattr(args, "quantization", "nf4")
    elif hasattr(args, "quantization") and not full:
        doc["quantization"] = getattr(args, "quantization")
    if not full:
        doc["lora"] = {
            "r": getattr(args, "lora.r", 16),
            "alpha": getattr(args, "lora.alpha", 16),
            "dropout": getattr(args, "lora.dropout", 0.0),
            "targets": "all-linear",
        }
    doc["transform"] = transform
    doc["budget"] = budget
    doc["training"] = training
    doc = _inject_v2_document_fields(
        doc,
        eval_mode=eval_mode,
        strict_gate=strict_gate,
        export_mode=export_mode,
        canary=canary,
        judge=judge,
        control=control,
    )
    doc["report"] = str(out)
    text = yaml.safe_dump(doc, sort_keys=False)
    if preview is not None:
        preview.update(
            recipe=text,
            settings=[],
            split=None,
            command=shlex.join(["actuator", "run", str(out / _RECIPE_FILENAME), "--out", str(out)]),
            out=str(out),
            estimate=None,
        )
        return EXIT_OK
    print(text, end="")
    print("# Dry run (read-only): nothing was written to disk. Save as recipe.yaml and run: actuator run recipe.yaml")
    return EXIT_OK


def _train(args: Any, preview: dict[str, Any] | None = None) -> int:
    """Compile and run ``actuator train`` (strictly read-only when ``--dry-run`` is set)."""
    from actuator.cli import launch

    given, flagged = list(args.data or []), list(args.data_flag or [])
    if given and flagged and given != flagged:
        raise ActuatorRefusal(
            f"The data was given twice, as {' '.join(given)} and as --data "
            f"{' --data '.join(flagged)}; give it one way. Nothing was written."
        )
    args.data = given or flagged
    if not args.data:
        raise ActuatorRefusal(
            f"Name the data to train on: actuator train DATA, where DATA is a {_FILES} file, "
            f"example:tiny-sft, a Hub dataset id, or an RL environment (env:/vf:/harbor:). "
            f"Nothing was written."
        )

    eval_mode, judge, eval_spec = resolve_eval_flags(args)
    strict_gate = bool(getattr(args, "strict_gate", False))
    export_mode = getattr(args, "export_mode", None) or DEFAULT_EXPORT_MODE
    canary = bool(getattr(args, "canary", False))
    overwrite = bool(getattr(args, "overwrite", False))
    control = getattr(args, "control", None) or parse_control_flags(args)

    # Keep resolved fields on args for downstream pipeline & launch
    args.eval_mode = eval_mode
    args.judge = judge
    args.export_mode = export_mode
    args.control = control
    args.eval = eval_spec or "heldout"

    chosen_out = args.out is None
    out = _default_out(args.data[0]) if chosen_out else Path(args.out)

    # Check overwrite policy only when actually writing (never mutate disk on --dry-run!)
    if not args.dry_run and not chosen_out and out.exists():
        if not out.is_dir():
            raise ActuatorRefusal(
                f"--out {out} exists and is a file, not a directory. Pass a directory path. "
                f"Nothing was written."
            )
        if any(out.iterdir()) and not overwrite:
            raise ActuatorRefusal(
                f"--out {out} already exists and is not an empty directory. Pass a new --out, "
                f"or pass --overwrite to replace it. Nothing was written."
            )

    named_mod = _load_named()
    typed_map = named_mod.typed(args) if named_mod is not None else {}
    resumed = typed_map.get("training.resume_from_checkpoint")

    try:
        from actuator.recipes import memory
        from actuator.recipes.schema import parse_recipe
        from actuator.recipes.train import (
            FULL_FINETUNING_WHY,
            RECIPE_FILENAME,
            compile_train,
            render_recipe,
            settings,
        )
    except ModuleNotFoundError as exc:
        if args.dry_run:
            return _dry_run_fallback(
                args,
                out=out,
                eval_mode=eval_mode,
                strict_gate=strict_gate,
                export_mode=export_mode,
                canary=canary,
                judge=judge,
                control=control,
                preview=preview,
            )
        raise ActuatorRefusal(
            f"Unable to load Actuator's recipe engine ({exc}). Nothing was written."
        ) from None

    try:
        from actuator.recipes import pipeline as _pipe_mod
    except ImportError:
        from actuator.recipes import flows as _pipe_mod

    refuse_unresumable = getattr(_pipe_mod, "refuse_unresumable", None)
    validate_document = getattr(_pipe_mod, "validate_document", None)

    try:
        if resumed is not None and refuse_unresumable is not None:
            refuse_unresumable(resumed)
        launch.check_gpus(args.gpus, fsdp_offload=args.fsdp_offload)
    except ActuatorRefusal as exc:
        raise _written(exc) from None

    detail = args.verbose or args.dry_run
    one_card = (
        launch.pin_one_card(plain=not detail)
        if args.gpus == 1 and typed_map.get("training.vllm_mode") not in ("server", "async")
        else None
    )

    # STRICTLY READ-ONLY --dry-run: never create or mutate `out` or `runs/`!
    if args.dry_run:
        return _train_dry_run(
            args,
            out=out,
            chosen_out=chosen_out,
            one_card=one_card,
            eval_mode=eval_mode,
            strict_gate=strict_gate,
            export_mode=export_mode,
            canary=canary,
            judge=judge,
            control=control,
            preview=preview,
            compile_train=compile_train,
            render_recipe=render_recipe,
            settings_fn=settings,
            full_why=FULL_FINETUNING_WHY,
            recipe_filename=RECIPE_FILENAME,
            parse_recipe=parse_recipe,
            validate_document=validate_document,
            memory_mod=memory,
        )

    if overwrite and out.is_dir():
        _discard(out, created=False)

    out, created = _claim(out, numbered=chosen_out)
    args.out = str(out)
    args.claimed = out
    path = out / RECIPE_FILENAME
    notices: list[str] = []
    reading = f"{' and '.join(args.data)} and checking the run (downloading if needed) ..."
    try:
        with launch.saying(
            None if detail else labelled("Reading", [reading])[0],
            None if detail else out / launch.TRAINING_LOG,
        ):
            document, comments, local = compile_train(
                args,
                mps_available=_mps_available,
                cuda_levers_unavailable=_cuda_levers_unavailable,
                vllm_unavailable=_vllm_unavailable,
                notices=notices,
            )
            document = _inject_v2_document_fields(
                document,
                eval_mode=eval_mode,
                strict_gate=strict_gate,
                export_mode=export_mode,
                canary=canary,
                judge=judge,
                control=control,
            )
            parsed_transform = dict(document["transform"])
            if parsed_transform.get("dataset") is not None or (
                local is not None and Path(local).is_file()
            ):
                parsed_transform["dataset"] = str(local)
            recipe = parse_recipe(
                {**document, "transform": parsed_transform},
                source=str(path),
            )
            if validate_document is not None:
                validate_document(recipe, processes=args.gpus)
            _refuse_unavailable(recipe)
            try:
                launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
            except ActuatorRefusal as exc:
                raise _written(exc) from None
        if detail:
            if chosen_out:
                print(f"# The run directory is {out} (no --out was given; --out DIR chooses one).\n")
            if one_card:
                print(f"# {one_card}\n")
            try:
                print(memory.describe(document), end="")
            except Exception as exc:  # noqa: BLE001
                reason = " ".join(str(exc).split())
                print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}\n")
        text = render_recipe(document, comments, path=path, written=True, split=True)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            raise ActuatorRefusal(
                f"{path} appeared while train was writing it. Pass --overwrite or a new --out. Nothing was run."
            ) from None
    except BaseException:
        _discard(out, created=created)
        raise

    if detail:
        print(text, end="")
        print(f"\n  wrote {path}")
    else:
        plan = _plan(recipe, out, " and ".join(args.data), args.gpus, notices)
        for line in [*plan, *labelled("Recipe", [f"{path} (every setting, with the reason for it)"])]:
            print(line)
        if one_card:
            print(one_card)
    return _cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=args.out,
            new_run_id=None,
            no_cache=False,
            dry_run=False,
            eval=eval_mode,
            eval_mode=eval_mode,
            no_eval=eval_mode == "none",
            verify_export=eval_mode == "strict",
            strict_gate=strict_gate,
            export_mode=export_mode,
            canary=canary,
            judge=judge,
            control=control,
            overwrite=overwrite,
            verbose=args.verbose,
            gpus=args.gpus,
            fsdp_offload=args.fsdp_offload,
            owned={"dir": str(out), "created": created},
            by_train=True,
        )
    )


def _train_dry_run(
    args: Any,
    *,
    out: Path,
    chosen_out: bool,
    one_card: str | None,
    eval_mode: str,
    strict_gate: bool,
    export_mode: str,
    canary: bool,
    judge: str | None,
    control: dict[str, Any] | None,
    preview: dict[str, Any] | None,
    compile_train: Any,
    render_recipe: Any,
    settings_fn: Any,
    full_why: str,
    recipe_filename: str,
    parse_recipe: Any,
    validate_document: Any,
    memory_mod: Any,
) -> int:
    """Strictly read-only ``actuator train --dry-run``: zero disk writes to ``out`` or ``runs/``."""
    from actuator.cli import launch

    with tempfile.TemporaryDirectory(prefix="actuator-dryrun-") as scratch:
        scratch_dir = Path(scratch)
        orig_out = args.out
        args.out = str(scratch_dir)
        try:
            notices: list[str] = []
            compile_kwargs: dict[str, Any] = {
                "mps_available": _mps_available,
                "cuda_levers_unavailable": _cuda_levers_unavailable,
                "vllm_unavailable": _vllm_unavailable,
                "notices": notices,
            }
            if "dry_run" in inspect.signature(compile_train).parameters:
                compile_kwargs["dry_run"] = True
            with contextlib.redirect_stdout(sys.stderr):
                document, comments, local = compile_train(args, **compile_kwargs)
                document = _inject_v2_document_fields(
                    document,
                    eval_mode=eval_mode,
                    strict_gate=strict_gate,
                    export_mode=export_mode,
                    canary=canary,
                    judge=judge,
                    control=control,
                )
                # Point the runnable YAML at the user's real dataset & requested report dir
                runnable_transform = dict(document["transform"])
                if runnable_transform.get("dataset") is not None and len(args.data) == 1:
                    runnable_transform["dataset"] = args.data[0]
                runnable_doc = {
                    **document,
                    "report": str(out),
                    "transform": runnable_transform,
                }
                parsed_transform = dict(document["transform"])
                if parsed_transform.get("dataset") is not None and local is not None and Path(local).is_file():
                    parsed_transform["dataset"] = str(local)
                recipe = parse_recipe(
                    {**document, "transform": parsed_transform},
                    source=str(out / recipe_filename),
                )
                if validate_document is not None:
                    if "split_pending" in inspect.signature(validate_document).parameters:
                        validate_document(recipe, processes=args.gpus, split_pending=True)
                    else:
                        validate_document(recipe, processes=args.gpus)
                _refuse_unavailable(recipe)
                try:
                    cards = launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
                    if preview is not None:
                        launch.check_before_download(
                            recipe, cards, args.gpus, offload=args.fsdp_offload, eval_mode=eval_mode
                        )
                except ActuatorRefusal as exc:
                    raise _written(exc) from None

            split_counts = None
            split_file = Path(local).parent / "split.json"
            if split_file.is_file():
                written_split = json.loads(split_file.read_text(encoding="utf-8"))
                split_counts = {k: len(written_split.get(k, ())) for k in ("train", "dev", "unseen")}

            target_path = out / recipe_filename
            rendered = render_recipe(runnable_doc, comments, path=target_path, written=False, split=False)
            if preview is not None:
                chosen = settings_fn(runnable_doc, comments)
                if getattr(args, "full_finetuning", False):
                    chosen.append({"key": "full_finetuning", "value": True, "why": full_why})
                preview.update(
                    recipe=rendered,
                    settings=chosen,
                    split=split_counts,
                    command=shlex.join(
                        ["actuator", "run", str(target_path), "--out", str(out)]
                        + (["--gpus", str(args.gpus)] if args.gpus != 1 else [])
                        + (["--fsdp-offload"] if args.fsdp_offload else [])
                    ),
                    out=str(out),
                    estimate=_estimate(runnable_doc),
                )
                return EXIT_OK

            if chosen_out:
                print(f"# Suggested output directory: {out} (--out DIR chooses another).\n")
            if one_card:
                print(f"# {one_card}\n")
            try:
                print(memory_mod.describe(runnable_doc), end="")
            except Exception as exc:  # noqa: BLE001
                reason = " ".join(str(exc).split())
                print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}\n")
            print(rendered, end="")
            print(
                "# Dry run (read-only): nothing was written to disk. Save this YAML as "
                "recipe.yaml and run: actuator run recipe.yaml"
            )
            return EXIT_OK
        finally:
            args.out = orig_out


def _estimate(document: dict[str, Any]) -> dict[str, Any] | None:
    from actuator.recipes import memory

    try:
        return memory.summary(document)
    except Exception as exc:  # noqa: BLE001
        reason = " ".join(str(exc).split())
        print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}", file=sys.stderr)
        return None


def _claim(out: Path, *, numbered: bool) -> tuple[Path, bool]:
    if not numbered and out.exists():
        return out, False
    candidate, number = out, 1
    while True:
        try:
            candidate.mkdir(parents=True)
            return candidate, True
        except FileExistsError:
            if not numbered:
                raise ActuatorRefusal(
                    f"--out {out} appeared while train was starting. Pass --overwrite or a new "
                    f"--out. Nothing was written."
                ) from None
            number += 1
            candidate = out.with_name(f"{out.name}-{number}")


def _discard(out: Path, *, created: bool) -> None:
    if created:
        shutil.rmtree(out, ignore_errors=True)
        return
    for child in out.iterdir() if out.is_dir() else ():
        if child.is_dir() and not child.is_symlink():
            shutil.rmtree(child, ignore_errors=True)
        else:
            child.unlink(missing_ok=True)


def _default_out(data: str) -> Path:
    cleaned = data
    for prefix in (_EXAMPLE_PREFIX, "env:", "vf:", "harbor:"):
        cleaned = cleaned.removeprefix(prefix)
    name = re.sub(r"[^\w.-]+", "-", Path(cleaned.rstrip("/")).stem) or "data"
    return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def _last_checkpoint(folder: Path) -> Path | None:
    try:
        from actuator.recipes.pipeline import whole_checkpoint
    except ImportError:
        try:
            from actuator.recipes.flows import whole_checkpoint
        except ImportError:
            def whole_checkpoint(path: Path) -> bool:
                return (path / "trainer_state.json").is_file()

    found = [
        (int(match.group(1)), child)
        for child in (folder.iterdir() if folder.is_dir() else ())
        if (match := _CHECKPOINT.match(child.name)) and child.is_dir()
    ]
    whole = (child for _, child in sorted(found, reverse=True) if whole_checkpoint(child))
    return next(whole, None)


def _processes_of(checkpoint: Path) -> int:
    return len(list(checkpoint.glob("rng_state_*.pth"))) or 1


def _cmd_resume(args: Any) -> int:
    import yaml

    from actuator.cli import launch

    run = Path(args.run)
    written = run / _RECIPE_FILENAME
    if not written.is_file():
        last = _last_checkpoint(run / launch.CHECKPOINTS_DIR)
        own = (
            ""
            if last is None
            else f" For a recipe of your own: {_resume_by_recipe('your recipe', last.resolve())}."
        )
        raise ActuatorRefusal(
            f"{run} holds no {_RECIPE_FILENAME}, so there is no recipe to resume: resume reads "
            f"the recipe `actuator train` writes into its run directory.{own} Nothing was run."
        )
    if (run / "receipt.json").is_file():
        raise ActuatorRefusal(
            f"The run in {run} finished (its receipt is written), so there is nothing to "
            f"resume: `actuator explain {run} --plain` says how it did. To train longer, train "
            f"again with more steps (--steps N). Nothing was run."
        )
    saved = run / launch.CHECKPOINTS_DIR
    checkpoint = _last_checkpoint(saved)
    if checkpoint is None:
        raise ActuatorRefusal(
            f"{run} holds no checkpoint to resume from (none in {saved} was written in full). "
            f"Nothing was run."
        )
    gpus = _processes_of(checkpoint) if args.gpus is None else args.gpus
    launch.check_gpus(gpus, fsdp_offload=args.fsdp_offload)
    document = yaml.safe_load(written.read_text(encoding="utf-8"))
    again = f"{written}" + (
        ", with its training.resume_from_checkpoint removed"
        if (document.get("training") or {}).get("resume_from_checkpoint")
        else ""
    )
    document["training"] = {
        **(document.get("training") or {}),
        "resume_from_checkpoint": str(checkpoint.resolve()),
    }
    chosen = args.out is None
    overwrite = bool(getattr(args, "overwrite", False))
    out = run.with_name(f"{run.name}-resumed") if chosen else Path(args.out)
    if not chosen and out.exists():
        if not out.is_dir():
            raise ActuatorRefusal(f"--out {out} exists and is a file, not a directory. Nothing was written.")
        if any(out.iterdir()) and not overwrite:
            raise ActuatorRefusal(
                f"--out {out} already exists and is not an empty directory. Pass --overwrite or a "
                f"new --out. Nothing was written."
            )
    if overwrite and out.is_dir():
        _discard(out, created=False)
    out, created = _claim(out, numbered=chosen)
    args.claimed = out
    path = out / _RECIPE_FILENAME
    text = (
        f"# Resumed from {checkpoint.resolve()}: the recipe {written.resolve()} ran, with "
        f"training.resume_from_checkpoint\n# set to that checkpoint. {run.resolve()} is left as it was.\n"
        + yaml.safe_dump(document, sort_keys=False)
    )
    try:
        with path.open("x", encoding="utf-8") as stream:
            stream.write(text)
    except BaseException:
        _discard(out, created=created)
        raise
    step = checkpoint.name.split("-")[-1]
    if args.verbose:
        print(text, end="")
        print(f"\n  wrote {path}, resuming from step {step} on {gpus} GPU{'s' if gpus > 1 else ''}")
    else:
        print(labelled("Resuming", [f"{run} from step {step}; {run} is left as it was"])[0])
    return _cmd_run(
        argparse.Namespace(
            recipe=str(path),
            out=str(out),
            new_run_id=None,
            no_cache=False,
            dry_run=False,
            overwrite=overwrite,
            verbose=args.verbose,
            gpus=gpus,
            fsdp_offload=args.fsdp_offload,
            owned={"dir": str(out), "created": created},
            again=again,
        )
    )


# ---------------------------------------------------------------------------
# Adapter capability probes (zero top-level torch)
# ---------------------------------------------------------------------------


def _unsloth_unavailable() -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator-train[trl,unsloth]'"
    from actuator.adapters.trl.unsloth import unsloth_unavailable

    return unsloth_unavailable()


def _vllm_unavailable() -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator-train[trl,rl]'"
    from actuator.adapters.trl.methods import vllm_unavailable

    return vllm_unavailable()


def _mps_available() -> bool | None:
    if importlib.util.find_spec("torch") is None:
        return None
    from actuator.adapters.inference.chat import mps_available

    return mps_available()


def _refuse_unavailable(recipe: Any) -> None:
    named_mod = _load_named()
    try:
        if getattr(getattr(recipe, "trainer_settings", None), "engine", None) == "mlx":
            from actuator.adapters.mlx import mlx_unavailable

            problem = mlx_unavailable(recipe)
            if problem is not None:
                raise ActuatorRefusal(problem)
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
            return
        from actuator.adapters.trl.appliance import refuse_unavailable

        refuse_unavailable(recipe)
    except ActuatorRefusal as exc:
        text, record = str(exc), getattr(recipe, "named_recipes", None)
        names, typed = ((), {}) if record is None else (record.names, record.overrides)
        sources: list[str] = []
        if named_mod is not None:
            sources += [
                f"named recipe {name} (--{name})"
                for name in names
                if any(key in text for key in named_mod.read(name))
            ]
            sources += [named_mod.flag(key) for key in typed if key in text]
        verb = "sets" if len(sources) == 1 else "set"
        prefix = f"{' and '.join(sources)} {verb} what follows: " if sources else ""
        raise _written(exc, prefix) from None


def _written(exc: ActuatorRefusal, prefix: str = "") -> ActuatorRefusal:
    return ActuatorRefusal(
        prefix + str(exc).replace("Nothing was run.", "Nothing was written."),
        code=exc.code,
        facts=exc.facts,
        remedies=exc.remedies,
    )


def _cuda_levers_unavailable(
    *, liger: bool, bitsandbytes: bool, model: str, padding_free: bool = False, **shared: Any
) -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return "the trl extra is not installed here: pip install 'actuator-train[cuda]'"
    from actuator.adapters.trl.appliance import cuda_levers_unavailable

    return cuda_levers_unavailable(
        liger=liger, bitsandbytes=bitsandbytes, model=model, padding_free=padding_free, **shared
    )


# ---------------------------------------------------------------------------
# run (1-process fast path via launch.relaunch -> pipeline.run_pipeline)
# ---------------------------------------------------------------------------


def _apply_cli_overrides_to_recipe(
    recipe: Any,
    *,
    eval_mode: str | None,
    strict_gate: bool,
    export_mode: str | None,
    canary: bool,
    judge: str | None,
    control: dict[str, Any] | None,
    early_stop: bool = False,
) -> Any:
    """Return recipe updated with explicit CLI v2 flags when supported."""
    updates: dict[str, Any] = {}
    if eval_mode is not None:
        updates["eval_mode"] = eval_mode
    if strict_gate:
        updates["strict_gate"] = True
    if export_mode is not None:
        updates["export_mode"] = export_mode
    if canary:
        updates["canary"] = True
    if judge is not None:
        updates["judge"] = judge
    if control is not None:
        updates["control"] = control
    if early_stop:
        from actuator.recipes.schema import TrainingSettings

        current_training = getattr(recipe, "training", None)
        if current_training is None:
            updates["training"] = TrainingSettings(select_best=True, early_stopping_patience=3)
        elif hasattr(current_training, "model_copy"):
            t_upd: dict[str, Any] = {}
            if not current_training.select_best:
                t_upd["select_best"] = True
            if current_training.early_stopping_patience is None:
                t_upd["early_stopping_patience"] = 3
            if t_upd:
                updates["training"] = current_training.model_copy(update=t_upd)
    if not updates:
        return recipe
    if hasattr(recipe, "model_copy"):
        fields = getattr(type(recipe), "model_fields", {})
        accepted = {k: v for k, v in updates.items() if k in fields}
        if accepted:
            return recipe.model_copy(update=accepted)
    for k, v in updates.items():
        if hasattr(recipe, k):
            with contextlib.suppress(AttributeError, TypeError):
                setattr(recipe, k, v)
    return recipe


def _cmd_run(args: Any) -> int:
    # Resolve v2 flags upfront (validates flag conflicts even on --dry-run)
    has_explicit_eval = (
        bool(getattr(args, "no_eval", False))
        or bool(getattr(args, "verify_export", False))
        or getattr(args, "eval", None) is not None
    )
    if has_explicit_eval:
        eval_mode, judge, _ = resolve_eval_flags(args)
        args.eval_mode = eval_mode
        if judge is not None:
            args.judge = judge
    else:
        eval_mode = getattr(args, "eval_mode", None)
        raw_judge = getattr(args, "judge", None)
        judge = (
            str(raw_judge).strip().removeprefix("judge:").strip() or None
            if raw_judge is not None
            else None
        )
        if judge is not None:
            args.judge = judge

    strict_gate = bool(getattr(args, "strict_gate", False))
    export_mode = getattr(args, "export_mode", None)
    canary = bool(getattr(args, "canary", False))
    early_stop = bool(getattr(args, "early_stop", False))
    control = getattr(args, "control", None) or parse_control_flags(args)
    args.control = control

    if getattr(args, "dry_run", False):
        return _cmd_run_dry_run(
            args,
            eval_mode=eval_mode,
            strict_gate=strict_gate,
            export_mode=export_mode,
            canary=canary,
            judge=judge,
            control=control,
            early_stop=early_stop,
        )

    if getattr(args, "live", False):
        from actuator.cli.live import run_live
        from actuator.recipes.schema import load_recipe

        report = Path(args.out or load_recipe(args.recipe).report) / (args.new_run_id or "")
        code = run_live(args.argv, report)
        if code == -signal.SIGINT:
            raise _RunStopped
        if code == EXIT_REFUSED:
            relay_refusal()
        return code if code >= 0 else EXIT_CRASH

    from actuator.cli import launch
    from actuator.recipes.schema import load_recipe

    processes = None if launch.inside_launch() else (getattr(args, "gpus", None) or 1)
    recipe = load_recipe(args.recipe, processes=processes)
    recipe = _apply_cli_overrides_to_recipe(
        recipe,
        eval_mode=eval_mode,
        strict_gate=strict_gate,
        export_mode=export_mode,
        canary=canary,
        judge=judge,
        control=control,
        early_stop=early_stop,
    )
    owned = getattr(args, "owned", None)
    plain = not (getattr(args, "verbose", False) or launch.inside_launch())
    by_train = bool(getattr(args, "by_train", False))
    run_dir = launch.report_dir(args, recipe)
    args.claimed = run_dir
    if plain and not by_train:
        for line in _plan(recipe, run_dir, None, getattr(args, "gpus", None) or 1):
            print(line)
    with launch.stops_on_sigterm():
        try:
            code = _run(args, recipe)
        except BaseException as exc:
            if owned is not None and not isinstance(exc, launch.LoggedRefusal):
                _discard_untrained(owned, run_dir)
            raise
    if code == EXIT_REFUSED:
        relay_refusal()
    if owned is not None and code == EXIT_REFUSED:
        _discard_untrained(owned, run_dir)
    if plain:
        from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

        if (run_dir / RECEIPT_FILENAME).is_file():
            account = render_account(
                read_receipt(run_dir),
                run_dir,
                typed_flags=by_train,
                recipe=getattr(args, "again", None),
            )
            for line in account:
                print(line)
    return code


def _cmd_run_dry_run(
    args: Any,
    *,
    eval_mode: str | None,
    strict_gate: bool,
    export_mode: str | None,
    canary: bool,
    judge: str | None,
    control: dict[str, Any] | None,
    early_stop: bool = False,
) -> int:
    """Strictly read-only ``actuator run RECIPE.yaml --dry-run`` (zero disk mutation)."""
    import yaml

    recipe_path = Path(args.recipe)
    if not recipe_path.is_file():
        raise ActuatorRefusal(f"{recipe_path}: no such file. Give a path to a recipe YAML.")
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"{recipe_path}: recipe YAML must be a mapping at the top level.")
    if eval_mode is not None:
        raw["eval_mode"] = eval_mode
    if strict_gate:
        raw["strict_gate"] = True
    if export_mode is not None:
        raw["export_mode"] = export_mode
    if canary:
        raw["canary"] = True
    if judge is not None:
        raw["judge"] = judge
    if control is not None:
        raw["control"] = control
    if early_stop:
        training_block = dict(raw.get("training") or {})
        training_block.setdefault("select_best", True)
        training_block.setdefault("early_stopping_patience", 3)
        raw["training"] = training_block
    if args.out is not None:
        raw["report"] = str(args.out)

    try:
        from actuator.recipes.schema import parse_recipe

        parse_recipe(raw, source=str(recipe_path))
    except ModuleNotFoundError:
        _namespace_recipe_from_dict(raw, source=str(recipe_path))

    print(yaml.safe_dump(raw, sort_keys=False), end="")
    print("# Dry run (read-only): nothing was written to disk.")
    return EXIT_OK


def _plan(
    recipe: Any, folder: Path, data: str | None, gpus: int, notes: Sequence[str] = ()
) -> list[str]:
    from actuator.recipes import hardware

    dataset = getattr(getattr(recipe, "transform", None), "dataset", None)
    environment = getattr(getattr(recipe, "transform", None), "environment", None)
    settings = getattr(recipe, "trainer_settings", None)
    split = None
    if dataset and rows.split_parts(dataset) is not None:
        record = Path(dataset).expanduser().parent / "split.json"
        if record.is_file():
            split = json.loads(record.read_text(encoding="utf-8"))
    if getattr(settings, "engine", None) == "mlx" or getattr(settings, "device", None) == "mps":
        where = "this Mac"
    elif getattr(settings, "device", None) == "cpu" or hardware.detect().kind != "cuda":
        where = "this computer's processor (CPU)"
    else:
        from actuator.cli import launch

        where = "an NVIDIA GPU" if gpus == 1 else f"{gpus} NVIDIA GPUs"
        if launch._serves(recipe):
            where += ", and another for vLLM's server"
    name = data or (split["source"]["path"] if split else str(environment or dataset))
    return render_plan(recipe, folder=folder, data=name, split=split, where=where, notes=notes)


def _run(args: Any, recipe: Any) -> int:
    from actuator.cli import launch

    if not launch.inside_launch():
        return launch.relaunch(args, recipe)
    from actuator.recipes.flows import run_recipe

    return run_recipe(args)


def _discard_untrained(owned: dict[str, Any], run_dir: Path) -> None:
    try:
        from actuator.recipes.pipeline import RUN_ARTIFACTS
    except ImportError:
        try:
            from actuator.recipes.flows import RUN_ARTIFACTS
        except ImportError:
            RUN_ARTIFACTS = ("receipt.json", "audit.jsonl", "metrics.jsonl", "trained.json")

    if (
        not any((run_dir / name).exists() for name in RUN_ARTIFACTS)
        and not (run_dir / "checkpoints").exists()
    ):
        _discard(Path(owned["dir"]), created=bool(owned["created"]))


# ---------------------------------------------------------------------------
# watch / stop / doctor / explain
# ---------------------------------------------------------------------------


def _cmd_watch(args: Any) -> int:
    from actuator.audit.narrate import AUDIT_FILENAME
    from actuator.cli.live import watch

    try:
        from actuator.recipes.pipeline import REFUSED_FILE
    except ImportError:
        try:
            from actuator.recipes.flows import REFUSED_FILE
        except ImportError:
            REFUSED_FILE = "refused.txt"

    report = Path(args.report)
    if not report.is_dir():
        raise ActuatorRefusal(
            f"{report} is not a directory. `actuator watch` follows a run's report directory."
        )
    receipt, refused = report / "receipt.json", report / REFUSED_FILE
    watch(
        report / AUDIT_FILENAME,
        out=sys.stdout,
        tty=sys.stdout.isatty(),
        done=lambda: receipt.is_file() or refused.is_file(),
    )
    if receipt.is_file():
        return _cmd_explain(argparse.Namespace(run_dir=str(report), as_plain=True))
    if refused.is_file():
        print(f"The run was refused and ended with no receipt ({refused}):")
        for line in render_refusal(ActuatorRefusal(refused.read_text(encoding="utf-8").strip())):
            print(line)
        return EXIT_REFUSED
    print(
        f"The gate is decided after training, when the receipt is written: "
        f"actuator explain {report} --plain"
    )
    return EXIT_OK


def _cmd_stop(args: Any) -> int:
    from actuator.cli import launch

    stop = launch.request_stop(args.run)
    print(
        f"Asked the run in {args.run} to stop ({stop}): it ends training when the current step "
        f"finishes, saves the model, and computes its Verdict. When it ends: "
        f"actuator explain {args.run} --plain"
    )
    return EXIT_OK


_DOCTOR_PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "accelerate",
    "datasets",
    "huggingface_hub",
    "bitsandbytes",
    "liger-kernel",
    "vllm",
    "unsloth",
    "torchao",
    "mlx",
    "mlx-lm",
    "mlx-lm-lora",
    "lm-eval",
    "mergekit",
    "markitdown",
    "trackio",
    "fastapi",
    "uvicorn",
)


def _doctor() -> dict[str, Any]:
    """Hardware, libraries, engines, tools, disk space, and model fit report."""
    import importlib.metadata
    import platform

    from actuator.actuators.quantize import INSTALLER
    from actuator.adapters.mlx import mlx_unavailable
    from actuator.recipes import hardware

    def version(name: str) -> str | None:
        names = ("actuator-train", "actuator") if name == "actuator" else (name,)
        for dist_name in names:
            try:
                return importlib.metadata.version(dist_name)
            except importlib.metadata.PackageNotFoundError:
                continue
        return None

    def disk(path: Path) -> dict[str, Any]:
        where = path.expanduser()
        while not where.exists() and where != where.parent:
            where = where.parent
        usage = shutil.disk_usage(where)
        return {
            "path": str(path),
            "free_gib": round(usage.free / 2**30, 1),
            "total_gib": round(usage.total / 2**30, 1),
        }

    machine = hardware.detect()
    trl_missing = (
        None
        if importlib.util.find_spec("torch") and importlib.util.find_spec("trl")
        else "the trl extra is not installed here: pip install 'actuator-train[trl]'"
    )
    beside = Path(sys.prefix)
    hub: dict[str, Any] = {"installed": importlib.util.find_spec("huggingface_hub") is not None}
    places = [hardware.home(), Path.cwd()]
    if hub["installed"]:
        from huggingface_hub import constants, get_token

        hub.update(
            token_saved=get_token() is not None,
            cache=str(constants.HF_HUB_CACHE),
            offline=bool(constants.HF_HUB_OFFLINE),
        )
        places.append(Path(constants.HF_HUB_CACHE))
    names = _gpu_names() if machine.kind == "cuda" else {}
    from actuator.actuators._gguf_tools import locate_tools

    tools = locate_tools()
    exe = ".exe" if os.name == "nt" else ""
    missing = [
        f"llama.cpp's {what} (looked for {path})"
        for what, path in (
            ("GGUF converter", tools / "convert" / "convert_hf_to_gguf.py"),
            ("llama-quantize", tools / "bin" / f"llama-quantize{exe}"),
        )
        if not path.is_file()
    ]
    gguf = (
        f"{' and '.join(missing)} {'is' if len(missing) == 1 else 'are'} not installed yet "
        f"(downloaded automatically on first `actuator export --gguf` when online). {INSTALLER}."
        if missing
        else None
    )
    try:
        entry, why = hardware.default_model(machine)
    except Exception:
        entry, why = None, "model fit check unavailable"
    try:
        model_fits = hardware.fits(machine)
    except Exception:
        model_fits = []
    host = hardware.host_memory()
    return {
        "schema": "actuator.doctor/v1",
        "actuator": version("actuator"),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "os": {
            "system": platform.system(),
            "release": platform.release(),
            "machine": platform.machine(),
        },
        "device": machine.kind,
        "gpus": [
            {"id": card, "name": names.get(card), "memory_gib": gib}
            for card, gib in zip(machine.gpu_ids, machine.card_memory_gib, strict=True)
        ],
        "memory_gib": list(machine.gpu_memory_gib),
        "host_memory_gib": None if host is None else round(host / 2**30, 1),
        "packages": {name: version(name) for name in _DOCTOR_PACKAGES},
        "engines": {
            "actuator": trl_missing,
            "trl": trl_missing,
            "unsloth": _unsloth_unavailable(),
            "mlx": mlx_unavailable(),
            "vllm": _vllm_unavailable(),
        },
        "tools": {
            "llama.cpp": str(tools) if tools.is_dir() else None,
            "ollama": shutil.which("ollama"),
            "llm-compressor": (
                str(beside / "llm-compressor") if (beside / "llm-compressor").is_dir() else None
            ),
            "heretic": str(beside / "heretic") if (beside / "heretic").is_dir() else None,
            "gguf": gguf,
        },
        "hugging_face": hub,
        "hub": {"signed_in": hub.get("token_saved"), "offline": hub.get("offline")},
        "telemetry": {"DO_NOT_TRACK": os.environ.get("DO_NOT_TRACK")},
        "disk": [disk(place) for place in places],
        "disk_free_gib": {
            "root": disk(hardware.home())["free_gib"],
            "hf_home": disk(Path(hub["cache"]))["free_gib"] if hub["installed"] else None,
        },
        "models": model_fits,
        "default_model": {
            "id": entry["id"] if entry else None,
            "revision": entry["revision"] if entry else None,
            "reason": why,
        },
        "home": str(hardware.home()),
    }


def _gpu_names() -> dict[str, str]:
    import subprocess

    try:
        listed = subprocess.run(
            ["nvidia-smi", "--query-gpu=uuid,name", "--format=csv,noheader"],
            capture_output=True,
            text=True,
            check=True,
            timeout=60,
        ).stdout
    except (OSError, subprocess.SubprocessError):
        return {}
    return dict(line.split(", ", 1) for line in listed.splitlines() if ", " in line)


_FIT_WORDS = {
    "fits": "fits",
    "fits_low_memory": "fits with --low-memory",
    "too_big": "too big for this computer",
    "not_checked": "fit not checked",
}


def _cmd_doctor(args: Any) -> int:
    report = _doctor()
    if args.as_json:
        print(json.dumps(report, indent=2))
        return EXIT_OK

    def shown(value: Any) -> str:
        return "none" if value is None else str(value)

    print("Copy-paste the following information when reporting an issue:\n")
    for key in ("actuator", "python", "platform", "device"):
        print(f"- {key}: {shown(report[key])}")
    for card in report["gpus"]:
        print(f"- GPU {card['id']}: {shown(card['memory_gib'])} GiB")
    for section in ("packages", "engines", "tools", "hugging_face", "telemetry"):
        print(f"- {section.replace('_', ' ')}:")
        for name, value in report[section].items():
            if section == "packages":
                value = value or "not installed"
            elif section == "engines":
                value = value or "ready"
            elif section == "tools":
                value = value or ("ready" if name == "gguf" else "not found")
            elif section == "hugging_face":
                name = name.replace("_", " ")
            print(f"  - {name}: {shown(value)}")
    print("- disk:")
    for place in report["disk"]:
        print(f"  - {place['path']}: {place['free_gib']} GiB free of {place['total_gib']} GiB")
    print("- models for this computer:")
    for entry in report["models"]:
        peak = entry.get("peak_gib")
        about = f", about {peak:.1f} GiB" if isinstance(peak, (int, float)) else ""
        if about and entry["fit"] == "fits_low_memory":
            about += " without it"
        if entry["downloaded"]:
            here = "downloaded"
        elif report["hugging_face"]["installed"]:
            here = "not downloaded"
        else:
            here = "whether it is downloaded is not known"
        fit = _FIT_WORDS.get(entry["fit"], entry["fit"])
        print(f"  - {entry['id']}: {fit}{about}, {here} ({entry['reason']})")
    return EXIT_OK


def _cmd_explain(args: Any) -> int:
    """``actuator explain RUN [--plain|--md|--json]`` — deterministic Verdict & integrity check."""
    as_json, as_md, as_plain = (
        bool(getattr(args, flag, False)) for flag in ("as_json", "as_md", "as_plain")
    )
    if as_json + as_md + as_plain > 1:
        one = "--json, --md and --plain are renderings of one explanation; pick one."
        print(f"error: {one}", file=sys.stderr)
        _record(ActuatorRefusal(one))
        return EXIT_REFUSED

    from actuator.audit import narrate

    run_dir = Path(args.run_dir)
    has_receipt = (run_dir / "receipt.json").is_file()
    where_json = "integrity_problems in the emitted document"
    if not has_receipt and (run_dir / "search.json").is_file():
        from actuator.search.document import explain_search_dir, render_search_plain

        lines, document = explain_search_dir(run_dir)
        subject, code = "the search", _search_cli().exit_code(document)
        payload, plainly = document, render_search_plain
    else:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        subject = "the run"
        if not has_receipt:
            try:
                from actuator.recipes.pipeline import REFUSED_FILE
            except ImportError:
                try:
                    from actuator.recipes.flows import REFUSED_FILE
                except ImportError:
                    REFUSED_FILE = "refused.txt"

            refused = run_dir / REFUSED_FILE
            if refused.is_file():
                raise ActuatorRefusal(
                    f"The run was refused and ended with no receipt ({refused}): "
                    f"{refused.read_text(encoding='utf-8').strip()}"
                )
        if as_json or as_md:
            brief = narrate.compile_brief(args.run_dir)
            document = read_receipt(args.run_dir)
            problems = [*brief.evidence, *dict(brief.audit_chain).get("problems", ())]
            payload, lines = brief.as_dict(), narrate.render_brief_md(brief)
            where_json = "'evidence' and 'audit_chain' in the emitted document"
        else:
            document = read_receipt(args.run_dir)
            checked, problems = verify_receipt(args.run_dir, document)
            lines = render_receipt(document, verbose=getattr(args, "verbose", False)) + checked
        document["integrity_problems"] = problems
        code = EXIT_BLOCKED if dict(document.get("ship_gate") or {}).get("blocks_export") else EXIT_OK
        plainly = narrate.render_receipt_plain
    if as_plain or as_json:
        warning = [narrate.PLAIN_UNVERIFIED] if document.get("integrity_problems") else []
        plain = [*warning, *plainly(document)]
    if as_plain:
        print("\n".join(plain))
        where = "the warning above"
    elif as_json:
        print(json.dumps({**payload, "plain": plain}, indent=2, sort_keys=True))
        where = where_json
    else:
        print("\n".join(lines))
        where = (
            "the Evidence integrity section above"
            if as_md and subject == "the run"
            else "the MISMATCH lines above"
        )
    if document.get("integrity_problems"):
        refusal = _integrity_refusal(subject, where)
        print(refusal, file=sys.stderr)
        _record(ActuatorRefusal(refusal))
        return EXIT_REFUSED
    return code


def _integrity_refusal(subject: str, where: str) -> str:
    return (
        f"error: {subject}'s integrity check failed (see {where}): the record, or a "
        f"file it points at, does not match the digest recorded for it or has none to "
        f"check, so its verdict is not evidence of anything: do not treat its verdict "
        f"as true or consume its artifact; restore the original files if they were "
        f"changed, or run again into a new directory."
    )
