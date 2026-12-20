"""Argument parsing and dispatch for ``actuator``. Stdlib argparse — zero CLI framework deps.

Organizes ``actuator --help`` into 10 primary verbs up front (``ui``, ``train``, ``run``,
``chat``, ``export``, ``eval``, ``push``, ``merge``, ``recipes``, ``doctor``) and a clean
``More commands`` group for secondary utilities (``abliterate``, ``data``, ``proxy``, ``serve``,
``stop``, ``resume``, ``explain``, ``agent-docs``, ``validate``, ``search``).
"""

from __future__ import annotations

import argparse
import contextlib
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
from collections.abc import Iterator, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

from actuator.cli import agent_docs as agent_docs_cli
from actuator.cli import artifact as artifact_cli
from actuator.cli import chat as chat_cli
from actuator.cli import company_brain_cli, corpus_cli, diff_cli, steer_cli, swarm_cli
from actuator.cli import compress as compress_cli
from actuator.cli._render import (
    explain_plain,
    heading,
    labelled,
    render_account,
    render_plan,
    render_refusal,
    render_validation,
    row,
    rule,
)
from actuator.data import cli as data_cli
from actuator.data import rows
from actuator.doors import abliterate_cli, convert_cli, merge_cli
from actuator.errors import (
    OUT_OF_MEMORY,
    ActuatorRefusal,
    as_refusal,
    install_command,
    own_refusal_file,
    plain_error,
    refusal_record,
    relay_refusal,
    write_refusal,
)


def _load_optional_cli(
    module_name: str,
    command: str,
    help_text: str,
    *,
    missing_hint: str | None = None,
) -> Any:
    """Import an optional subpackage CLI module, returning a refusal stub when absent."""
    import importlib

    try:
        return importlib.import_module(module_name)
    except (ImportError, ModuleNotFoundError) as exc:
        err = str(exc)

        def _add_arguments(parser: argparse.ArgumentParser) -> None:
            parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
            parser.set_defaults(_missing_stub=True)

        def _run(args: argparse.Namespace) -> int:
            invoked = getattr(args, "command", None) or command
            if missing_hint:
                raise ActuatorRefusal(f"`actuator {invoked}` {missing_hint}")
            raise ActuatorRefusal(f"`actuator {invoked}` is unavailable: {err}")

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


def _proxy_cli() -> Any:
    return _load_optional_cli(
        "actuator.proxy.cli",
        "proxy",
        "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google",
    )


# `actuator serve` and `actuator ui` ship in the separate `actuator-studio` package under
# AGPL-3.0-only (NOTICE). The core `actuator-train` package is Apache-2.0 and runs without it.
serve_cli = _load_optional_cli(
    "actuator.server.cli",
    "serve",
    "serve the Actuator Studio web app and FastAPI + SSE Job API",
    missing_hint=(
        "requires Actuator Studio (licensed under AGPL-3.0-only), which is not installed. "
        'Install it with: pip install actuator-studio  (or pip install "actuator-train[app]").'
    ),
)
mcp_cli = _load_optional_cli(
    "actuator.server.mcp_stdio",
    "mcp",
    "connect an AI coding assistant on this computer (Claude Code, Codex) to the running Actuator",
    missing_hint=(
        "requires Actuator Studio (licensed under AGPL-3.0-only), which is not installed. "
        'Install it with: pip install actuator-studio  (or pip install "actuator-train[app]").'
    ),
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
EXPORT_MODES = ("adapter", "merged", "lora-gguf", "bundle")
DEFAULT_EVAL_MODE = "fast"
DEFAULT_EXPORT_MODE = "adapter"
_EXAMPLE_PREFIX = "example:"
_RECIPE_FILENAME = "recipe.yaml"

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
    (convert_cli.COMMAND, convert_cli.HELP),
    (abliterate_cli.COMMAND, abliterate_cli.HELP),
    (steer_cli.COMMAND, steer_cli.HELP),
    (diff_cli.COMMAND, diff_cli.HELP),
    (compress_cli.COMMAND, compress_cli.HELP),
    (company_brain_cli.COMMAND, company_brain_cli.HELP),
    (corpus_cli.COMMAND, corpus_cli.HELP),
    (data_cli.COMMAND, data_cli.HELP),
    (
        "proxy",
        "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google",
    ),
    ("env", "inspect and run pre-flight integrity checks on RL environments"),
    ("forge", "run generational RSI Forge campaigns, mine PR/compiler recovery pairs, or inspect lineage"),
    ("kernel-opt", "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export verified serving-kits"),
    ("trainer-api", "run the interactive two-lane Trainer API server (train + sample)"),
    ("triaxis", "run tri-axis (weights <-> harness <-> kernels) co-optimization and inspect reports"),
    (swarm_cli.COMMAND, swarm_cli.HELP),
    (serve_cli.COMMAND, serve_cli.HELP),
    (mcp_cli.COMMAND, mcp_cli.HELP),
    ("stop", "ask a running job to stop after the current step, keep its model, and judge it"),
    ("resume", "continue training from a run's latest rolling checkpoint"),
    ("explain", "verify and print the Verdict and receipt of a run (--plain/--md/--json)"),
    (agent_docs_cli.COMMAND, agent_docs_cli.HELP),
    ("validate", "validate a YAML recipe without loading models or using a GPU"),
    ("search", "search training hyperparameters with Optuna and report the best candidate"),
)
"""Secondary and utility commands shown under ``More commands`` in ``actuator --help``."""

COMMANDS: tuple[tuple[str, str], ...] = (*PRIMARY_COMMANDS, *MORE_COMMANDS)
_PRIMARY_NAMES = frozenset(name for name, _ in PRIMARY_COMMANDS)
_MORE_NAMES = frozenset(name for name, _ in MORE_COMMANDS)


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


_CANARY_ZERO_ARG_FLAGS: frozenset[str] = frozenset(
    {
        "-h",
        "--help",
        "-V",
        "--version",
        "-v",
        "--verbose",
        "--dry-run",
        "--plan",
        "--json",
        "--no-eval",
        "--verify-export",
        "--strict-gate",
        "--safety-canary",
        "--overwrite",
        "--preserve-safety",
        "--early-stop",
        "--full-finetuning",
        "--no-cache",
        "--es-no-antithetic",
        "--es-lora",
    }
)


def _looks_like_data_spec(token: str) -> bool:
    """Whether ``token`` looks like a local path, Hub repo id, or prefixed data/env spec."""
    if any(ch in token for ch in ("/", "\\", ".", ":")):
        return True
    try:
        return Path(token).expanduser().exists()
    except OSError:
        return False


def preprocess_canary_argv(
    argv: Sequence[str] | None,
    *,
    zero_arg_flags: frozenset[str] | None = None,
) -> list[str] | None:
    """Guard positional ``DATA`` / ``RECIPE`` arguments after ``--canary``.

    Only rewrites ``['--canary', tok]`` to ``['--canary=general', tok]`` when:
    1. No positional ``DATA``/``RECIPE`` argument has been seen yet for ``train``/``run``;
    2. ``tok`` is NOT a valid comma-separated canary suite spec (``general``, ``science``,
       ``safety``); and
    3. ``tok`` looks like a file/path/Hub/env spec (exists on disk or contains ``/``, ``\\``,
       ``.``, or ``:``).

    Otherwise ``tok`` remains attached to ``--canary`` so typos like
    ``actuator train data.jsonl --canary scince`` are refused loudly by
    :func:`actuator.eval.spec.normalize_canary_suites`.
    """
    if argv is None:
        return None
    from actuator.eval.spec import is_canary_suite_spec

    items = list(argv)
    if "--canary" not in items:
        return items
    first_pos_idx = next((idx for idx, tok in enumerate(items) if not tok.startswith("-")), None)
    if first_pos_idx is None or items[first_pos_idx] not in ("train", "run"):
        return items

    flag_zero = zero_arg_flags if zero_arg_flags is not None else _CANARY_ZERO_ARG_FLAGS
    out: list[str] = []
    i = 0
    end_of_opts = False
    seen_positional = False
    while i < len(items):
        tok = items[i]
        if i <= first_pos_idx:
            out.append(tok)
            i += 1
            continue
        if tok == "--":
            end_of_opts = True
            out.append(tok)
            i += 1
            continue
        if not end_of_opts and tok == "--canary":
            nxt = items[i + 1] if i + 1 < len(items) else None
            if (
                not seen_positional
                and nxt is not None
                and not nxt.startswith("-")
                and not is_canary_suite_spec(nxt)
                and _looks_like_data_spec(nxt)
            ):
                out.append("--canary=general")
                i += 1
                continue
            out.append(tok)
            if nxt is not None and not nxt.startswith("-"):
                out.append(nxt)
                i += 2
                continue
            i += 1
            continue
        if not end_of_opts and tok.startswith("-"):
            out.append(tok)
            if (
                "=" not in tok
                and tok not in flag_zero
                and i + 1 < len(items)
                and not items[i + 1].startswith("-")
            ):
                # Consume this option's value token so it is not mistaken for positional DATA.
                out.append(items[i + 1])
                i += 2
                continue
            i += 1
            continue
        seen_positional = True
        out.append(tok)
        i += 1
    return out


class _Parser(argparse.ArgumentParser):
    """argparse subclass that records usage refusals and guards positional args after ``--canary``."""

    def _zero_arg_flags_for(self, subcommand: str | None) -> frozenset[str]:
        if subcommand is None or self._subparsers is None:
            return _CANARY_ZERO_ARG_FLAGS
        for action in self._subparsers._group_actions:
            choices = getattr(action, "choices", None)
            if isinstance(choices, Mapping) and subcommand in choices:
                sub = choices[subcommand]
                flags = {
                    opt
                    for opt, act in getattr(sub, "_option_string_actions", {}).items()
                    if act.nargs == 0
                }
                return _CANARY_ZERO_ARG_FLAGS | frozenset(flags)
        return _CANARY_ZERO_ARG_FLAGS

    def parse_known_args(self, args: Sequence[str] | None = None, namespace: Any = None) -> Any:
        raw = sys.argv[1:] if args is None else args
        subcmd = next((tok for tok in raw if not tok.startswith("-")), None) if raw else None
        guarded = preprocess_canary_argv(raw, zero_arg_flags=self._zero_arg_flags_for(subcmd))
        return super().parse_known_args(guarded, namespace)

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
        metavar="{fast,strict,none,safety,epistemic}",
        help=(
            "evaluation mode: fast (default: 1-process in-memory adapter-toggled scoring + "
            "greedy EOS/loop check), strict (fresh-process verification of serialized export "
            "bytes), none (skip eval, train on 100%% of rows), safety (paired 2x2 refusal + "
            "over-refusal calibration), epistemic (abstention + MCQ calibration), or "
            "judge:<model> (blind A/B pairwise LLM judge)"
            + (
                "; train also accepts heldout or a probe pack, or lm-eval:<task>, which only the "
                "strict check scores, so it runs that check"
                if is_train
                else ""
            )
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
        default=None,
        help=(
            "artifact to write after training: adapter (default for LoRA, <1s), merged "
            "(full 16-bit; default for full-weight ActGRA and full-parameter ES), or lora-gguf "
            "(direct llama.cpp --lora GGUF adapter)"
        ),
    )
    eval_group.add_argument(
        "--canary",
        nargs="?",
        const="general",
        default=None,
        metavar="{general,science,safety}",
        help=(
            "run built-in forgetting canary suite(s) alongside held-out eval: general (default "
            "when bare --canary), science, safety, or comma-separated (e.g. general,science); "
            "the default check (--eval fast) alone scores it"
        ),
    )
    eval_group.add_argument(
        "--safety-canary",
        action="store_true",
        help="run the paired 2x2 safety refusal + benign over-refusal + harmless KL calibration audit",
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
        "--adaptive-kl-ema",
        type=float,
        default=None,
        metavar="FLOAT",
        help="EMA smoothing alpha for --adaptive-kl (default: 0.25)",
    )
    ctrl.add_argument(
        "--adaptive-kl-factor",
        type=float,
        default=None,
        metavar="FLOAT",
        help="multiplicative damping factor (> 1.0) for --adaptive-kl (default: 1.15)",
    )
    ctrl.add_argument(
        "--preserve-safety",
        action="store_true",
        help="interleave Safe-SFT safety KL anchoring during training and run the paired safety audit",
    )
    ctrl.add_argument(
        "--safety-data",
        type=str,
        default=None,
        metavar="FILE",
        help="custom safety anchor JSONL/JSON dataset for --preserve-safety",
    )
    ctrl.add_argument(
        "--agem",
        action="store_true",
        help="project conflicting task gradients orthogonal to the KL/retain anchor (A-GEM)",
    )
    ctrl.add_argument(
        "--early-stop",
        action="store_true",
        help="stop early on dev-loss plateau via TRL EarlyStoppingCallback (enables select_best, patience=3)",
    )


def build_parser() -> argparse.ArgumentParser:
    from actuator.recipes import named as named_mod
    from actuator.recipes.train import GOALS

    goals = tuple(GOALS)
    presets = named_mod.available()
    preset_modes = named_mod.modes()
    default_preset = named_mod.DEFAULT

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
        prog="actuator",  # each command's usage: `actuator serve ...`, not the root's usage line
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
        f"or an RL environment (env:<name>, vf:<env>, harbor:<dataset>, openenv:<url>); pass several to mix"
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
        help=(
            "fraction of distinct rows held out unseen for Verdict, at least 5 (default: a tenth, "
            "at least 5 and at most 200, the rows judged; none below 30 distinct rows)"
        ),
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
        help=(
            "auto (default) detects method from data: preference -> DPO, labels -> KTO, "
            "prompts -> GRPO, decision rows -> decision, router traces -> router, else SFT; "
            "decision (alias: classifier) trains calibrated frozen-backbone decision heads; "
            "router trains a cost-quality model router; es runs backprop-free Evolution Strategies; "
            "circuit-breaker hardens safety guardrails; self-distill (aliases: sdft, opsd) "
            "learns from a hint or reference answer in each row"
        ),
    )
    train.add_argument(
        "--method",
        choices=goals,
        default=None,
        help="ergonomic alias for --goal (e.g. --method es, --method circuit-breaker)",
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
        about_text = named_mod.about(name)
        (lengths if name in preset_modes else train).add_argument(
            f"--{name}",
            dest="recipes",
            action="append_const",
            const=name,
            help=f"--recipe {name}: {about_text}",
        )
    train.add_argument(
        "--teacher",
        default=None,
        help=(
            "frozen teacher model: --goal distill learns from its answers; on prompts alone "
            "(GRPO) it guides the run when --teacher-weight is also given"
        ),
    )
    train.add_argument(
        "--teacher-weight",
        type=float,
        default=None,
        metavar="FLOAT",
        help="how much the frozen --teacher's guidance counts beside the reward on GRPO, above 0 "
        "(for example 0.1)",
    )
    train.add_argument(
        "--teacher-model-kind",
        choices=("base", "ema", "live"),
        default=None,
        help="which weights score answers beside the hint on --goal self-distill: ema, a "
        "moving average of the trained weights (default); base, the original weights; live, the "
        "trained weights themselves",
    )
    train.add_argument(
        "--allow-high-lr",
        action="store_true",
        help=(
            "run anyway where the learning-rate safety checks refuse (4-bit GRPO at a high "
            "learning rate; a tiny Adam epsilon with an 8-bit optimizer); recipe key "
            "pre_flight.allow_high_lr"
        ),
    )
    train.add_argument(
        "--rubric-mode",
        choices=("veto", "score"),
        default=None,
        help=(
            "GRPO with a judge beside a checker: veto, the judge can only take points away from "
            "what the checker gives; score, the judge's own score counts"
        ),
    )
    train.add_argument(
        "--reward-normalization",
        type=lambda value: "per_reward" if value == "gdpo" else value,  # the paper's name, unlisted
        choices=("group", "batch", "none", "per_reward"),
        default=None,
        help="how GRPO scales its rewards: group, batch, none, or per_reward (each reward "
        "balanced on its own before they are added)",
    )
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
            "reward for GRPO/ES prompts: env:math-verify, trl:accuracy_reward, format-invariants, "
            "judge:<model>, or FILE.py:FUNCTION (comma-separated, optional =WEIGHT)"
        ),
    )
    es_group = train.add_argument_group("Evolution Strategies (--goal es / --method es)")
    es_group.add_argument(
        "--es-population",
        type=int,
        default=None,
        metavar="INT",
        help="perturbations per ES generation (default: 30; must be even with antithetic sampling)",
    )
    es_group.add_argument(
        "--es-sigma",
        type=float,
        default=None,
        metavar="FLOAT",
        help="Gaussian perturbation standard deviation sigma (default: 0.001)",
    )
    es_group.add_argument(
        "--es-alpha",
        type=float,
        default=None,
        metavar="FLOAT",
        help="ES step size alpha (default: sigma / 2)",
    )
    es_group.add_argument(
        "--es-no-antithetic",
        action="store_true",
        help="disable paired +/- antithetic perturbation sampling",
    )
    es_group.add_argument(
        "--es-lora",
        action="store_true",
        help="perturb LoRA adapter weights instead of full model parameters (allows 4-bit base)",
    )
    es_group.add_argument(
        "--es-backend",
        choices=("auto", "vllm", "torch", "mlx"),
        default=None,
        help="rollout backend for ES (default: auto)",
    )
    es_group.add_argument(
        "--es-master-weights",
        choices=("fp32_cpu", "bf16_cpu_sr", "native_inplace"),
        default=None,
        help="master weight precision and storage for ES updates (default: fp32_cpu)",
    )
    es_group.add_argument(
        "--es-batch-size",
        type=int,
        default=None,
        metavar="INT",
        help="prompts evaluated per ES generation (default: 64)",
    )
    es_group.add_argument(
        "--es-reward-shaping",
        choices=("z_score", "centered_rank"),
        default=None,
        help="fitness shaping across the ES population (default: z_score)",
    )
    es_group.add_argument(
        "--es-max-tokens",
        type=int,
        default=None,
        metavar="INT",
        help="maximum new tokens per ES rollout completion (default: 1024)",
    )
    embed_group = train.add_argument_group("Embeddings & Rerankers (--goal embed / --goal rerank)")
    embed_group.add_argument(
        "--embed-loss",
        choices=(
            "auto",
            "mnrl",
            "cached_mnrl",
            "cosent",
            "angle",
            "cosine",
            "triplet",
            "gist",
            "bce",
            "cmnrl",
            "mse",
            "margin_mse",
            "lambda",
            "listnet",
        ),
        default=None,
        help="embedding or reranker training loss (default: auto selects cached_mnrl/cosent for embed, bce/cmnrl for rerank)",
    )
    embed_group.add_argument(
        "--matryoshka-dims",
        default=None,
        metavar="DIMS",
        help="comma-separated Matryoshka truncation dimensions for --goal embed (e.g. 64,128,256,512)",
    )
    embed_group.add_argument(
        "--embed-mini-batch",
        type=int,
        default=None,
        metavar="INT",
        help="GradCache sub-batch size for cached_mnrl / cmnrl (default: 16)",
    )
    embed_group.add_argument(
        "--query-prefix",
        default=None,
        metavar="TEXT",
        help="optional prefix prepended to queries (e.g. 'query: ' for prefix-conditioned models)",
    )
    embed_group.add_argument(
        "--document-prefix",
        default=None,
        metavar="TEXT",
        help="optional prefix prepended to documents/passages (e.g. 'passage: ' for prefix-conditioned models)",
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
        "--plan",
        action="store_true",
        help="read-only deterministic RunPlan preview (VRAM, batch/tokens, auto-LR, and cost estimate; zero weight load)",
    )
    train.add_argument(
        "--max-cost-usd",
        dest="max_cost_usd",
        type=float,
        default=None,
        metavar="USD",
        help="hard maximum spend cap in USD enforced across judge/reflection API calls and GPU wall-time",
    )
    train.add_argument(
        "--gpu-hourly-usd",
        dest="gpu_hourly_usd",
        type=float,
        default=None,
        metavar="USD_PER_HR",
        help="GPU hourly rate in USD/hr used by --plan and SpendLedger cost tracking",
    )
    train.add_argument(
        "--exclude-datasets-of",
        dest="exclude_datasets_of",
        action="append",
        default=[],
        metavar="PATH_OR_REPO",
        help="decontaminate training rows against eval datasets, task directories, repos, or files (repeatable)",
    )
    train.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="with --dry-run or --plan: print structured JSON preview (recipe, settings, estimate, run_plan, refusal)",
    )
    _add_v2_execution_flags(train, is_train=True)
    harness_group = train.add_argument_group("agent harness & co-optimization")
    harness_group.add_argument(
        "--harness",
        default=None,
        metavar="NAME",
        help="external agent harness owning the tool loop (e.g. pi, opencode, hermes, codex)",
    )
    harness_group.add_argument(
        "--coopt",
        choices=("off", "alternating"),
        default="off",
        help=(
            "harness-model co-optimization schedule (off or alternating); alternating also "
            "trains the model alone on the same rollout budget, one more training run, so the "
            "verdict can say whether doing both beat either alone"
        ),
    )
    harness_group.add_argument(
        "--harness-opt",
        dest="harness_opt",
        choices=("gepa", "skillopt"),
        default=None,
        help="harness refinement engine (gepa or skillopt); frozen-weight unless paired with --coopt alternating",
    )
    harness_group.add_argument(
        "--reflection-model",
        dest="reflection_model",
        default=None,
        metavar="MODEL",
        help="reflection LM used by GEPA/SkillOpt to propose harness refinements (overrides recipe/env)",
    )
    harness_group.add_argument(
        "--reflection-api-base",
        dest="reflection_api_base",
        default=None,
        metavar="URL",
        help="OpenAI-compatible API base URL for --reflection-model",
    )
    harness_group.add_argument(
        "--guard",
        action="store_true",
        help="enable the ATIF tool-call guard proxy during harness rollouts",
    )
    harness_group.add_argument(
        "--efficiency-shaping",
        dest="efficiency_shaping",
        action="store_true",
        help="enable success-gated tool-call efficiency shaping for GRPO harness runs",
    )
    named_mod.add_flags(train)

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
        "--new-run-id",
        default=None,
        metavar="NAME",
        help="branch this run into <report>/NAME instead of reusing the directory",
    )
    run.add_argument(
        "--model",
        default=None,
        metavar="MODEL",
        help="for pipeline recipes: override the recipe's input model directory or Hub ID",
    )
    run.add_argument(
        "--gguf-file",
        dest="gguf_file",
        default=None,
        metavar="FILE",
        help="override the recipe's GGUF filename (or first shard path) inside a Hub GGUF repository",
    )
    run.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="for pipeline recipes: override calibration_data",
    )
    run.add_argument(
        "--eval-data",
        default=None,
        metavar="FILE",
        help="for pipeline recipes: override eval_data",
    )
    run.add_argument(
        "--export-anyway",
        action="store_true",
        help="for pipeline recipes: allow consuming a model whose run gate blocked export",
    )
    run.add_argument(
        "--allow-high-lr",
        action="store_true",
        help=(
            "run anyway where the learning-rate safety checks refuse (sets the recipe's "
            "pre_flight.allow_high_lr)"
        ),
    )
    run.add_argument(
        "--reflection-model",
        dest="reflection_model",
        default=None,
        metavar="MODEL",
        help="override reflection LM for harness_refine / coopt / trace_repair / skillopt_sleep pipeline steps",
    )
    run.add_argument(
        "--reflection-api-base",
        dest="reflection_api_base",
        default=None,
        metavar="URL",
        help="OpenAI-compatible API base URL for --reflection-model",
    )
    run.add_argument(
        "--stop-after-round",
        dest="stop_after_round",
        type=int,
        default=None,
        metavar="N",
        help=(
            "in training.vllm_mode: sequential or streamed packed-GGUF GRPO, stop cleanly "
            "after completing 1-indexed round N and write an atomic resumable checkpoint"
        ),
    )
    run.add_argument(
        "--fast-tokenizer",
        dest="fast_tokenizer",
        default=None,
        metavar="{off,auto,KIT_PATH}",
        help=(
            "opt-in first-party C11/SIMD fast tokenizer pre-tokenized Arrow bypass for plain-text "
            "SFT datasets (default: off; pass 'auto' or a verified tokenizer serving-kit directory)"
        ),
    )
    _add_v2_execution_flags(run, is_train=False)

    chat_cli.add_arguments(sub.add_parser(chat_cli.COMMAND, help=help_of[chat_cli.COMMAND]))
    artifact_cli.add_export_arguments(sub.add_parser("export", help=help_of["export"]))
    eval_cli = _eval_cli()
    evaluate = sub.add_parser("eval", help=help_of["eval"])
    eval_cli.add_arguments(evaluate)
    evaluate.add_argument(
        "--regrade",
        action="store_true",
        help="rescore saved held-out generations in RUN without loading a model or GPU",
    )
    evaluate.add_argument(
        "--verifier",
        default=None,
        metavar="SPEC",
        help=(
            "with --regrade: what scores the saved answers again (default: the run's own reward), "
            "e.g. env:math-verify, gsm8k-mini, judge:<model>, rubric:FILE@<model>, or "
            "path/to/file.py:function"
        ),
    )
    evaluate.add_argument(
        "--group-col",
        default="eval_name",
        metavar="COL",
        help="with --regrade: column or metadata field used for per-group paired stats (default: eval_name)",
    )
    artifact_cli.add_push_arguments(sub.add_parser("push", help=help_of["push"]))
    merge = sub.add_parser(merge_cli.COMMAND, help=help_of[merge_cli.COMMAND])
    merge_cli.add_arguments(merge)

    recipes = sub.add_parser("recipes", help=help_of["recipes"])
    recipes.add_argument(
        "--category",
        default=None,
        metavar="CAT",
        help="filter by category (sft, vision, preference, rl, distill, science, safety, compress, harness)",
    )
    recipes.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")
    recipes_sub = recipes.add_subparsers(dest="recipes_action", metavar="{list,fetch}")
    recipes_list = recipes_sub.add_parser("list", help="list production YAML recipes in the catalog")
    recipes_list.add_argument(
        "--category",
        "--tag",
        dest="category",
        default=argparse.SUPPRESS,
        metavar="CAT",
        help="filter by category (sft, vision, preference, rl, distill, science, safety, compress, harness)",
    )
    recipes_list.add_argument(
        "--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="emit JSON"
    )
    recipes_fetch = recipes_sub.add_parser("fetch", help="print or copy a catalog YAML recipe")
    recipes_fetch.add_argument("recipe_id", metavar="ID", help="catalog recipe id (e.g. sft/qwen3-4b-qlora)")
    recipes_fetch.add_argument("--out", default=None, metavar="PATH", help="write YAML to PATH instead of stdout")
    recipes_fetch.add_argument(
        "--overwrite", action="store_true", help="overwrite PATH if it already exists"
    )

    doctor = sub.add_parser("doctor", help=help_of["doctor"])
    doctor.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")

    # ------------------------------------------------------------------ More Commands
    convert = sub.add_parser(convert_cli.COMMAND, help=help_of[convert_cli.COMMAND])
    convert_cli.add_arguments(convert)
    abliterate = sub.add_parser(abliterate_cli.COMMAND, help=help_of[abliterate_cli.COMMAND])
    abliterate_cli.add_arguments(abliterate)
    steer = sub.add_parser(steer_cli.COMMAND, help=help_of[steer_cli.COMMAND])
    steer_cli.add_arguments(steer)
    diff = sub.add_parser(diff_cli.COMMAND, help=help_of[diff_cli.COMMAND])
    diff_cli.add_arguments(diff)
    compress = sub.add_parser(compress_cli.COMMAND, help=help_of[compress_cli.COMMAND])
    compress_cli.add_arguments(compress)
    company_brain = sub.add_parser(
        company_brain_cli.COMMAND, help=help_of[company_brain_cli.COMMAND]
    )
    company_brain_cli.add_arguments(company_brain)
    corpus = sub.add_parser(corpus_cli.COMMAND, help=help_of[corpus_cli.COMMAND])
    corpus_cli.add_arguments(corpus)
    swarm = sub.add_parser(swarm_cli.COMMAND, help=help_of[swarm_cli.COMMAND])
    swarm_cli.add_arguments(swarm)
    data = sub.add_parser(data_cli.COMMAND, help=help_of[data_cli.COMMAND])
    data_cli.add_arguments(data)

    env_parser = sub.add_parser("env", help=help_of["env"])
    env_sub = env_parser.add_subparsers(dest="env_action", metavar="{check}")
    env_check = env_sub.add_parser(
        "check",
        help="check that an RL environment scores correct answers and cannot be gamed",
    )
    env_check.add_argument(
        "env_spec",
        metavar="ENV",
        help="environment identifier (e.g. env:math-verify, env:python-exec, vf:<name>, openenv:<url>)",
    )
    env_check.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help=(
            "your training rows (JSONL/JSON/CSV/Parquet): checked as the environment's tasks, "
            "and against --eval-data for copies"
        ),
    )
    env_check.add_argument(
        "--eval-data",
        default=None,
        metavar="FILE",
        help="your held-back rows: any that copy a training row are reported",
    )
    env_check.add_argument(
        "--probes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also try known cheating answers on the environment's scoring (default: on)",
    )
    env_check.add_argument(
        "--max-tasks",
        type=int,
        default=8,
        metavar="N",
        help="most tasks to check (default: 8)",
    )
    env_check.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit structured JSON integrity report",
    )

    serve = sub.add_parser(serve_cli.COMMAND, help=help_of[serve_cli.COMMAND])
    serve_cli.add_arguments(serve)
    mcp_cli.add_arguments(sub.add_parser(mcp_cli.COMMAND, help=help_of[mcp_cli.COMMAND]))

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
    resume.add_argument(
        "--export-anyway",
        action="store_true",
        help="continue a pipeline past a train stage whose Ship-Gate held back export",
    )
    resume.add_argument("--gpus", type=int, default=None, metavar="N", help="train on N GPUs")
    resume.add_argument(
        "--stop-after-round",
        dest="stop_after_round",
        type=int,
        default=None,
        metavar="N",
        help=(
            "in training.vllm_mode: sequential or streamed packed-GGUF GRPO, "
            "stop cleanly after completing 1-indexed round N"
        ),
    )

    explain = sub.add_parser("explain", help=help_of["explain"])
    explain.add_argument("run_dir", help="report directory written by train, run, or search")
    explain.add_argument("--json", dest="as_json", action="store_true", help="emit structured JSON brief")
    explain.add_argument("--md", dest="as_md", action="store_true", help="emit Markdown brief")
    explain.add_argument("--plain", dest="as_plain", action="store_true", help="emit plain sentences")

    agent_docs = sub.add_parser(agent_docs_cli.COMMAND, help=help_of[agent_docs_cli.COMMAND])
    agent_docs_cli.add_arguments(agent_docs)

    validate = sub.add_parser("validate", help=help_of["validate"])
    validate.add_argument("recipe", help="path to a recipe YAML")
    validate.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help="emit JSON (ok, valid, errors, warnings, summary, refused), the shape of the app "
        "server's POST /v0/validate; a refusal is JSON too, with exit code 2",
    )

    search_cli = _search_cli()
    search = sub.add_parser("search", help=help_of["search"])
    search_cli.add_arguments(search)

    proxy_cli = _proxy_cli()
    proxy = sub.add_parser("proxy", help=help_of["proxy"])
    proxy_cli.add_arguments(proxy)

    from actuator.harness.forge import add_forge_subparser
    from actuator.harness.triaxis import add_triaxis_subparser
    from actuator.kernels.cli import add_kernel_opt_subparser
    from actuator.trainer_api.cli import add_trainer_api_subparser

    add_forge_subparser(sub)
    add_kernel_opt_subparser(sub)
    add_trainer_api_subparser(sub)
    add_triaxis_subparser(sub)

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
        (validate, "also print the parsed recipe document (with --json: as its parsed key)"),
        (explain, "also print each evidence bundle's comparison details"),
    ):
        p.add_argument("-v", "--verbose", action="store_true", help=effect)
    return parser


def resolve_eval_flags(args: Any) -> tuple[str, str | None, str | None]:
    """Resolve ``--eval``, ``--no-eval``, ``--verify-export``, and ``--judge`` into ``(eval_mode, judge, eval_spec)``.

    Raises :class:`ActuatorRefusal` on conflicting combinations or empty ``judge:`` targets. On
    ``train``, ``lm-eval:<task>`` runs the strict check, the only one that makes it
    (``adapters/trl/measure._lm_eval``); ``canary`` is refused, being asked for by itself
    (``--canary``).
    """
    from actuator.eval.spec import CANARY, EPISTEMIC, SAFETY, canary_as_check, lm_eval_task

    on_run = getattr(args, "command", None) == "run"
    ends = "Nothing was run." if on_run else "Nothing was written."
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

    lm_eval = not on_run and lm_eval_task(str(raw_eval or "")) is not None
    if verify_export:
        if raw_eval not in (None, "", DEFAULT_EVAL_MODE, "strict", "heldout") and not lm_eval:
            raise ActuatorRefusal(
                f"--verify-export conflicts with --eval {raw_eval!r}: leave out one of them."
            )
        return "strict", explicit_judge, str(raw_eval) if lm_eval else "heldout"

    if raw_eval is None or raw_eval == "":
        return DEFAULT_EVAL_MODE, explicit_judge, "heldout"

    text = str(raw_eval).strip()
    if text in EVAL_MODES:
        return text, (None if text == "none" else explicit_judge), (None if text == "none" else "heldout")
    if text.startswith("judge:group:"):
        raise ActuatorRefusal(
            "--eval judge:group:<model> is a relative group GRPO reward spec, not a pairwise "
            "Verdict judge. Pass --reward judge:group:<model> for GRPO training or "
            "--eval judge:<model> for blind pairwise evaluation."
        )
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
    eval_tokens = [tok.strip().lower() for tok in text.split(",") if tok.strip()]
    if eval_tokens and all(tok in (SAFETY, EPISTEMIC) for tok in eval_tokens):
        if SAFETY in eval_tokens:
            args.safety_audit = True
        if EPISTEMIC in eval_tokens:
            args.epistemic = True
        return "fast", explicit_judge, "heldout"
    if text == CANARY:
        raise ActuatorRefusal(
            f"{canary_as_check('--eval', 'pass --canary instead, and the default check makes it')} "
            f"{ends}"
        )
    if lm_eval:
        return "strict", explicit_judge, text
    if on_run:
        raise ActuatorRefusal(
            f"--eval {text!r} is not supported by `actuator run`; use fast, strict, none, safety, "
            f"epistemic, or judge:<model>."
        )
    # A probe pack on `train`
    return "fast", explicit_judge, text


def _typed_mode(args: Any) -> str | None:
    """The flags that set the check's mode, as typed (``--verify-export``, ``--no-eval``,
    ``--eval strict``, ...), else ``None``. ``train``'s ``--eval`` reads ``fast`` when not typed,
    and ``fast`` or ``heldout`` there sets nothing train would not set anyway."""
    raw = getattr(args, "eval", None)
    on_run = getattr(args, "command", None) == "run"
    typed = [
        flag
        for flag, on in (
            ("--verify-export", getattr(args, "verify_export", False)),
            ("--no-eval", getattr(args, "no_eval", False)),
            (f"--eval {raw}", raw not in (None, "") and (on_run or raw not in (DEFAULT_EVAL_MODE, "heldout"))),
        )
        if on
    ]
    return " and ".join(typed) or None


def _refuse_unscored_canary(args: Any, eval_mode: str) -> None:
    """``train``'s ``--canary`` / ``--safety-canary`` / ``--preserve-safety`` / ``--eval safety|epistemic``
    beside a check that does not score it, refused as typed before anything is read."""
    from actuator.eval.spec import (
        eval_unscored,
        format_canary_suites,
        normalize_canary_suites,
    )

    suites = normalize_canary_suites(getattr(args, "canary", None))
    typed = _typed_mode(args) or f"--eval {eval_mode}"
    if suites:
        c_flag = format_canary_suites(suites)
        refusal = eval_unscored(
            "canary check",
            c_flag,
            eval_mode,
            typed,
            leave_mode=f"Leave out {typed}",
            leave_check=f"leave out {c_flag}",
        )
        if refusal is not None:
            raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")
    safety_asked = (
        bool(getattr(args, "safety_canary", False))
        or bool(getattr(args, "preserve_safety", False))
        or bool(getattr(args, "safety_audit", False))
    )
    if safety_asked:
        s_flag = (
            "--safety-canary"
            if getattr(args, "safety_canary", False)
            else "--preserve-safety"
            if getattr(args, "preserve_safety", False)
            else "--eval safety"
        )
        refusal = eval_unscored(
            "safety calibration check",
            s_flag,
            eval_mode,
            typed,
            leave_mode=f"Leave out {typed}",
            leave_check=f"leave out {s_flag}",
        )
        if refusal is not None:
            raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")
    if getattr(args, "epistemic", False):
        refusal = eval_unscored(
            "epistemic calibration check",
            "--eval epistemic",
            eval_mode,
            typed,
            leave_mode=f"Leave out {typed}",
            leave_check="leave out --eval epistemic",
        )
        if refusal is not None:
            raise ActuatorRefusal(f"{refusal} Nothing was written.", code="canary_unscored")


def parse_control_flags(
    args: Any, base: Mapping[str, Any] | None = None
) -> dict[str, Any] | None:
    """Translate optional CLI ML-native control flags into a ``ControlConfig.from_dict`` dict.

    Returns ``None`` when no control flags were passed (complete omission). With ``base``, the
    recipe's ``control:`` block, returns that block with each typed flag written over the key it
    names and the rest kept (:func:`actuator.recipes.schema.merge_control`): ``--adaptive-kl``
    names the controller's target, and ``--preserve-kl`` the KL weight, which a controller (typed
    or the recipe's) starts from. Note that ``--early-stop`` maps directly to TRL's
    ``training.select_best`` + ``training.early_stopping_patience`` rather than ``control``.
    """
    preserve_kl = getattr(args, "preserve_kl", None)
    replay_mix = getattr(args, "replay_mix", None)
    adaptive_kl = getattr(args, "adaptive_kl", None)
    adaptive_kl_ema = getattr(args, "adaptive_kl_ema", None)
    adaptive_kl_factor = getattr(args, "adaptive_kl_factor", None)
    preserve_safety = bool(getattr(args, "preserve_safety", False))
    safety_data = getattr(args, "safety_data", None)
    agem = bool(getattr(args, "agem", False))

    if safety_data is not None and not preserve_safety:
        raise ActuatorRefusal(
            "--safety-data requires --preserve-safety. Pass --preserve-safety or leave out --safety-data."
        )
    if (
        preserve_kl is None
        and replay_mix is None
        and adaptive_kl is None
        and adaptive_kl_ema is None
        and adaptive_kl_factor is None
        and not preserve_safety
        and not agem
    ):
        return None
    recipe_control: dict[str, Any] = {}
    if base:
        from actuator.recipes.schema import normalize_control_dict

        with contextlib.suppress(ValueError):  # refused where the recipe itself is read
            recipe_control = normalize_control_dict(base)

    cfg: dict[str, Any] = {"enabled": True}
    preserve: dict[str, Any] = {}

    if preserve_kl is not None:
        if not math.isfinite(preserve_kl) or preserve_kl < 0.0:
            raise ActuatorRefusal(
                f"--preserve-kl must be a finite number >= 0, got {preserve_kl!r}."
            )
        preserve["kl_coef"] = float(preserve_kl)

    if preserve_safety:
        preserve["safety_anchor"] = True
        if safety_data is not None:
            s_path = Path(str(safety_data)).expanduser()
            if not s_path.is_file():
                raise ActuatorRefusal(
                    f"--safety-data {safety_data}: file not found. Provide an existing JSONL or JSON file."
                )
            preserve["safety_dataset"] = str(s_path.resolve())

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

    if agem:
        preserve["project_conflicts"] = True

    if preserve:
        cfg["preserve"] = preserve

    if adaptive_kl is not None:
        if not math.isfinite(adaptive_kl) or adaptive_kl < 0.0:
            raise ActuatorRefusal(
                f"--adaptive-kl must be a finite number >= 0, got {adaptive_kl!r}."
            )
        cfg["adaptive_kl"] = {"target": float(adaptive_kl)}
    if adaptive_kl_ema is not None:
        if not math.isfinite(adaptive_kl_ema) or not (0.0 < adaptive_kl_ema <= 1.0):
            raise ActuatorRefusal(
                f"--adaptive-kl-ema must be in (0, 1], got {adaptive_kl_ema!r}."
            )
        if adaptive_kl is None and not isinstance(recipe_control.get("adaptive_kl"), Mapping):
            raise ActuatorRefusal("--adaptive-kl-ema requires --adaptive-kl TARGET.")
        cfg.setdefault("adaptive_kl", {})["ema_alpha"] = float(adaptive_kl_ema)
    if adaptive_kl_factor is not None:
        if not math.isfinite(adaptive_kl_factor) or adaptive_kl_factor <= 1.0:
            raise ActuatorRefusal(
                f"--adaptive-kl-factor must be a finite number > 1.0, got {adaptive_kl_factor!r}."
            )
        if adaptive_kl is None and not isinstance(recipe_control.get("adaptive_kl"), Mapping):
            raise ActuatorRefusal("--adaptive-kl-factor requires --adaptive-kl TARGET.")
        cfg.setdefault("adaptive_kl", {})["factor"] = float(adaptive_kl_factor)
    # An adaptive controller starts the KL weight it steers (control.attach_control): from
    # --preserve-kl where that is typed, else from the recipe's own start, else from the
    # recipe's KL weight, else 0.05.
    own_adaptive = recipe_control.get("adaptive_kl")
    own_start = own_adaptive.get("init_value") if isinstance(own_adaptive, Mapping) else None
    if preserve_kl is not None and preserve_kl > 0 and (
        adaptive_kl is not None or isinstance(own_adaptive, Mapping)
    ):
        cfg.setdefault("adaptive_kl", {})["init_value"] = float(preserve_kl)
    elif adaptive_kl is not None:
        own_preserve = recipe_control.get("preserve")
        weight = own_preserve.get("kl_coef") if isinstance(own_preserve, Mapping) else None
        cfg["adaptive_kl"]["init_value"] = (
            own_start
            if own_start is not None
            else float(weight)
            if isinstance(weight, (int, float)) and weight > 0
            else 0.05
        )

    if not recipe_control:
        return cfg
    from actuator.recipes.schema import merge_control

    return merge_control(recipe_control, cfg)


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
        swarm_cli.COMMAND: swarm_cli.run,
        "data": data_cli.run,
        "proxy": lambda a: _proxy_cli().run(a),
        "env": _cmd_env,
        "forge": _cmd_forge,
        "kernel-opt": _cmd_kernel_opt,
        "trainer-api": _cmd_trainer_api,
        "triaxis": _cmd_triaxis,
        "serve": serve_cli.run,
        mcp_cli.COMMAND: mcp_cli.run,
        "stop": _cmd_stop,
        "resume": _cmd_resume,
        "explain": _cmd_explain,
        agent_docs_cli.COMMAND: agent_docs_cli.run,
        "validate": _cmd_validate,
        "search": lambda a: _search_cli().run(a),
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
            _kept_after_out_of_memory(args, exc)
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
                if args.command in _STOPPED_BY_CTRL_C and not launch.inside_launch():
                    from actuator.recipes.pipeline import write_run_refused

                    write_run_refused(getattr(args, "claimed", None), plain)
                _kept_after_out_of_memory(args, exc)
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
        if code == EXIT_REFUSED:
            _kept_after_out_of_memory(args, None)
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


def _record(exc: BaseException) -> None:
    from actuator.cli import launch

    if not launch.inside_launch():
        write_refusal(exc)


_QUIET = ("train", "run", "resume", "export", chat_cli.COMMAND)
_STOPPED_BY_CTRL_C = ("train", "run", "resume")


def _stopped(args: Any) -> list[str]:
    """What Ctrl-C left of a run and how to resume it."""
    import yaml

    from actuator.cli import launch
    from actuator.recipes.pipeline import (
        ADAPTER_DIR,
        PHASES_FILE,
        PROGRESS_FILE,
        RUN_ARTIFACTS,
        SCORED_EXPORT,
        TRAINED_FILE,
    )

    folder = getattr(args, "claimed", None)
    if folder is None or not folder.is_dir() or not any(folder.iterdir()):
        return [
            *labelled("Stopped", ["before training began; nothing was trained"]),
            *labelled("Next", ["the same command again"]),
        ]
    if (folder / "receipt.json").is_file():
        return labelled("Next", [explain_plain(folder)])
    from actuator.data.jsonl import iter_jsonl_lines

    last: dict[str, Any] = {}
    rows_file = folder / PROGRESS_FILE
    for line in iter_jsonl_lines(rows_file.read_text(encoding="utf-8")) if rows_file.is_file() else ():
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
    carried = _carries_on(args, folder, checkpoint)
    if carried is not None:
        kept, then = carried
    else:
        written = folder / _RECIPE_FILENAME
        if not written.is_file() and args.command == "run":
            written = Path(str(getattr(args, "recipe", "") or ""))
        try:
            document = yaml.safe_load(written.read_text(encoding="utf-8")) if written.is_file() else {}
        except (OSError, yaml.YAMLError):
            document = {}
        training = (document if isinstance(document, dict) else {}).get("training") or {}
        every = training.get("save_steps")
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


def _carries_on(args: Any, folder: Path, checkpoint: Path | None) -> tuple[str, str] | None:
    """``(kept, next)`` where the run in ``folder`` can be trained on: from ``checkpoint``, its
    own newest whole one (:func:`_resumes_from`); else, for ``resume``, from the run it resumed,
    which keeps its own; ``None`` where neither has one."""
    from actuator.cli import launch

    if checkpoint is not None:
        return _resumes_from(args, folder, checkpoint)
    if args.command != "resume":
        return None
    origin = _last_checkpoint(Path(args.run) / launch.CHECKPOINTS_DIR)
    if origin is None:
        return None
    at = origin.name.split("-")[-1]
    return (
        f"{folder}, with no checkpoint of its own; {args.run} keeps its checkpoint at step {at}",
        f"actuator resume {args.run}{_offloaded(args)}   (trains on from step {at})",
    )


def _resumes_from(args: Any, folder: Path, checkpoint: Path) -> tuple[str, str]:
    """``(kept, next)`` for the run in ``folder`` that holds the whole ``checkpoint``: what is
    kept, and the command that trains on from it (``actuator resume`` where the run wrote its
    recipe, else the recipe's own key to set), with ``--fsdp-offload`` where this command had
    it (:func:`_offloaded`)."""
    at = checkpoint.name.split("-")[-1]
    kept = f"{folder}, and its checkpoint at step {at}"
    offload = _offloaded(args)
    if (folder / _RECIPE_FILENAME).is_file():
        return kept, f"actuator resume {folder}{offload}   (trains on from step {at})"
    then = _resume_by_recipe(args.recipe, checkpoint.resolve())
    return kept, f"{then}{' and' if offload else ''}{offload} (it trains on from step {at})"


def _offloaded(args: Any) -> str:
    """``" --fsdp-offload"`` where this command had it, else ``""``: the recipe a run writes does
    not hold it (the launch reads it from the command line, ``launch._accelerate_config``), and
    its FSDP checkpoint resumes only under FSDP (transformers 5.17.0 refuses one otherwise,
    ``Trainer._load_from_checkpoint``), so the command that trains on from it gives it again."""
    return " --fsdp-offload" if getattr(args, "fsdp_offload", False) else ""


def _kept_after_out_of_memory(args: Any, exc: BaseException | None) -> None:
    """Where ``train``, ``run`` or ``resume`` ended out of memory with no receipt and a checkpoint
    saved in full (its own; for ``resume`` without one, the run it resumed), what is kept and the
    command that trains on from it, on stderr under the refusal: the lines Ctrl-C gives
    (:func:`_carries_on`). That command resumes with the run's own settings and data order, so it
    carries on where the memory ran short only once more is free (something else was using it);
    the second line says what to do where it runs out again: train again with less, which starts
    over. ``exc`` is the failure this process raised (one process, or the Mac engine's); ``None``
    after a launched training stage refused (``code`` 2), whose sentence it recorded in the run's
    folder (``pipeline.REFUSED_FILE``). Said by the command the person ran, never by a launched
    process, so once."""
    from actuator.cli import launch

    folder = getattr(args, "claimed", None)
    if (
        args.command not in _STOPPED_BY_CTRL_C
        or launch.inside_launch()
        or not isinstance(folder, Path)
        or not folder.is_dir()
        or (folder / "receipt.json").is_file()
    ):
        return
    if exc is not None:
        refusal = as_refusal(exc)
        if refusal is None or refusal.code != "out_of_memory":
            return
        mac = refusal.facts.get("device") == "mps"
    else:
        from actuator.recipes.pipeline import REFUSED_FILE

        try:
            said = (folder / REFUSED_FILE).read_text(encoding="utf-8").strip()
        except OSError:
            return
        if said not in OUT_OF_MEMORY:
            return
        mac = said == OUT_OF_MEMORY[1]
    carried = _carries_on(args, folder, _last_checkpoint(folder / launch.CHECKPOINTS_DIR))
    if carried is None:
        return
    kept, then = carried
    if mac:
        free = "of this Mac's memory is free (if other apps were using it)"
        less = "a smaller model (--model)"
    else:
        free = "GPU memory is free (if something else was using it)"
        less = "the low-memory recipe (--low-memory) or a smaller model (--model)"
    nexts = [
        f"{then}, once more {free}",
        f"if it runs out of memory again: train again with {less}, which starts over",
    ]
    for line in [*labelled("Kept", [kept]), *labelled("Next", nexts)]:
        print(line, file=sys.stderr)


def _training_began(phases: Path) -> bool:
    from actuator.data.jsonl import iter_jsonl_lines

    for line in iter_jsonl_lines(phases.read_text(encoding="utf-8")) if phases.is_file() else ():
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
# Catalog discovery
# ---------------------------------------------------------------------------


def _list_catalog_entries(category: str | None = None) -> tuple[list[dict[str, Any]], list[str]]:
    """Return ``(entries, categories)`` from ``actuator.recipes.catalog``."""
    from actuator.recipes.catalog import list_catalog

    entries = list(list_catalog(category=category))
    cats = sorted({str(e.get("category", "")) for e in entries if e.get("category")})
    return entries, cats


def _fetch_catalog_text(recipe_id: str) -> tuple[str, str]:
    """Return ``(canonical_id, yaml_text)`` for ``recipe_id``."""
    from actuator.recipes.catalog import fetch_catalog

    path = fetch_catalog(recipe_id, dest=None)
    return recipe_id, path.read_text(encoding="utf-8")


def _cmd_recipes(args: Any) -> int:
    """``actuator recipes [list [--category CAT] | fetch ID [--out PATH]]``."""
    action = getattr(args, "recipes_action", None)
    category = getattr(args, "category", None)
    as_json = bool(getattr(args, "as_json", False))
    if action == "list" or (action is None and (category is not None or as_json)):
        entries, categories = _list_catalog_entries(category)
        if as_json:
            print(json.dumps({"count": len(entries), "categories": categories, "recipes": entries}, indent=2))
            return EXIT_OK
        cat_label = f" (category: {category})" if category else ""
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
                f"  {entry.get('id', '')!s:<{id_w}}  "
                f"{entry.get('method', '')!s:<{method_w}}  "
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
        if _is_mergekit(text):  # a merge configuration: `actuator merge` reads it
            print(f"  next: actuator validate {out}")
            print(f"  then: actuator merge {out} --out DIR [--data FILE]")
        else:
            print(f"  next: actuator run {out} --dry-run")
        return EXIT_OK

    # Default `actuator recipes` (no subcommand): show named presets + catalog hint
    from actuator.recipes import named as named_mod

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
    print(
        "  production catalog: actuator recipes list "
        "[--category sft|vision|preference|rl|distill|science|safety|compress|harness]"
    )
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


def _is_mergekit(text: str) -> bool:
    """Whether ``text`` is a mergekit configuration (its ``merge_method``), the file
    ``actuator merge`` reads, rather than a recipe."""
    import yaml

    try:
        parsed = yaml.safe_load(text)
    except yaml.YAMLError:
        return False
    return isinstance(parsed, dict) and "merge_method" in parsed


def _validate_mergekit(
    parsed: Mapping[str, Any], path: Path, result: dict[str, Any] | None = None
) -> int:
    """``actuator validate`` on a mergekit configuration: read by mergekit's own model where
    mergekit is installed (as ``actuator merge`` reads it, ``doors.mergekit.merge``), else its
    shape (a method, and models or slices that name each model); each model it names that is a
    path not on this computer yet is said, with the command that reads the file. With ``result``
    (``--json``), the same is filled in there instead of printed: ``summary`` names the method,
    the base model and every model merged, and ``warnings`` what was not checked or is not here
    yet."""
    import importlib.util

    models: list[str] = []
    for entry in parsed.get("models") or ():
        if isinstance(entry, Mapping) and entry.get("model"):
            models.append(str(entry["model"]))
    for piece in parsed.get("slices") or ():
        for source in (piece or {}).get("sources") or () if isinstance(piece, Mapping) else ():
            if isinstance(source, Mapping) and source.get("model"):
                models.append(str(source["model"]))
    if importlib.util.find_spec("mergekit") is not None:
        from actuator.doors import mergekit as door  # the merge door holds mergekit's imports

        try:
            door._mergekit()[0].model_validate(dict(parsed))
        except (ValueError, RuntimeError) as exc:
            raise ActuatorRefusal(
                f"{path} is not a configuration mergekit can read: {exc}. Nothing was checked "
                f"further."
            ) from None
        how = "read by mergekit"
    else:
        if not isinstance(parsed.get("merge_method"), str) or not models:
            raise ActuatorRefusal(
                f"{path}: a mergekit configuration names its merge_method and the models it "
                f"merges (under models: or slices:), and this one does not. Nothing was checked "
                f"further."
            )
        how = "its shape checked (mergekit, the merge extra, is not installed here to read it)"
    base = parsed.get("base_model")
    named = list(dict.fromkeys([*models, *([str(base)] if base else [])]))
    missing = [m for m in named if m.startswith(("runs/", "./", "/", "~")) and not Path(m).expanduser().exists()]
    if result is not None:
        warnings = [] if how == "read by mergekit" else [
            "mergekit (the merge extra) is not installed here, so only the configuration's shape "
            "was checked"
        ]
        if missing:
            warnings.append(
                f"not on this computer yet: {', '.join(missing)} (export each run as a merged "
                f"model first: actuator export RUN --merged --out RUN/merged)"
            )
        result.update(
            ok=True,
            valid=True,
            errors=[],
            warnings=warnings,
            summary={
                "model": str(base) if base else None,
                "method": parsed["merge_method"],
                "keys": sorted(map(str, parsed)),
                "models": named,
            },
            refused=None,
        )
        return EXIT_OK
    print(f"  {path}: a mergekit configuration for actuator merge, {how}")
    print(f"  method {parsed['merge_method']}; models: {', '.join(named)}")
    if missing:
        print(
            f"  not on this computer yet: {', '.join(missing)} (export each run as a merged model "
            f"first: actuator export RUN --merged --out RUN/merged)"
        )
    print(f"  next: actuator merge {path} --out DIR [--data FILE]")
    return EXIT_OK


def _validate_pipeline(
    parsed: Mapping[str, Any],
    path: Path,
    *,
    verbose: bool = False,
    result: dict[str, Any] | None = None,
) -> int:
    """``actuator validate`` on a linear ``PipelineRecipe`` YAML."""
    import yaml

    from actuator.recipes import compat, sequence

    recipe = sequence.load_pipeline_recipe(path)
    report = compat.validate_sequence(recipe, allow_hub=False)
    stage_labels = []
    for st in recipe.stages:
        if st.kind == "export":
            stage_labels.append(f"export:{st.runtime}")
        else:
            stage_labels.append(st.kind)
    if result is not None:
        warnings = [
            f"[{issue.state}] {issue.block}: {issue.message}"
            for issue in report.issues
            if issue.state != "incompatible"
        ]
        result["warnings"] = warnings
        if not report.ok:
            report.raise_if_incompatible()
        result.update(
            ok=True,
            valid=True,
            errors=[],
            warnings=warnings,
            summary={
                "model": recipe.model,
                "method": "pipeline",
                "stages": stage_labels,
                "compatibility": report.state,
                "keys": sorted(map(str, parsed)),
            },
            refused=None,
        )
        return EXIT_OK
    print(f"  {path}: pipeline recipe ({recipe.name or path.stem}), {len(recipe.stages)} stage(s)")
    print(f"  model: {recipe.model}")
    print(f"  stages: {' -> '.join(stage_labels)}")
    print(f"  compatibility: {report.state}")
    for issue in report.issues:
        print(f"  [{issue.state}] {issue.block}: {issue.message}")
        if issue.remedy:
            print(f"    remedy: {issue.remedy}")
    if verbose:
        print("\n  PARSED PIPELINE RECIPE")
        print(yaml.safe_dump(dict(parsed), sort_keys=False))
    if not report.ok:
        try:
            report.raise_if_incompatible()
        except ActuatorRefusal as exc:
            _record(exc)
        return EXIT_REFUSED
    print(f"  next: actuator run {path} --dry-run")
    return EXIT_OK


def _cmd_eval(args: Any) -> int:
    """Dispatch ``actuator eval`` to ``eval/cli.run``: ``--regrade`` (the answers a run saved,
    scored again with no model loaded) or a model's evaluation."""
    return _eval_cli().run(args)


def _cmd_env(args: Any) -> int:
    """``actuator env check <env-spec>`` — pre-flight RL environment integrity check."""
    if getattr(args, "env_action", None) != "check":
        raise ActuatorRefusal(
            "Usage: actuator env check <env-spec> [--data FILE] [--eval-data FILE] "
            "[--probes|--no-probes] [--max-tasks 8] [--json]"
        )
    max_tasks = int(getattr(args, "max_tasks", 8))
    if max_tasks < 1:
        raise ActuatorRefusal(f"--max-tasks must be >= 1, got {max_tasks}.")

    def _load_optional_rows(raw_path: str | None, flag_name: str) -> list[Any] | None:
        if raw_path is None:
            return None
        path = Path(raw_path).expanduser()
        if not path.is_file():
            raise ActuatorRefusal(f"{flag_name}: {path} does not exist.")
        try:
            return list(rows.rows_as_trained(path, "grpo")[0])
        except rows.DataRefusal as exc:
            raise ActuatorRefusal(f"{flag_name}: {exc}") from None

    train_rows = _load_optional_rows(getattr(args, "data", None), "--data")
    eval_rows = _load_optional_rows(getattr(args, "eval_data", None), "--eval-data")

    from actuator.recipes.pipeline import check_environment

    report = check_environment(
        str(args.env_spec),
        tasks=train_rows,
        train_rows=train_rows,
        eval_rows=eval_rows,
        max_tasks=max_tasks,
        run_cheat_probes=bool(getattr(args, "probes", True)),
    )
    if getattr(args, "as_json", False):
        print(json.dumps(report.to_dict(), indent=2, sort_keys=True))
    else:
        if not report.env_name:
            print(f"{args.env_spec}: {report.verdict}")
            for line in report.summary:
                print(f"  {line}")
        else:
            for line in report.plain_lines():
                print(line)
    return EXIT_OK if report.passed else EXIT_REFUSED


def _pipeline_mde_line(pipeline: Any) -> str | None:
    """Compute a deterministic pre-spend MDE power estimate for a ``PipelineRecipe``."""
    from actuator.harness.qualify import estimate_mde

    enabled = tuple(pipeline.enabled_steps()) if hasattr(pipeline, "enabled_steps") else ()
    eval_step = next((s for s in enabled if s.kind == "eval_harness"), None)
    qualify_step = next((s for s in enabled if s.kind == "qualify"), None)
    if eval_step is None and qualify_step is None:
        return None

    k_eval = int(
        (eval_step.config.get("k_attempts") if eval_step else None)
        or (qualify_step.config.get("k_attempts") if qualify_step else None)
        or 3
    )
    test_frac = float(
        (qualify_step.config.get("test_fraction") if qualify_step else None) or 0.2
    )

    n_test: int | None = None
    basis = "assumed 20-task test split (dataset not yet downloaded)"
    for step in (qualify_step, eval_step):
        if step is None:
            continue
        raw_n = step.config.get("n_test") or step.config.get("expected_n")
        if isinstance(raw_n, int) and raw_n > 0:
            n_test = raw_n
            basis = f"configured N_test={n_test}"
            break
    if n_test is None and qualify_step is not None:
        ds = str(qualify_step.config.get("dataset") or "").strip()
        local_ds = ds.removeprefix("harbor:") if ds.startswith("harbor:") else ds
        ds_path = Path(local_ds).expanduser() if local_ds else None
        if ds_path is not None and ds_path.is_dir():
            task_dirs = [p for p in ds_path.iterdir() if p.is_dir() and not p.name.startswith(".")]
            if task_dirs:
                n_test = max(1, round(len(task_dirs) * test_frac))
                basis = f"{len(task_dirs)} local tasks ({test_frac:.0%} test -> N_test={n_test})"

    effective_n = n_test if n_test is not None else 20
    est = estimate_mde([], n_test=effective_n, k_attempts=k_eval)
    return (
        f"pre-spend MDE ({basis}, k={est.k_attempts}): "
        f"+/-{est.mde_95 * 100:.1f} pts at 95% CI (recommended k={est.recommended_k}; {est.note})"
    )


def _render_pipeline_validation(
    pipeline: Any,
    *,
    report: Any = None,
    mde_line: str | None = None,
) -> list[str]:
    """Deterministic ``actuator validate`` output for a modular ``PipelineRecipe``."""
    out: list[str] = [
        rule(),
        "  Actuator — pipeline recipe validation (read-only, nothing was run)",
        rule(),
        row("recipe", getattr(pipeline, "source", "<pipeline>")),
        row("run id / seed", f"{pipeline.run.id}  ·  seed {pipeline.run.seed}"),
        row("model", getattr(pipeline, "model", None) or "-"),
    ]
    if getattr(pipeline, "harness", None):
        out.append(row("harness", pipeline.harness))
    out.append(row("acl scope", getattr(pipeline, "acl_scope", "org")))
    out.append(row("deliver", pipeline.delivery_step().id))
    out.append(row("report", getattr(pipeline, "report", "runs/pipeline")))

    out.append(heading("  PIPELINE STEPS"))
    for idx, step in enumerate(pipeline.steps):
        state = "" if step.enabled else " [disabled]"
        out.append(row(f"  [{idx}] {step.id}", f"{step.kind}{state}"))

    if mde_line:
        out.append(heading("  PRE-SPEND POWER"))
        out.append(row("estimate", mde_line))

    from actuator.recipes.pipeline import coopt_plan_notes

    for note in coopt_plan_notes(pipeline):
        out.append(row("co-optimization", note))

    warnings = list(getattr(report, "warnings", ()) or ()) if report is not None else []
    errors = list(getattr(report, "errors", ()) or ()) if report is not None else []
    ok = getattr(report, "ok", True) if report is not None else not errors
    out.append(heading("  COMPATIBILITY & STATUS"))
    out.append(row("verdict", "valid" if ok and not errors else "invalid"))
    if not warnings and not errors:
        out.append(row("compat", "clean (0 incompatible, 0 degraded)"))
    for warning in warnings:
        out.append(row("advisory", warning))
    for error in errors:
        out.append(row("error", error))
    out.append(rule())
    return out


def _cmd_validate(args: Any) -> int:
    """``actuator validate RECIPE.yaml`` — read-only recipe check without loading torch. A
    mergekit configuration (the catalog's merge files) is checked as ``actuator merge`` reads
    it, and a linear ``PipelineRecipe`` is checked via ``compat.validate_sequence``.

    ``--json`` prints one JSON object on stdout in the shape of the app server's
    ``POST /v0/validate`` (``server/api._validate_in_process``): ``ok`` and ``valid`` (the same),
    ``errors``, ``warnings`` (the check's own, then the notes the screen gives, such as training
    on the processor), ``summary`` (``model``, ``method``, the recipe's top-level ``keys``; ``null``
    when it did not pass) and ``refused`` (the refusal's record, ``errors.refusal_record``, or
    ``null``); with ``--verbose``, ``parsed`` too, the YAML document as read. A refusal is that
    object as well, recorded as every refusal is, exit 2; what the check prints otherwise goes to
    stderr, so stdout holds the JSON alone."""
    if not getattr(args, "as_json", False):
        return _validate(args)
    keys = ("ok", "valid", "errors", "warnings", "summary", "refused")
    result: dict[str, Any] = dict.fromkeys(keys)
    try:
        with contextlib.redirect_stdout(sys.stderr):
            code = _validate(args, result)
    except Exception as exc:
        if not isinstance(exc, ActuatorRefusal) and plain_error(exc) is None:
            raise
        record = refusal_record(exc)
        result.update(
            ok=False,
            valid=False,
            errors=[record["message"]],
            warnings=result["warnings"] or [],
            summary=None,
            refused=record,
        )
        _record(exc)
        code = EXIT_REFUSED
    print(json.dumps(result, indent=2, default=str))
    return code


def _validate(args: Any, result: dict[str, Any] | None = None) -> int:
    """``actuator validate``'s check; with ``result`` (``--json``, :func:`_cmd_validate`) its
    outcome is filled in there instead of printed."""
    import yaml

    from actuator.recipes import sequence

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
    if result is not None and getattr(args, "verbose", False):
        result["parsed"] = parsed
    if "merge_method" in parsed:
        return _validate_mergekit(parsed, recipe_path, result)
    if sequence.is_pipeline_document(parsed):
        return _validate_pipeline(
            parsed,
            recipe_path,
            verbose=bool(getattr(args, "verbose", False)),
            result=result,
        )

    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.pipeline import refuse_incompatible, validate_document
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe

    recipe = load_recipe_or_pipeline(recipe_path)
    if not isinstance(recipe, PipelineRecipe):
        refuse_incompatible(recipe)
    hw_refusal = hardware_recipe_refusal(recipe)
    if hw_refusal is not None:
        raise hw_refusal
    _, report = validate_document(recipe)

    ok = getattr(report, "ok", True) if report is not None else True
    is_steps_pipe = isinstance(recipe, PipelineRecipe)
    notes = [] if is_steps_pipe else (_processor_note(recipe) if ok else [])  # no note under a failed check
    if result is not None:
        errors = [str(error) for error in getattr(report, "errors", ())] or (
            [] if ok else ["Validation failed."]
        )
        refusal = None if ok else ActuatorRefusal(errors[0])
        result.update(
            ok=ok,
            valid=ok,
            errors=errors,
            warnings=[*(str(w) for w in getattr(report, "warnings", ())), *notes],
            summary={
                "model": recipe.model,
                "method": "pipeline" if is_steps_pipe else recipe.transform.kind,
                **({"steps": [s.kind for s in recipe.steps]} if is_steps_pipe else {}),
                "keys": sorted(map(str, parsed)),
            }
            if ok
            else None,
            refused=None if refusal is None else refusal_record(refusal),
        )
        if refusal is not None:
            _record(refusal)
        return EXIT_OK if ok else EXIT_REFUSED
    if is_steps_pipe:
        lines = _render_pipeline_validation(
            recipe,
            report=report,
            mde_line=_pipeline_mde_line(recipe) if ok else None,
        )
    else:
        lines = render_validation(recipe, report=report, notes=notes)
    for line in lines:
        print(line)
    if getattr(args, "verbose", False):
        print("\n  PARSED RECIPE")
        print(yaml.safe_dump(parsed, sort_keys=False))
    return EXIT_OK if ok else EXIT_REFUSED


# ---------------------------------------------------------------------------
# train (with strictly read-only --dry-run and --overwrite support)
# ---------------------------------------------------------------------------


def _cmd_forge(args: Any) -> int:
    from actuator.harness.forge import run_forge_cli

    return run_forge_cli(args)


def _cmd_kernel_opt(args: Any) -> int:
    from actuator.kernels.cli import run_kernel_opt_cli

    return run_kernel_opt_cli(args)


def _cmd_trainer_api(args: Any) -> int:
    from actuator.trainer_api.cli import run_trainer_api_cli

    return run_trainer_api_cli(args)


def _cmd_triaxis(args: Any) -> int:
    from actuator.harness.triaxis import run_triaxis_cli

    return run_triaxis_cli(args)


def _cmd_train(args: Any) -> int:
    """``actuator train`` (or ``--dry-run`` / ``--plan`` ``--json`` machine preview)."""
    if getattr(args, "plan", False):
        args.dry_run = True
    if not getattr(args, "as_json", False):
        return _train(args)
    if not args.dry_run:
        raise ActuatorRefusal(
            "--json goes with --dry-run or --plan: it prints the preview of a run instead of starting it. "
            "Add --dry-run or --plan, or leave out --json. Nothing was written."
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
    export_mode: str | None,
    canary: bool | str | Sequence[str] | None,
    judge: str | None,
    control: dict[str, Any] | None,
    safety_audit: bool = False,
    epistemic: bool = False,
) -> dict[str, Any]:
    """Attach v2 evaluation, export, and optional control settings onto a compiled recipe dict:
    the typed controls written over the block train chose (its always-on guard against broken
    gradients is kept beside them, :func:`actuator.recipes.schema.merge_control`)."""
    from actuator.eval.spec import normalize_canary_suites

    doc = dict(document)
    doc["eval_mode"] = eval_mode
    doc["strict_gate"] = strict_gate
    if export_mode is not None:
        doc["export_mode"] = export_mode
    elif "export_mode" not in doc:
        tf_kind = (
            str((doc.get("transform") or {}).get("kind") or "").strip().lower()
            if isinstance(doc.get("transform"), Mapping)
            else ""
        )
        doc["export_mode"] = "bundle" if tf_kind == "cartridge" else DEFAULT_EXPORT_MODE
    suites = normalize_canary_suites(canary)
    if suites:
        doc["canary"] = True if suites == ("general",) else ",".join(suites)
    if safety_audit or "safety" in suites:
        doc["safety_audit"] = True
    if epistemic:
        doc["epistemic"] = True
    if judge:
        doc["judge"] = judge
    if control is not None:
        transform_kind = (
            str((doc.get("transform") or {}).get("kind") or "").strip().lower()
            if isinstance(doc.get("transform"), Mapping)
            else ""
        )
        if transform_kind == "es" and control.get("enabled", True):
            es_bad_keys = [
                k
                for k in (
                    "preserve",
                    "preserve_kl",
                    "adaptive_kl",
                    "replay_dataset",
                    "replay_ratio",
                    "curriculum",
                    "safety",
                )
                if control.get(k) is not None
            ]
            if es_bad_keys:
                raise ActuatorRefusal(
                    f"Control hook(s) {', '.join(f'control.{k}' for k in es_bad_keys)} cannot "
                    "combine with transform.kind: es: Evolution Strategies is gradient-free and "
                    "has no backprop, KL-loss, safety-anchor, ZClip, curriculum, or replay hooks. "
                    "Remove those control flags/settings. Nothing was written."
                )
        from actuator.recipes.schema import merge_control

        doc["control"] = merge_control(doc.get("control"), control)
    if eval_mode == "none":
        doc["preserve"] = []
    return doc


def _train(args: Any, preview: dict[str, Any] | None = None) -> int:
    """Compile and run ``actuator train`` (strictly read-only when ``--dry-run`` is set)."""
    from actuator.cli import launch
    from actuator.eval.spec import normalize_canary_suites

    given, flagged = list(args.data or []), list(args.data_flag or [])
    if given and flagged and given != flagged:
        raise ActuatorRefusal(
            f"The data was given twice, as {' '.join(given)} and as --data "
            f"{' --data '.join(flagged)}; give it one way. Nothing was written."
        )
    args.data = given or flagged
    effective_goal = getattr(args, "method", None) or getattr(args, "goal", "auto")
    if not args.data and effective_goal != "circuit-breaker":
        raise ActuatorRefusal(
            f"Name the data to train on: actuator train DATA, where DATA is a {_FILES} file, "
            f"example:tiny-sft, a Hub dataset id, or an RL environment (env:/vf:/harbor:/openenv:). "
            f"Nothing was written."
        )

    eval_mode, judge, eval_spec = resolve_eval_flags(args)
    _refuse_unscored_canary(args, eval_mode)
    strict_gate = bool(getattr(args, "strict_gate", False))
    export_mode = getattr(args, "export_mode", None)
    canary_suites = normalize_canary_suites(getattr(args, "canary", None))
    canary: bool | str = (
        False
        if not canary_suites
        else (True if canary_suites == ("general",) else ",".join(canary_suites))
    )
    safety_audit = (
        bool(getattr(args, "safety_audit", False))
        or bool(getattr(args, "safety_canary", False))
        or bool(getattr(args, "preserve_safety", False))
        or ("safety" in canary_suites)
    )
    epistemic = bool(getattr(args, "epistemic", False))
    overwrite = bool(getattr(args, "overwrite", False))
    control = getattr(args, "control", None) or parse_control_flags(args)

    # Keep resolved fields on args for downstream pipeline & launch
    args.eval_mode = eval_mode
    args.judge = judge
    args.export_mode = export_mode
    args.control = control
    args.eval = eval_spec or "heldout"
    args.safety_audit = safety_audit
    args.epistemic = epistemic

    chosen_out = args.out is None
    out = _default_out(args.data[0] if args.data else "circuit-breaker") if chosen_out else Path(args.out)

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

    from actuator.recipes import memory
    from actuator.recipes import named as named_mod
    from actuator.recipes import pipeline as _pipe_mod
    from actuator.recipes.schema import parse_recipe
    from actuator.recipes.train import (
        FULL_FINETUNING_WHY,
        RECIPE_FILENAME,
        compile_train,
        render_recipe,
        settings,
    )

    typed_map = named_mod.typed(args)
    resumed = typed_map.get("training.resume_from_checkpoint")

    refuse_unresumable = _pipe_mod.refuse_unresumable
    validate_document = _pipe_mod.validate_document

    try:
        if resumed is not None and refuse_unresumable is not None:
            refuse_unresumable(resumed)
        launch.check_gpus(args.gpus, fsdp_offload=args.fsdp_offload)
    except ActuatorRefusal as exc:
        raise _written(exc) from None

    from actuator.adapters.trl.vllm_placement import is_dedicated_vllm_server

    detail = args.verbose or args.dry_run
    one_card = (
        launch.pin_one_card(plain=not detail, apply=not args.dry_run)
        if args.gpus == 1 and not is_dedicated_vllm_server(typed_map.get("training.vllm_mode"))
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
    notices: list[tuple[str, str]] = []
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
            from actuator.recipes.hardware import hardware_recipe_refusal
            from actuator.recipes.schema import load_recipe_or_pipeline
            from actuator.recipes.stages import PipelineRecipe, is_pipeline_document

            is_pipe = is_pipeline_document(document)
            if is_pipe:
                recipe = load_recipe_or_pipeline(document, source=str(path))
                hw_refusal = hardware_recipe_refusal(recipe)
                if hw_refusal is not None:
                    raise _written(hw_refusal) from None
                if validate_document is not None:
                    validate_document(recipe, processes=args.gpus)
            else:
                document = _inject_v2_document_fields(
                    document,
                    eval_mode=eval_mode,
                    strict_gate=strict_gate,
                    export_mode=export_mode,
                    canary=canary,
                    judge=judge,
                    control=control,
                    safety_audit=safety_audit,
                    epistemic=epistemic,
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
            if not isinstance(recipe, PipelineRecipe):
                for line in _processor_note(recipe):
                    print(f"# {line}\n")
                try:
                    print(memory.describe(document, gpus=args.gpus), end="")
                except Exception as exc:  # noqa: BLE001
                    reason = " ".join(str(exc).split())
                    print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}\n")
        text = render_recipe(document, comments, path=path, written=True, split=not is_pipe)
        try:
            with path.open("x", encoding="utf-8") as stream:
                stream.write(text)
        except FileExistsError:
            raise ActuatorRefusal(
                f"{path} appeared while train was writing it. Pass --overwrite or a new --out. Nothing was run."
            ) from None
    except BaseException:
        _discard(out, created=created)
        args.claimed = None
        raise

    if detail:
        print(text, end="")
        print(f"\n  wrote {path}")
    elif isinstance(recipe, PipelineRecipe):
        step_chain = " -> ".join(f"{s.id} ({s.kind})" for s in recipe.enabled_steps())
        for line in [
            *labelled("Folder", [str(out)]),
            *labelled("Pipeline", [step_chain]),
            *labelled("Recipe", [f"{path} (every setting, with the reason for it)"]),
        ]:
            print(line)
        if one_card:
            print(one_card)
    else:
        from actuator.recipes import pipeline as _pipeline

        held = _pipeline.plan_held_out(recipe, read_hub=False) if eval_mode == "none" else None
        plan = _plan(
            recipe,
            out,
            " and ".join(args.data),
            args.gpus,
            [cli for cli, _ in notices],
            held=held,
        )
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
            export_mode=export_mode or document.get("export_mode") or DEFAULT_EXPORT_MODE,
            canary=canary,
            safety_audit=safety_audit,
            epistemic=epistemic,
            judge=judge,
            control=None,  # written into the recipe with the block train chose
            overwrite=overwrite,
            verbose=args.verbose,
            gpus=args.gpus,
            fsdp_offload=args.fsdp_offload,
            reflection_model=getattr(args, "reflection_model", None),
            reflection_api_base=getattr(args, "reflection_api_base", None),
            owned={"dir": str(out), "created": created, "parent": args},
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
    export_mode: str | None,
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
            notices: list[tuple[str, str]] = []
            split_counts: dict[str, int] = {}
            compile_kwargs: dict[str, Any] = {
                "mps_available": _mps_available,
                "cuda_levers_unavailable": _cuda_levers_unavailable,
                "vllm_unavailable": _vllm_unavailable,
                "notices": notices,
                "split_counts": split_counts,
            }
            if "dry_run" in inspect.signature(compile_train).parameters:
                compile_kwargs["dry_run"] = True
            from actuator.recipes.hardware import hardware_recipe_refusal
            from actuator.recipes.pipeline import coopt_plan_notes
            from actuator.recipes.schema import load_recipe_or_pipeline
            from actuator.recipes.stages import PipelineRecipe, is_pipeline_document

            val_report: Any = None
            with contextlib.redirect_stdout(sys.stderr):
                document, comments, local = compile_train(args, **compile_kwargs)
                is_pipe = is_pipeline_document(document)
                if is_pipe:
                    runnable_doc = {**document, "report": str(out)}
                    recipe = load_recipe_or_pipeline(
                        runnable_doc,
                        source=str(out / recipe_filename),
                    )
                    hw_refusal = hardware_recipe_refusal(recipe)
                    if hw_refusal is not None:
                        raise _written(hw_refusal) from None
                    if validate_document is not None:
                        _, val_report = validate_document(recipe, processes=args.gpus)
                        for warning in getattr(val_report, "warnings", ()) or ():
                            notices.append((warning, warning))
                    fit = None
                else:
                    document = _inject_v2_document_fields(
                        document,
                        eval_mode=eval_mode,
                        strict_gate=strict_gate,
                        export_mode=export_mode,
                        canary=canary,
                        judge=judge,
                        control=control,
                        safety_audit=bool(getattr(args, "safety_audit", False)),
                        epistemic=bool(getattr(args, "epistemic", False)),
                    )
                    # Point the runnable YAML at the user's real dataset & requested report dir
                    runnable_transform = dict(document["transform"])
                    if runnable_transform.get("dataset") is not None and len(args.data) == 1:
                        runnable_transform["dataset"] = args.data[0]
                    elif runnable_transform.get("dataset") is not None:
                        # Several datasets: the mixed split the run writes into OUT/data first.
                        runnable_transform["dataset"] = str(out / "data" / "train.jsonl")
                    runnable_doc = {
                        **document,
                        "report": str(out),
                        "transform": runnable_transform,
                    }
                    parsed_transform = dict(document["transform"])
                    if (
                        parsed_transform.get("dataset") is not None
                        and local is not None
                        and Path(local).is_file()
                    ):
                        parsed_transform["dataset"] = str(local)
                    recipe = parse_recipe(
                        {**document, "transform": parsed_transform},
                        source=str(out / recipe_filename),
                    )
                    if validate_document is not None:
                        _, val_report = validate_document(recipe, processes=args.gpus)
                        for warning in getattr(val_report, "warnings", ()) or ():
                            notices.append((warning, warning))
                    _refuse_unavailable(recipe, runs=False)
                    fit = None
                    try:
                        cards = launch.check(recipe, args.gpus, fsdp_offload=args.fsdp_offload)
                        if preview is not None:
                            # The run's own start-up check, whose verdict the preview shows.
                            fit = launch.check_before_download(
                                recipe, cards, args.gpus, offload=args.fsdp_offload, eval_mode=eval_mode
                            )
                    except ActuatorRefusal as exc:
                        raise _written(exc) from None

            target_path = out / recipe_filename
            rendered = render_recipe(runnable_doc, comments, path=target_path, written=False, split=False)
            compat_warnings = list(getattr(val_report, "warnings", ()) or ())
            deterministic_plan: Any = None
            if getattr(args, "plan", False) and not isinstance(recipe, PipelineRecipe):
                from actuator.recipes.plan import plan_recipe as _build_run_plan

                eff_lr_mode = (
                    "auto"
                    if getattr(args, "training.lr_mode", None) == "auto"
                    or getattr(args, "lr_mode", None) == "auto"
                    or getattr(recipe.trainer_settings, "lr_mode", "fixed") == "auto"
                    else "default"
                )
                deterministic_plan = _build_run_plan(
                    recipe,
                    gpus=args.gpus,
                    dataset_rows=(split_counts.get("train") if split_counts else None),
                    lr_mode=eff_lr_mode,
                    gpu_hourly_usd=getattr(args, "gpu_hourly_usd", None),
                    max_cost_usd=getattr(args, "max_cost_usd", None),
                    strict_eval=(eval_mode == "strict"),
                    read_hub=False,
                    probe_device=False,
                )
            if preview is not None:
                chosen = settings_fn(runnable_doc, comments)
                if getattr(args, "full_finetuning", False):
                    chosen.append({"key": "full_finetuning", "value": True, "why": full_why})
                plan_data = (
                    {
                        "engine": "pipeline",
                        "engine_installed": True,
                        "steps": _pipeline_planned_steps(recipe),
                        "pipeline_steps": [s.kind for s in recipe.enabled_steps()],
                        "quant_4bit": None,
                        "notes": [
                            *(plain for _, plain in notices),
                            *coopt_plan_notes(recipe),
                        ],
                    }
                    if isinstance(recipe, PipelineRecipe)
                    else _preview_plan(recipe, notices, split_counts, processes=args.gpus)
                )
                preview.update(
                    recipe=rendered,
                    settings=chosen,
                    split=split_counts or None,
                    command=shlex.join(
                        ["actuator", "run", str(target_path), "--out", str(out)]
                        + (["--gpus", str(args.gpus)] if args.gpus != 1 else [])
                        + (["--fsdp-offload"] if args.fsdp_offload else [])
                    ),
                    out=str(out),
                    estimate=None if isinstance(recipe, PipelineRecipe) else _estimate(runnable_doc, fit),
                    plan=plan_data,
                    **(
                        {"run_plan": deterministic_plan.to_dict()}
                        if deterministic_plan is not None
                        else {}
                    ),
                )
                return EXIT_OK

            if deterministic_plan is not None:
                p_dict = deterministic_plan.to_dict()
                vram_d = p_dict.get("vram") or {}
                cost_d = p_dict.get("cost") or {}
                print("# Deterministic RunPlan (read-only; zero weights loaded)")
                print(
                    f"#   model={p_dict['model']} method={p_dict['transform_kind']} "
                    f"device={p_dict['device']} gpus={p_dict['gpus']} "
                    f"effective_batch={p_dict['effective_batch_size']} "
                    f"steps={p_dict['compiled_steps']} tokens={p_dict['estimated_tokens']}"
                )
                print(
                    f"#   lr={p_dict['learning_rate']:.3g} (mode={p_dict['lr_mode']})"
                )
                print(
                    f"#   vram_fit={vram_d.get('fit')} peak_gib={vram_d.get('peak_gib')} "
                    f"est_cost_usd={cost_d.get('estimated_total_usd')} "
                    f"max_cost_usd={cost_d.get('max_cost_usd')} ok={p_dict['ok']}"
                )
                if p_dict.get("refusal_reason"):
                    print(f"#   refusal_reason={p_dict['refusal_reason']}")
                for note in (*(p_dict.get("notes") or ()), *(cost_d.get("notes") or ())):
                    print(f"#   note: {note}")
                print()

            if chosen_out:
                print(f"# Suggested output directory: {out} (--out DIR chooses another).\n")
            if one_card:
                print(f"# {one_card}\n")
            if not isinstance(recipe, PipelineRecipe):
                for line in _processor_note(recipe):
                    print(f"# {line}\n")
                try:
                    print(memory_mod.describe(runnable_doc, gpus=args.gpus), end="")
                except Exception as exc:  # noqa: BLE001
                    reason = " ".join(str(exc).split())
                    print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}\n")
            print(rendered, end="")
            if isinstance(recipe, PipelineRecipe):
                chain = " -> ".join(f"{s.id} ({s.kind})" for s in recipe.enabled_steps())
                print(f"# Pipeline steps: {chain}")
                for note in coopt_plan_notes(recipe):
                    print(f"# {note}")
                if compat_warnings:
                    for warning in compat_warnings:
                        print(f"# Compatibility: {warning}")
                else:
                    print("# Compatibility: clean (0 incompatible, 0 degraded)")
                mde_line = _pipeline_mde_line(recipe)
                if mde_line:
                    print(f"# {mde_line}")
            elif compat_warnings:
                for warning in compat_warnings:
                    print(f"# Compatibility: {warning}")
            if len(args.data) > 1:
                print(
                    "# Dry run (read-only): nothing was written to disk. The run mixes the "
                    "datasets into the split this recipe names as it starts: run the same "
                    "command without --dry-run."
                )
            else:
                print(
                    "# Dry run (read-only): nothing was written to disk. Save this YAML as "
                    "recipe.yaml and run: actuator run recipe.yaml"
                )
            return EXIT_OK
        finally:
            args.out = orig_out


def _pipeline_planned_steps(recipe: Any) -> int | None:
    """Return total planned optimizer steps across enabled training/coopt pipeline steps, or None.
    A co-optimization step counts its weight legs and, where it runs it, the matched-budget arm
    at most (``harness.coopt.coopt_plan``)."""
    from actuator.harness.coopt import coopt_plan

    total = 0
    found = False
    for step in recipe.enabled_steps():
        if step.kind == "coopt":
            plan = coopt_plan(step.config, step.recipe)
            if plan["weight_steps"] > 0:
                total += plan["weight_steps"] + plan["matched_steps_max"]
                found = True
        elif isinstance(step.recipe, Mapping):
            budget = step.recipe.get("budget")
            if isinstance(budget, Mapping):
                st = budget.get("steps")
                if isinstance(st, int) and not isinstance(st, bool) and st > 0:
                    total += st
                    found = True
    return total if found else None


def _apply_pipeline_reflection_overrides(
    recipe: Any,
    reflection_model: str | None,
    reflection_api_base: str | None,
) -> Any:
    """Apply CLI ``--reflection-model`` / ``--reflection-api-base`` overrides to a ``PipelineRecipe``."""
    refl_m = str(reflection_model).strip() if reflection_model and str(reflection_model).strip() else None
    refl_b = (
        str(reflection_api_base).strip()
        if reflection_api_base and str(reflection_api_base).strip()
        else None
    )
    if not refl_m and not refl_b:
        return recipe
    updated_steps = []
    changed = False
    for step in recipe.steps:
        if step.kind in ("harness_refine", "coopt", "trace_repair", "skillopt_sleep"):
            cfg = dict(step.config)
            if refl_m:
                cfg["reflection_model"] = refl_m
                if not refl_b:
                    cfg.pop("reflection_api_base", None)
            if refl_b:
                cfg["reflection_api_base"] = refl_b
            updated_steps.append(step.model_copy(update={"config": cfg}))
            changed = True
        else:
            updated_steps.append(step)
    return recipe.model_copy(update={"steps": tuple(updated_steps)}) if changed else recipe


def _preview_plan(
    recipe: Any,
    notices: Sequence[tuple[str, str]],
    split: Mapping[str, int] | None = None,
    *,
    processes: int | None = None,
) -> dict[str, Any]:
    """The Job API preview's ``plan``: the engine this run uses here (the recipe's
    ``training.engine``; unset is TRL), its step count where the recipe sets one, the 4-bit
    scheme that engine takes on this machine (mlx-lm's ``affine4``; bitsandbytes' ``nf4``, on
    CUDA only) and train's own notes, each in the app's words (``train.Note``: no flag, command
    or library), and whether that engine is installed here (``engine.unavailable``)."""
    from actuator import engine as engines
    from actuator.recipes import hardware

    named = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
    engine = named or "trl"
    steps = getattr(getattr(recipe, "budget", None), "steps", None)
    if engine == "mlx":
        quant = "affine4"
    else:
        quant = "nf4" if hardware.detect().kind == "cuda" else None
    from actuator.recipes import pipeline
    from actuator.recipes.compat import check_recipe_compatibility
    from actuator.recipes.schema import ApplianceRecipe

    compat_dict: dict[str, Any] | None = None
    if isinstance(recipe, ApplianceRecipe):
        compat_report = check_recipe_compatibility(
            recipe, context=pipeline.compat_context_for(recipe, processes=processes)
        )
        compat_dict = compat_report.to_dict()

    return {
        "engine": engine,
        "engine_installed": engines.unavailable(named) is None,
        "steps": steps if isinstance(steps, int) and not isinstance(steps, bool) else None,
        "quant_4bit": quant,
        **({"compatibility": compat_dict} if compat_dict is not None else {}),
        # and every call to a service outside this computer, with about how many
        "notes": [
            *(plain for _, plain in notices),
            *_outside_calls(recipe, (split or {}).get("unseen", 0)),
        ],
    }


def _outside_calls(recipe: Any, unseen: int) -> list[str]:
    from actuator.eval.heldout import MAX_ROWS
    from actuator.recipes import pipeline

    return pipeline.outside_calls(recipe, None, judged=min(unseen, MAX_ROWS))


def _estimate(document: dict[str, Any], fit: dict[str, Any] | None) -> dict[str, Any] | None:
    """The Job API preview's ``estimate``: ``memory.summary``'s, with ``fit``, the verdict the
    run's own start-up check gives this plan here (``launch.check_before_download``), and its
    ``peak_gib`` the figure that check compared, so the plan has one peak; the estimate's own
    where the check compared none. ``None`` where the plan cannot be estimated."""
    from actuator.recipes import memory

    try:
        found = memory.summary(document)
    except Exception as exc:  # noqa: BLE001
        reason = " ".join(str(exc).split())
        print(f"# memory estimate unavailable: {type(exc).__name__}: {reason}", file=sys.stderr)
        return None
    found["fit"] = fit
    if fit is not None and fit.get("peak_gib") is not None:
        found["peak_gib"] = fit["peak_gib"]
    return found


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
    if data.startswith("openenv:"):
        # An address's dots and colons would read as a file suffix (runs/127.0.0-...).
        from actuator.adapters.trl.openenv import parse_openenv_spec

        with contextlib.suppress(ActuatorRefusal):
            name = parse_openenv_spec(data).run_name
            return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"
    cleaned = data
    for prefix in (_EXAMPLE_PREFIX, "env:", "vf:", "harbor:", "openenv:"):
        cleaned = cleaned.removeprefix(prefix)
    name = re.sub(r"[^\w.-]+", "-", Path(cleaned.rstrip("/")).stem) or "data"
    return Path("runs") / f"{name}-{time.strftime('%Y%m%d-%H%M%S')}"


# ---------------------------------------------------------------------------
# resume
# ---------------------------------------------------------------------------

_CHECKPOINT = re.compile(r"^checkpoint-(\d+)$")


def _last_checkpoint(folder: Path) -> Path | None:
    """The newest ``checkpoint-<step>`` folder in ``folder`` that is whole
    (``pipeline.checkpoint_problem``): a newer one a save left torn is passed over."""
    return next((child for child, problem in _checkpoints(folder) if problem is None), None)


def _checkpoints(folder: Path) -> Iterator[tuple[Path, str | None]]:
    """Each ``checkpoint-<step>`` folder in ``folder``, newest first, with what makes it unfit to
    resume from (``None`` when whole), judged only as it is reached."""
    from actuator.recipes.pipeline import checkpoint_problem

    found = [
        (int(match.group(1)), child)
        for child in (folder.iterdir() if folder.is_dir() else ())
        if (match := _CHECKPOINT.match(child.name)) and child.is_dir()
    ]
    for _, child in sorted(found, reverse=True):
        yield child, checkpoint_problem(child)


def _passed_over(folder: Path, kept: Path | None) -> list[str]:
    """``checkpoint-<step>: <what is wrong>`` for each checkpoint in ``folder`` newer than
    ``kept`` (every one, where ``kept`` is ``None``), which resume passes over."""
    passed = []
    for child, problem in _checkpoints(folder):
        if child == kept:
            break
        if problem is not None:
            passed.append(f"{child.name}: {problem}")
    return passed


def _es_checkpoint_topology(checkpoint: Path) -> tuple[int, int] | None:
    """Return ``(num_workers, tp_size)`` recorded in an ES checkpoint's ``es_state.json``."""
    es_state = checkpoint / "es_state.json"
    if not es_state.is_file():
        return None
    try:
        doc = json.loads(es_state.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(doc, Mapping):
        return None
    cfg = doc.get("config") if isinstance(doc.get("config"), Mapping) else {}
    raw_workers = (
        doc.get("num_workers") if doc.get("num_workers") is not None else cfg.get("num_workers")
    )
    raw_tp = doc.get("tp_size") if doc.get("tp_size") is not None else cfg.get("tp_size")
    workers = (
        int(raw_workers)
        if isinstance(raw_workers, int) and not isinstance(raw_workers, bool) and raw_workers >= 1
        else None
    )
    tp = (
        int(raw_tp)
        if isinstance(raw_tp, int) and not isinstance(raw_tp, bool) and raw_tp >= 1
        else 1
    )
    if workers is not None:
        return workers, tp
    if tp > 1:
        return 1, tp
    return None


def _processes_of(checkpoint: Path) -> int:
    """How many processes/GPUs saved ``checkpoint``, which ``actuator resume`` starts again where
    no ``--gpus`` is given: an ES checkpoint records ``num_workers`` and ``tp_size`` in
    ``es_state.json`` (restoring ``num_workers * tp_size`` GPUs); a TRL multi-process save writes
    one ``rng_state_<k>.pth`` for each process ``k`` (``pipeline.random_state_ranks``), while a
    single-process save writes none of them (an FSDP checkpoint always needs at least 2)."""
    from actuator.recipes.pipeline import is_fsdp_checkpoint, random_state_ranks

    es_topo = _es_checkpoint_topology(checkpoint)
    if es_topo is not None:
        workers, tp = es_topo
        return max(1, workers * tp)

    ranks = random_state_ranks(checkpoint)
    if ranks:
        return max(ranks[-1] + 1, 2)
    return 2 if is_fsdp_checkpoint(checkpoint) else 1


def resume_point(run: Path) -> Path:
    """The checkpoint ``actuator resume RUN`` resumes ``run`` from: its last checkpoint written in
    full, when the run wrote its recipe and has not finished. Refused, saying why, otherwise. The
    server's ``resumable`` reads this same rule."""
    from actuator.cli import launch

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
        stopped_mid_seq = False
        try:
            rec_doc = json.loads((run / "receipt.json").read_text(encoding="utf-8"))
            rec_tr = rec_doc.get("training") if isinstance(rec_doc, dict) else None
            seq_meta = rec_tr.get("sequential") if isinstance(rec_tr, dict) else None
            if (
                isinstance(seq_meta, dict)
                and seq_meta.get("stopped_after_round") is not None
                and isinstance(rec_tr.get("steps"), int)
                and isinstance(rec_tr.get("max_steps"), int)
                and rec_tr["steps"] < rec_tr["max_steps"]
            ):
                stopped_mid_seq = True
        except (OSError, ValueError):
            stopped_mid_seq = False
        if not stopped_mid_seq:
            raise ActuatorRefusal(
                f"The run in {run} finished (its receipt is written), so there is nothing to "
                f"resume: `actuator explain {run} --plain` says how it did. To train longer, train "
                f"again with more steps (--steps N). Nothing was run."
            )
    saved = run / launch.CHECKPOINTS_DIR
    checkpoint = _last_checkpoint(saved)
    if checkpoint is None:
        torn = _passed_over(saved, None)
        raise ActuatorRefusal(
            f"{run} holds no checkpoint to resume from (none in {saved} was written in full"
            + (f": {'; '.join(torn)}" if torn else "")
            + "). Nothing was run."
        )
    return checkpoint


def _is_pipeline_run_dir(run: Path) -> bool:
    """Return True when ``run`` holds a linear pipeline run (``pipeline.yaml``, pipeline receipt,
    or stage receipts)."""
    from actuator.recipes import sequence

    if (run / sequence.PIPELINE_RECIPE_FILE).is_file():
        return True
    receipt_file = run / "receipt.json"
    if receipt_file.is_file():
        try:
            doc = json.loads(receipt_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        if isinstance(doc, dict) and doc.get("schema") == sequence.PIPELINE_SCHEMA:
            return True
    return any(run.glob("0*-*/stage_receipt.json"))


def pipeline_resume_point(run: Path) -> Path:
    """The ``pipeline.yaml`` ``actuator resume RUN`` resumes an interrupted pipeline from:
    present and without a completed ``actuator.pipeline/v1`` receipt. Refused, saying why,
    otherwise. The server's ``resumable`` reads this same rule."""
    from actuator.recipes import sequence

    receipt_file = run / "receipt.json"
    if receipt_file.is_file():
        try:
            doc = json.loads(receipt_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = {}
        if (
            isinstance(doc, dict)
            and doc.get("schema") == sequence.PIPELINE_SCHEMA
            and doc.get("completed_at")
        ):
            raise ActuatorRefusal(
                f"The pipeline in {run} already finished ({receipt_file} is written), so there "
                f"is nothing to resume. Nothing was run."
            )
    pipeline_file = run / sequence.PIPELINE_RECIPE_FILE
    if not pipeline_file.is_file():
        raise ActuatorRefusal(
            f"{run} holds no {sequence.PIPELINE_RECIPE_FILE}, so it cannot be resumed "
            f"automatically. Re-run the pipeline recipe with --out {run}."
        )
    return pipeline_file


def _resume_pipeline(run: Path, *, out: Path | None = None, export_anyway: bool = False) -> int:
    from actuator.cli import launch
    from actuator.recipes import sequence

    pipeline_file = pipeline_resume_point(run)
    target = out if out is not None else run
    with launch.stops_on_sigterm():
        result = sequence.run_pipeline_recipe(
            pipeline_file,
            out=target,
            resume=True,
            resume_from=run,
            export_anyway=export_anyway,
            allow_hub=True,
        )
    resumed = result.get("resumed_stages") or []
    print(
        f"  resumed pipeline {result.get('name') or run.name} in {result['out']} "
        f"(skipped {len(resumed)} verified stage(s))"
    )
    print(f"  final artifact: {result['final_artifact']} ({result['final_artifact_kind']})")
    for item in pipeline_verdicts(Path(result["out"]), result.get("stages") or ()):
        print(f"  {_verdict_line(item)}")
    print(f"  receipt: {result['receipt_path']}")
    return EXIT_OK


def _cmd_resume(args: Any) -> int:
    import yaml

    from actuator.cli import launch

    run = Path(args.run)
    if _is_pipeline_run_dir(run):
        unsupported_resume = [
            flag
            for flag, val in (
                ("--gpus", getattr(args, "gpus", None) is not None),
                ("--fsdp-offload", bool(getattr(args, "fsdp_offload", False))),
            )
            if val
        ]
        if unsupported_resume:
            raise ActuatorRefusal(
                f"{', '.join(unsupported_resume)} {'is' if len(unsupported_resume) == 1 else 'are'} "
                f"not accepted when resuming a multi-stage pipeline run. Remove "
                f"{', '.join(unsupported_resume)} and run `actuator resume {run}` again. "
                f"Nothing was run.",
                code="compat_conflict",
                facts={"unsupported_flags": unsupported_resume, "run": str(run)},
            )
        out_arg = getattr(args, "out", None)
        return _resume_pipeline(
            run,
            out=Path(out_arg) if out_arg else None,
            export_anyway=bool(getattr(args, "export_anyway", False)),
        )
    written = run / _RECIPE_FILENAME
    checkpoint = resume_point(run)
    from actuator.recipes.pipeline import is_fsdp_checkpoint

    fsdp_checkpoint = is_fsdp_checkpoint(checkpoint)
    if fsdp_checkpoint and args.gpus == 1:
        raise ActuatorRefusal(
            f"{checkpoint} is an FSDP checkpoint, which can only resume under FSDP on 2 or more "
            f"GPUs (--gpus 2 or more). Remove --gpus 1 or pass --gpus 2 (or more). Nothing was run."
        )
    gpus = _processes_of(checkpoint) if args.gpus is None else args.gpus
    fsdp_offload = bool(getattr(args, "fsdp_offload", False))
    launch.check_gpus(gpus, fsdp_offload=fsdp_offload)
    document = yaml.safe_load(written.read_text(encoding="utf-8"))
    fsdp_note: str | None = None
    if fsdp_checkpoint and not fsdp_offload and gpus >= 2:
        training_doc = document.get("training") or {}
        trainer_args_doc = document.get("trainer_args") or {}
        transform_doc = document.get("transform") or {}
        offload_incompatible = (
            training_doc.get("engine") == "unsloth"
            or bool(training_doc.get("use_liger_kernel"))
            or (
                transform_doc.get("kind") == "sft"
                and trainer_args_doc.get("loss_type") == "chunked_nll"
            )
        )
        if not offload_incompatible:
            fsdp_offload = True
            args.fsdp_offload = True
            fsdp_note = (
                f"auto-detected FSDP checkpoint ({checkpoint.name}); enabling --fsdp-offload"
            )
        else:
            fsdp_note = f"auto-detected FSDP checkpoint ({checkpoint.name}); resuming with FSDP2"
    again = f"{written}" + (
        ", with its training.resume_from_checkpoint removed"
        if (document.get("training") or {}).get("resume_from_checkpoint")
        else ""
    )
    resumed_training = {
        **(document.get("training") or {}),
        "resume_from_checkpoint": str(checkpoint.resolve()),
    }
    resumed_stop_after = getattr(args, "stop_after_round", None)
    if resumed_stop_after is not None:
        resumed_training["stop_after_round"] = int(resumed_stop_after)
    else:
        resumed_training.pop("stop_after_round", None)
    document["training"] = resumed_training
    if args.gpus is None and isinstance(document.get("transform"), Mapping):
        if document["transform"].get("kind") == "es":
            es_topo = _es_checkpoint_topology(checkpoint)
            if es_topo is not None:
                workers, tp = es_topo
                transform_doc = dict(document["transform"])
                es_doc = dict(transform_doc.get("es") or {})
                if es_doc.get("num_workers") is None:
                    es_doc["num_workers"] = workers
                if es_doc.get("tp_size") is None:
                    es_doc["tp_size"] = tp
                transform_doc["es"] = es_doc
                document["transform"] = transform_doc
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
        args.claimed = None
        raise
    step = checkpoint.name.split("-")[-1]
    passed = [
        f"{torn}, so the step before it is resumed"
        for torn in _passed_over(checkpoint.parent, checkpoint)
    ]
    if args.verbose:
        print(text, end="")
        print(f"\n  wrote {path}, resuming from step {step} on {gpus} GPU{'s' if gpus > 1 else ''}")
        if fsdp_note:
            print(f"  {fsdp_note}")
        for line in passed:
            print(f"  skipped {line}")
    else:
        print(labelled("Resuming", [f"{run} from step {step}; {run} is left as it was"])[0])
        if fsdp_note:
            print(labelled("FSDP", [fsdp_note])[0])
        for line in labelled("Skipped", passed):
            print(line)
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
            fsdp_offload=fsdp_offload,
            owned={"dir": str(out), "created": created, "parent": args},
            again=again,
        )
    )


# ---------------------------------------------------------------------------
# Adapter capability probes (zero top-level torch)
# ---------------------------------------------------------------------------


def _unsloth_unavailable() -> str | None:
    from actuator import engine
    from actuator.adapters.trl.unsloth import REPAIR

    if engine.machine() != "cuda":  # nothing to install here: its installer refuses this machine
        return (
            "the unsloth engine trains on an NVIDIA GPU, and this computer has none: train on "
            "Actuator's own engine (training.engine: actuator)"
        )
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        # Actuator's own engine measures and judges an unsloth run; Unsloth trains in its own.
        return (
            f"the trl extra is not installed here: {install_command('trl')}; Unsloth then trains "
            f"in an environment of its own: {REPAIR}"
        )
    from actuator.adapters.trl.unsloth import unsloth_unavailable

    return unsloth_unavailable()


def _vllm_unavailable() -> str | None:
    if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
        return f"the trl extra is not installed here: {install_command('trl', 'rl')}"
    from actuator.adapters.trl.methods import vllm_unavailable

    return vllm_unavailable()


def _mps_available() -> bool | None:
    if importlib.util.find_spec("torch") is None:
        return None
    from actuator.adapters.inference.chat import mps_available

    return mps_available()


def _refuse_unavailable(recipe: Any, *, runs: bool = True, read_hub: bool = True) -> None:
    """This machine's refusals of ``recipe``. ``runs``: the engine must be installed (a run); a
    dry run only validates, and the base install, with no engine, still gives its plan (the
    app's preview says whether the engine is installed, ``_preview_plan``). ``read_hub=False``:
    skip uncached Hugging Face Hub downloads (datasets, configs, tokenizers, attention kernels)
    and Arrow cache writes (used by ``actuator run --dry-run``)."""
    from actuator.recipes import named as named_mod
    engine = getattr(getattr(recipe, "trainer_settings", None), "engine", None)
    kind = getattr(getattr(recipe, "transform", None), "kind", None)
    try:
        if kind in ("embed", "rerank"):
            if not runs:
                return
            from actuator.adapters.embed import refuse_unavailable_embed

            refuse_unavailable_embed(recipe)
            return
        if kind in ("decision", "router"):
            if not runs:
                return
            from actuator.adapters.specialist import refuse_unavailable_specialist

            refuse_unavailable_specialist(recipe)
            return
        if kind == "es":
            es_cfg = getattr(recipe.transform, "es", None)
            req_backend = getattr(es_cfg, "rollout_backend", "auto") if es_cfg is not None else "auto"
            if engine == "mlx" or req_backend == "mlx":
                from actuator.adapters.mlx import mlx_missing, mlx_unavailable

                problem = mlx_unavailable()
                if problem is not None:
                    raise mlx_missing(recipe) or ActuatorRefusal(problem)
                return
            if not runs:
                return
            if req_backend == "vllm" and importlib.util.find_spec("vllm") is None:
                raise ActuatorRefusal(
                    f"transform.es.rollout_backend: vllm requires vllm to be installed "
                    f"({install_command('rl')}), or set rollout_backend: auto or torch. Nothing was run."
                )
            if importlib.util.find_spec("torch") is None:
                if req_backend == "auto" and importlib.util.find_spec("mlx_lm") is not None:
                    return
                from actuator.engine import refusal

                raise refusal(engine)
            return
        if engine == "mlx":
            from actuator.adapters.mlx import mlx_missing, mlx_unavailable

            problem = (
                mlx_unavailable(recipe) if read_hub else mlx_unavailable(recipe, read_hub=False)
            )
            if problem is not None:
                raise mlx_missing(recipe) or ActuatorRefusal(problem)
        if importlib.util.find_spec("torch") is None or importlib.util.find_spec("trl") is None:
            if engine == "mlx" or not runs:
                return  # mlx-lm trains without torch (its check is above); nothing runs
            from actuator.engine import refusal

            raise refusal(engine)
        from actuator.adapters.trl.appliance import refuse_unavailable

        if read_hub:
            refuse_unavailable(recipe)
        else:
            refuse_unavailable(recipe, read_hub=False)
    except ActuatorRefusal as exc:
        text, record = str(exc), getattr(recipe, "named_recipes", None)
        names, typed = ((), {}) if record is None else (record.names, record.overrides)
        sources: list[str] = [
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
        return f"the trl extra is not installed here: {install_command('cuda')}"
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
    canary: bool | str | Sequence[str] | None,
    judge: str | None,
    control: dict[str, Any] | None,
    early_stop: bool = False,
    safety_audit: bool = False,
    epistemic: bool = False,
    gguf_file: str | None = None,
    allow_high_lr: bool = False,
    stop_after_round: int | None = None,
    fast_tokenizer: str | None = None,
) -> Any:
    """Return recipe updated with explicit CLI v2 flags when supported."""
    from actuator.eval.spec import normalize_canary_suites

    updates: dict[str, Any] = {}
    if eval_mode is not None:
        updates["eval_mode"] = eval_mode
    if strict_gate:
        updates["strict_gate"] = True
    if export_mode is not None:
        updates["export_mode"] = export_mode
    if gguf_file is not None:
        updates["gguf_file"] = gguf_file
    suites = normalize_canary_suites(canary)
    if suites:
        updates["canary"] = True if suites == ("general",) else ",".join(suites)
    if safety_audit or "safety" in suites:
        updates["safety_audit"] = True
    if epistemic:
        updates["epistemic"] = True
    if judge is not None:
        updates["judge"] = judge
    if control is not None:
        updates["control"] = control
    if allow_high_lr:
        from actuator.recipes.schema import PreFlightSection

        existing_pf = getattr(recipe, "pre_flight", None)
        if existing_pf is not None and hasattr(existing_pf, "model_copy"):
            updates["pre_flight"] = existing_pf.model_copy(update={"allow_high_lr": True})
        else:
            updates["pre_flight"] = PreFlightSection(allow_high_lr=True)
    if stop_after_round is not None:
        if int(stop_after_round) <= 0:
            raise ActuatorRefusal("--stop-after-round must be a positive integer (>= 1).")
        from actuator.recipes.schema import is_gguf_source, offload_layers_active

        tr_settings = getattr(recipe, "trainer_settings", None)
        tr_transform = getattr(recipe, "transform", None)
        effective_gguf_file = updates.get("gguf_file", getattr(recipe, "gguf_file", None))
        is_streamed_gguf_grpo = bool(
            getattr(tr_transform, "kind", None) == "grpo"
            and not getattr(tr_settings, "use_vllm", False)
            and getattr(tr_settings, "gguf_packed", None) is not False
            and is_gguf_source(getattr(recipe, "model", ""), effective_gguf_file)
            and offload_layers_active(getattr(tr_settings, "offload_layers", None))
        )
        if getattr(tr_settings, "vllm_mode", None) != "sequential" and not is_streamed_gguf_grpo:
            raise ActuatorRefusal(
                "--stop-after-round applies only to recipes with training.vllm_mode: sequential "
                "or streamed packed-GGUF GRPO."
            )
        existing_tr = getattr(recipe, "training", None)
        if existing_tr is not None and hasattr(existing_tr, "model_copy"):
            updates["training"] = existing_tr.model_copy(
                update={"stop_after_round": int(stop_after_round)}
            )
    if fast_tokenizer is not None:
        from actuator.recipes.schema import TrainingSettings

        base_tr = updates.get("training", getattr(recipe, "training", None))
        if base_tr is not None and hasattr(base_tr, "model_copy"):
            updates["training"] = base_tr.model_copy(
                update={"fast_tokenizer": str(fast_tokenizer).strip()}
            )
        else:
            updates["training"] = TrainingSettings(fast_tokenizer=str(fast_tokenizer).strip())
    if early_stop:
        from actuator.recipes.pipeline import early_stopped

        recipe = early_stopped(recipe)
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


def _recipe_file(spec: str) -> str:
    """The recipe file ``actuator run`` reads: ``spec`` where it is a file (a file always wins),
    else the catalog recipe it names (``sft/qwen3-4b-qlora``, with or without ``.yaml``, or a
    unique name), as ``actuator recipes fetch`` finds it."""
    if Path(spec).expanduser().is_file():
        return spec
    from actuator.recipes.catalog import fetch_catalog

    try:
        return str(fetch_catalog(spec))
    except ActuatorRefusal as exc:
        why = str(exc).split(" Use list_catalog()")[0].strip().rstrip(".")
        raise ActuatorRefusal(
            f"{spec}: no such file, and not a catalog recipe ({why}). Give a path to a recipe "
            f"YAML, or a catalog id from `actuator recipes list`. Nothing was run."
        ) from None


def _refuse_merge_configuration(spec: str, path: str) -> None:
    """A model-merge configuration given to ``actuator run`` (a catalog id or a file), refused
    in one sentence with the command that reads it, as ``actuator recipes fetch`` prints it."""
    try:
        text = Path(path).read_text(encoding="utf-8")
    except (OSError, UnicodeDecodeError):
        return  # the recipe's own reading says why
    if not _is_mergekit(text):
        return
    merge = "actuator merge {} --out DIR [--data FILE]"
    how = (
        merge.format(spec)
        if Path(spec).expanduser().is_file()
        else f"actuator recipes fetch {spec} --out {Path(path).name}, then "
        + merge.format(Path(path).name)
    )
    raise ActuatorRefusal(
        f"{spec} is a model-merge configuration, which actuator merge reads, not a training "
        f"recipe: {how}. Nothing was run."
    )


def _recipe_control(path: str) -> Mapping[str, Any] | None:
    """The ``control:`` block the recipe file at ``path`` writes, as written; ``None`` where it
    writes none, or where the file cannot be read (the recipe's own reading says why)."""
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    block = raw.get("control") if isinstance(raw, dict) else None
    return block if isinstance(block, Mapping) else None


_CONTROL_FLAGS = (
    "preserve_kl",
    "replay_mix",
    "adaptive_kl",
    "adaptive_kl_ema",
    "adaptive_kl_factor",
    "preserve_safety",
    "safety_data",
)


def _read_yaml_mapping(path: str) -> dict[str, Any] | None:
    import yaml

    try:
        raw = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    return raw if isinstance(raw, dict) else None


def _run_pipeline_cli(args: Any) -> int:
    from actuator.recipes import compat, sequence

    recipe_path = Path(args.recipe)
    unsupported: list[str] = [
        flag
        for flag, val in (
            ("--eval", getattr(args, "eval", None)),
            ("--no-eval", getattr(args, "no_eval", False)),
            ("--verify-export", getattr(args, "verify_export", False)),
            ("--strict-gate", getattr(args, "strict_gate", False)),
            ("--export", getattr(args, "export_mode", None)),
            ("--canary", getattr(args, "canary", None)),
            ("--safety-canary", getattr(args, "safety_canary", False)),
            ("--preserve-safety", getattr(args, "preserve_safety", False)),
            ("--safety-data", getattr(args, "safety_data", None)),
            ("--judge", getattr(args, "judge", None)),
            ("--preserve-kl", getattr(args, "preserve_kl", None)),
            ("--replay-mix", getattr(args, "replay_mix", None)),
            ("--adaptive-kl", getattr(args, "adaptive_kl", None)),
            ("--adaptive-kl-ema", getattr(args, "adaptive_kl_ema", None)),
            ("--adaptive-kl-factor", getattr(args, "adaptive_kl_factor", None)),
            ("--agem", getattr(args, "agem", False)),
            ("--early-stop", getattr(args, "early_stop", False)),
            ("--no-cache", getattr(args, "no_cache", False)),
            ("--new-run-id", getattr(args, "new_run_id", None)),
            ("--fsdp-offload", getattr(args, "fsdp_offload", False)),
        )
        if val is not None and val is not False
    ]
    raw_gpus = getattr(args, "gpus", 1)
    if raw_gpus is not None and raw_gpus != 1:
        unsupported.append("--gpus")
    if unsupported:
        raise ActuatorRefusal(
            f"{', '.join(unsupported)} {'is' if len(unsupported) == 1 else 'are'} not accepted "
            f"on multi-stage pipeline recipes (`actuator run` applies those flags only to "
            f"single-stage training recipes). Set stage-level fields inside {recipe_path} instead "
            f"(for example `eval_mode`, `strict_gate`, `canary`, or `export_mode` on a `train` "
            f"stage, or `strict_gate` on an `eval` stage). Nothing was run.",
            code="compat_conflict",
            facts={"unsupported_flags": unsupported, "recipe": str(recipe_path)},
        )

    dry_run = bool(getattr(args, "dry_run", False))
    out_raw = getattr(args, "out", None)
    out_dir = Path(out_raw) if out_raw else Path("runs") / recipe_path.stem
    overwrite = bool(getattr(args, "overwrite", False))
    model_override = getattr(args, "model", None)
    calibration_override = getattr(args, "data", None)
    eval_override = getattr(args, "eval_data", None)
    export_anyway = bool(getattr(args, "export_anyway", False))

    # Validate the pipeline schema, stage compatibility, and input/output overlap BEFORE
    # --overwrite deletes --out.
    loaded = sequence.load_pipeline_recipe(recipe_path)
    updates: dict[str, Any] = {}
    if model_override is not None:
        updates["model"] = model_override
    if calibration_override is not None:
        updates["calibration_data"] = calibration_override
    if eval_override is not None:
        updates["eval_data"] = eval_override
    effective = loaded.model_copy(update=updates) if updates else loaded
    effective._source = loaded._source
    effective._source_sha256 = loaded._source_sha256
    compat.validate_sequence(
        effective,
        allow_hub=not dry_run,
        export_anyway=export_anyway,
        require_data=not dry_run,
    ).raise_if_incompatible()

    if not dry_run and overwrite:
        sequence.refuse_overwrite_input_overlap(out_dir, effective, recipe_path=recipe_path)
        if out_dir.is_dir():
            _discard(out_dir, created=False)

    result = sequence.run_pipeline_recipe(
        effective,
        out=out_dir,
        export_anyway=export_anyway,
        dry_run=dry_run,
        overwrite=overwrite,
        allow_hub=not dry_run,
    )
    args.claimed = Path(result["out"])
    if dry_run:
        compat_report = result["compat"]
        print(f"  pipeline plan ({result.get('name') or recipe_path.stem}) [dry-run]")
        print(f"  model: {result['model']}")
        print(f"  out:   {result['out']}")
        print(f"  compatibility: {compat_report.state}")
        for st in result["stages"]:
            print(
                f"  {st['stage_id']}: {st['input_kind']} -> {st['expected_output_kind']} "
                f"(ref16={st['reference_16bit']})"
            )
        return EXIT_OK

    print(f"  completed pipeline ({result.get('name') or recipe_path.stem}) in {result['out']}")
    print(f"  final artifact: {result['final_artifact']} ({result['final_artifact_kind']})")
    for item in pipeline_verdicts(Path(result["out"]), result.get("stages") or ()):
        print(f"  {_verdict_line(item)}")
    print(f"  receipt: {result['receipt_path']}")
    return EXIT_OK


def _cmd_run(args: Any) -> int:
    if not getattr(args, "by_train", False):
        from actuator.recipes import sequence

        spec = str(args.recipe)
        args.recipe = _recipe_file(spec)
        _refuse_merge_configuration(spec, args.recipe)
        parsed_doc = _read_yaml_mapping(args.recipe)
        if parsed_doc is not None and sequence.is_pipeline_document(parsed_doc):
            from actuator.cli import launch

            with launch.stops_on_sigterm():
                return _run_pipeline_cli(args)
        pipeline_only = [
            flag
            for flag, val in (
                ("--model", getattr(args, "model", None)),
                ("--data", getattr(args, "data", None)),
                ("--eval-data", getattr(args, "eval_data", None)),
                ("--export-anyway", getattr(args, "export_anyway", False)),
            )
            if val
        ]
        if pipeline_only:
            raise ActuatorRefusal(
                f"{', '.join(pipeline_only)} apply to multi-stage pipeline recipes, not single-stage "
                f"training recipes. Use `actuator train` or edit {args.recipe}. Nothing was run."
            )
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

    from actuator.eval.spec import normalize_canary_suites

    strict_gate = bool(getattr(args, "strict_gate", False))
    export_mode = getattr(args, "export_mode", None)
    canary_suites = normalize_canary_suites(getattr(args, "canary", None))
    canary: bool | str = (
        False
        if not canary_suites
        else (True if canary_suites == ("general",) else ",".join(canary_suites))
    )
    safety_audit = (
        bool(getattr(args, "safety_audit", False))
        or bool(getattr(args, "safety_canary", False))
        or bool(getattr(args, "preserve_safety", False))
        or ("safety" in canary_suites)
    )
    epistemic = bool(getattr(args, "epistemic", False))
    early_stop = bool(getattr(args, "early_stop", False))
    allow_high_lr = bool(getattr(args, "allow_high_lr", False))
    control = getattr(args, "control", None)
    if control is None and (
        any(getattr(args, name, None) not in (None, False) for name in _CONTROL_FLAGS)
        or bool(getattr(args, "agem", False))
    ):
        # Each flag changes the key it names in the recipe's own block and keeps the rest.
        control = parse_control_flags(args, base=_recipe_control(args.recipe))
    args.control = control
    if not getattr(args, "by_train", False):
        _refuse_typed_checks(
            args,
            eval_mode=eval_mode if has_explicit_eval else None,
            canary=canary,
            safety_audit=safety_audit,
            epistemic=epistemic,
        )
        _refuse_typed_on_mac(
            args,
            eval_mode=eval_mode,
            canary=canary,
            early_stop=early_stop,
            safety_audit=safety_audit,
            epistemic=epistemic,
        )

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
            safety_audit=safety_audit,
            epistemic=epistemic,
            allow_high_lr=allow_high_lr,
        )

    from actuator.cli import launch
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe

    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    if not launch.inside_launch() and gpus < 1:
        launch.check_gpus(raw_gpus)
    processes = None if launch.inside_launch() else gpus
    recipe = load_recipe_or_pipeline(args.recipe, processes=processes)
    if isinstance(recipe, PipelineRecipe):
        from actuator.recipes import pipeline
        from actuator.recipes.hardware import hardware_recipe_refusal

        refl_model = getattr(args, "reflection_model", None)
        refl_base = getattr(args, "reflection_api_base", None)
        recipe = _apply_pipeline_reflection_overrides(recipe, refl_model, refl_base)
        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            raise hw_refusal
        from actuator.recipes.stages import runs_agent_tasks

        if runs_agent_tasks(recipe):
            from actuator.harness.contracts import (
                DOCKER_UNAVAILABLE_CODE,
                container_runs_refusal,
                container_runtime_refusal,
            )

            if container_runs_refusal() is None:
                runtime_reason = container_runtime_refusal()
                if runtime_reason is not None:
                    raise ActuatorRefusal(
                        f"{runtime_reason} Nothing was run.", code=DOCKER_UNAVAILABLE_CODE
                    )
        pipeline.validate_document(
            recipe,
            processes=gpus,
            has_reflection_lm=bool(refl_model and str(refl_model).strip()),
            export_mode=export_mode,
        )
        run_dir = Path(args.out) if args.out is not None else Path(recipe.report)
        if getattr(args, "new_run_id", None):
            run_dir = run_dir / str(args.new_run_id)
        args.claimed = run_dir
        owned = getattr(args, "owned", None)
        plain = not (getattr(args, "verbose", False) or launch.inside_launch())
        by_train = bool(getattr(args, "by_train", False))
        # A SIGTERM (the app's Cancel) is raised through the pipeline like Ctrl-C, so what it
        # started (its vLLM server, task containers and their networks, the guard proxy, a
        # training child) is stopped on the way out, and the process still ends by SIGTERM.
        with launch.stops_on_sigterm():
            try:
                pipe_result = pipeline.run_pipeline_recipe(
                    recipe,
                    out_dir=run_dir,
                    overwrite=bool(getattr(args, "overwrite", False)),
                    dry_run=False,
                    verbose=bool(getattr(args, "verbose", False)),
                    new_run_id=None,
                    reflection_model=refl_model,
                    reflection_api_base=refl_base,
                    strict_gate=strict_gate,
                    gpus=gpus,
                    export_mode=export_mode,
                )
            except BaseException:
                if owned is not None:
                    _discard_untrained(owned, run_dir)
                raise
        if plain:
            from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

            if (run_dir / RECEIPT_FILENAME).is_file():
                document = read_receipt(run_dir)
                account = render_account(
                    document,
                    run_dir,
                    typed_flags=by_train,
                    recipe=getattr(args, "again", None),
                )
                for line in [*account, *_copies_line(document)]:
                    print(line)
        return EXIT_BLOCKED if getattr(pipe_result, "exit_code", 0) != 0 else EXIT_OK
    recipe = _apply_cli_overrides_to_recipe(
        recipe,
        eval_mode=eval_mode,
        strict_gate=strict_gate,
        export_mode=export_mode,
        canary=canary,
        judge=judge,
        control=control,
        early_stop=early_stop,
        safety_audit=safety_audit,
        epistemic=epistemic,
        gguf_file=getattr(args, "gguf_file", None),
        allow_high_lr=allow_high_lr,
        stop_after_round=getattr(args, "stop_after_round", None),
        fast_tokenizer=getattr(args, "fast_tokenizer", None),
    )
    owned = getattr(args, "owned", None)
    plain = not (getattr(args, "verbose", False) or launch.inside_launch())
    by_train = bool(getattr(args, "by_train", False))
    run_dir = launch.report_dir(args, recipe)
    if by_train:
        args.claimed = run_dir
    if not launch.inside_launch():
        from actuator.recipes import pipeline

        def plan_run() -> None:
            """What the run holds back, read and cut once (a check asked for and impossible is
            refused here), and the plan said: called by the launch after the refusals that need
            only the recipe and the model's config (a model too large for this computer), and
            before the model is downloaded, so a Hub dataset is not read for a run refused
            anyway. The split is written into the run's folder as it starts."""
            args.held_out = pipeline.plan_held_out(recipe)
            if plain and not by_train:
                for line in _plan(recipe, run_dir, None, gpus, held=args.held_out):
                    print(line, flush=True)
            elif not by_train:
                # --verbose prints no plan; a run that trains on the processor still says so, once.
                for line in _processor_note(recipe):
                    print(line, flush=True)

        args.plan_run = plan_run
    with launch.stops_on_sigterm():
        try:
            code = _run(args, recipe)
        except BaseException as exc:
            if owned is not None and not isinstance(exc, launch.LoggedRefusal):
                if _discard_untrained(owned, run_dir):
                    args.claimed = None
                    if owned.get("parent") is not None:
                        owned["parent"].claimed = None
            raise
    if getattr(args, "claimed", None) is None:
        args.claimed = run_dir
    if code == EXIT_REFUSED:
        relay_refusal()
    if owned is not None and code == EXIT_REFUSED:
        if _discard_untrained(owned, run_dir):
            args.claimed = None
            if owned.get("parent") is not None:
                owned["parent"].claimed = None
    if plain:
        from actuator.audit.receipt import RECEIPT_FILENAME, read_receipt

        if (run_dir / RECEIPT_FILENAME).is_file():
            document = read_receipt(run_dir)
            account = render_account(
                document,
                run_dir,
                typed_flags=by_train,
                recipe=getattr(args, "again", None),
            )
            for line in [*account, *_copies_line(document)]:
                print(line)
    return code


def _refuse_typed_checks(
    args: Any,
    *,
    eval_mode: str | None,
    canary: bool | str,
    safety_audit: bool = False,
    epistemic: bool = False,
) -> None:
    """``actuator run``'s own ``--canary`` / ``--safety-canary`` / ``--eval`` flags, refused as
    typed where the check the run would make does not do what is asked."""
    from actuator.eval.spec import format_canary_suites, normalize_canary_suites

    mode_as = _typed_mode(args) if eval_mode is not None else None
    suites = normalize_canary_suites(canary)
    if not suites and not safety_audit and not epistemic and mode_as is None:
        return
    from actuator.recipes import pipeline
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe

    loaded = load_recipe_or_pipeline(args.recipe)
    if isinstance(loaded, PipelineRecipe):
        return
    update: dict[str, Any] = {"eval_mode": eval_mode} if eval_mode is not None else {}
    if suites:
        update["canary"] = True if suites == ("general",) else ",".join(suites)
    if safety_audit:
        update["safety_audit"] = True
    if epistemic:
        update["epistemic"] = True
    refusal = pipeline.unmade_check(
        loaded.model_copy(update=update),
        canary_as=format_canary_suites(suites) if suites else None,
        mode_as=mode_as,
        safety_as=(
            "--safety-canary"
            if getattr(args, "safety_canary", False)
            else "--preserve-safety"
            if getattr(args, "preserve_safety", False)
            else "--eval safety"
            if safety_audit
            else None
        ),
        epistemic_as="--eval epistemic" if epistemic else None,
    )
    if refusal is not None:
        raise ActuatorRefusal(f"{refusal} Nothing was run.", code="canary_unscored")


def _refuse_typed_on_mac(
    args: Any,
    *,
    eval_mode: str | None,
    canary: bool | str,
    early_stop: bool,
    safety_audit: bool = False,
    epistemic: bool = False,
) -> None:
    """``actuator run``'s own flags that ask what the general engine makes and the Mac engine
    cannot, refused as typed where the recipe names the Mac engine."""
    from actuator.eval.spec import format_canary_suites, normalize_canary_suites

    suites = normalize_canary_suites(canary)
    flags: list[tuple[str, str]] = [
        (name, flag)
        for name, flag, asked in (
            ("canary", format_canary_suites(suites), bool(suites)),
            *(
                (name, f"--{name.replace('_', '-')}", getattr(args, name, None) is not None)
                for name in ("preserve_kl", "replay_mix", "adaptive_kl")
            ),
            ("preserve", "--agem", bool(getattr(args, "agem", False))),
            ("early_stop", "--early-stop", early_stop),
        )
        if asked
    ]
    extra_typed: list[tuple[str, str, str, str]] = []
    if getattr(args, "preserve_safety", False):
        extra_typed.append(
            ("anchor safety guardrails during training", "--preserve-safety", "leave out", "--preserve-safety")
        )
    if safety_audit and not getattr(args, "preserve_safety", False):
        s_flag = "--safety-canary" if getattr(args, "safety_canary", False) else "--eval safety"
        extra_typed.append(("run the safety calibration check", s_flag, "leave out", s_flag))
    if epistemic:
        extra_typed.append(
            ("run the epistemic calibration check", "--eval epistemic", "leave out", "--eval epistemic")
        )
    if not flags and not extra_typed:
        return
    from actuator.adapters.mlx import MLX_CANNOT, mlx_refusal
    from actuator.recipes import pipeline
    from actuator.recipes.schema import load_recipe_or_pipeline
    from actuator.recipes.stages import PipelineRecipe

    recipe = load_recipe_or_pipeline(args.recipe)
    if isinstance(recipe, PipelineRecipe) or recipe.trainer_settings.engine != "mlx":
        return
    mode = eval_mode or recipe.eval_mode
    typed = [
        (MLX_CANNOT[name], flag, "leave out", flag)
        for name, flag in flags
        if name != "canary" or mode == "fast"
    ]
    for item in extra_typed:
        if mode == "fast" or item[1] == "--preserve-safety":
            typed.append(item)
    if not typed:
        return
    own = pipeline.mac_cannot(recipe.model_copy(update={"eval_mode": mode}))
    raise ActuatorRefusal(
        mlx_refusal(
            [*own, *typed],
            engine="Remove training.engine: mlx from the recipe",
            ends="Nothing was run.",
        )
    )


def _copies_line(document: Mapping[str, Any]) -> list[str]:
    """The line saying how many copies of held-back examples were set aside, so that each
    distinct example was judged once (the receipt's ``data.copies_set_aside``)."""
    copies = (document.get("data") or {}).get("copies_set_aside")
    if not copies:
        return []
    said = (
        f"{copies:,} repeated example{'s were' if copies != 1 else ' was'} set aside, so each "
        f"held-back example was judged once and none of them was trained on."
    )
    return labelled("Copies", [said])


def _cmd_run_dry_run(
    args: Any,
    *,
    eval_mode: str | None,
    strict_gate: bool,
    export_mode: str | None,
    canary: bool | str,
    judge: str | None,
    control: dict[str, Any] | None,
    early_stop: bool = False,
    safety_audit: bool = False,
    epistemic: bool = False,
    allow_high_lr: bool = False,
) -> int:
    """Strictly read-only ``actuator run RECIPE.yaml --dry-run`` (zero disk mutation)."""
    import yaml

    from actuator.eval.spec import normalize_canary_suites

    recipe_path = Path(args.recipe)
    if not recipe_path.is_file():
        raise ActuatorRefusal(f"{recipe_path}: no such file. Give a path to a recipe YAML.")
    raw = yaml.safe_load(recipe_path.read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        raise ActuatorRefusal(f"{recipe_path}: recipe YAML must be a mapping at the top level.")

    from actuator.cli import launch
    from actuator.recipes import pipeline
    from actuator.recipes.hardware import hardware_recipe_refusal
    from actuator.recipes.schema import load_recipe_or_pipeline, parse_recipe
    from actuator.recipes.stages import is_pipeline_document

    raw_gpus = getattr(args, "gpus", None)
    gpus = 1 if raw_gpus is None else raw_gpus
    offload = bool(getattr(args, "fsdp_offload", False))
    if gpus < 1:
        try:
            launch.check_gpus(raw_gpus)
        except ActuatorRefusal as exc:
            raise _written(exc) from None

    if is_pipeline_document(raw):
        if args.out is not None:
            raw["report"] = str(args.out)
        refl_model = getattr(args, "reflection_model", None)
        refl_base = getattr(args, "reflection_api_base", None)
        if refl_model or refl_base:
            raw_steps = []
            for st in raw.get("steps") or ():
                if isinstance(st, dict) and st.get("kind") in (
                    "harness_refine",
                    "coopt",
                    "trace_repair",
                    "skillopt_sleep",
                ):
                    cfg = dict(st.get("config") or {})
                    if refl_model:
                        cfg["reflection_model"] = str(refl_model).strip()
                        if not refl_base:
                            cfg.pop("reflection_api_base", None)
                    if refl_base:
                        cfg["reflection_api_base"] = str(refl_base).strip()
                    st = {**st, "config": cfg}
                raw_steps.append(st)
            raw = {**raw, "steps": raw_steps}
        pipe_recipe = load_recipe_or_pipeline(raw, source=str(recipe_path), processes=gpus)
        with contextlib.redirect_stdout(sys.stderr):
            hw_refusal = hardware_recipe_refusal(pipe_recipe)
            if hw_refusal is not None:
                raise _written(hw_refusal) from None
            _, report = pipeline.validate_document(
                pipe_recipe,
                processes=gpus,
                has_reflection_lm=bool(refl_model and str(refl_model).strip()),
                export_mode=export_mode,
            )
        print(yaml.safe_dump(raw, sort_keys=False), end="")
        chain = " -> ".join(f"{s.id} ({s.kind})" for s in pipe_recipe.enabled_steps())
        print(f"# Pipeline steps: {chain}")
        for note in pipeline.coopt_plan_notes(pipe_recipe):
            print(f"# {note}")
        warnings = list(getattr(report, "warnings", ()) or ())
        if warnings:
            for warning in warnings:
                print(f"# Compatibility: {warning}")
        else:
            print("# Compatibility: clean (0 incompatible, 0 degraded)")
        mde_line = _pipeline_mde_line(pipe_recipe)
        if mde_line:
            print(f"# {mde_line}")
        print("# Dry run (read-only): nothing was written to disk.")
        return EXIT_OK

    if eval_mode is not None:
        raw["eval_mode"] = eval_mode
    if strict_gate:
        raw["strict_gate"] = True
    if export_mode is not None:
        raw["export_mode"] = export_mode
    gguf_file_arg = getattr(args, "gguf_file", None)
    if gguf_file_arg is not None:
        raw["gguf_file"] = gguf_file_arg
    suites = normalize_canary_suites(canary)
    if suites:
        raw["canary"] = True if suites == ("general",) else ",".join(suites)
    if safety_audit or "safety" in suites:
        raw["safety_audit"] = True
    if epistemic:
        raw["epistemic"] = True
    if judge is not None:
        raw["judge"] = judge
    if control is not None:
        raw["control"] = control
    if allow_high_lr:
        pf_block = dict(raw.get("pre_flight") or {})
        pf_block["allow_high_lr"] = True
        raw["pre_flight"] = pf_block
    stop_after_arg = getattr(args, "stop_after_round", None)
    if stop_after_arg is not None:
        training_block = dict(raw.get("training") or {})
        training_block["stop_after_round"] = int(stop_after_arg)
        raw["training"] = training_block
    fast_tok_arg = getattr(args, "fast_tokenizer", None)
    if fast_tok_arg is not None:
        training_block = dict(raw.get("training") or {})
        training_block["fast_tokenizer"] = str(fast_tok_arg).strip()
        raw["training"] = training_block
    if early_stop:
        training_block = dict(raw.get("training") or {})
        training_block.setdefault("select_best", True)
        training_block.setdefault("early_stopping_patience", 3)
        raw["training"] = training_block
    if args.out is not None:
        raw["report"] = str(args.out)

    said: list[str] = []
    recipe = parse_recipe(raw, source=str(recipe_path), processes=gpus)
    # Every refusal the run makes before its download, in the run's order
    # (launch._run_single_process, launch._relaunch): compatibility, hardware, this machine's
    # launch and memory fit, the document, then the engine's own checks (trainer_args against
    # the method's TRL config, the levers, the device), without downloading Hub datasets or
    # kernels, as `actuator train --dry-run` makes them (_train_dry_run), its notes on stderr
    # so that stdout is the YAML.
    with contextlib.redirect_stdout(sys.stderr):
        from actuator.recipes.hardware import hardware_recipe_refusal

        compat_report = pipeline.refuse_incompatible(recipe, processes=gpus)
        hw_refusal = hardware_recipe_refusal(recipe)
        if hw_refusal is not None:
            raise _written(hw_refusal) from None
        try:
            launch.check(recipe, gpus, fsdp_offload=offload, read_hub=False)
        except ActuatorRefusal as exc:
            raise _written(exc) from None
        _, val_report = pipeline.validate_document(recipe, processes=gpus)
        _refuse_unavailable(recipe, runs=False, read_hub=False)
    # What the run will judge: the rows of a file here are read and cut as the run cuts
    # them (a check asked for and impossible is refused now); a Hub dataset is read when
    # the run starts.
    held = pipeline.plan_held_out(recipe, read_hub=False)
    said = [
        *compat_report.notes(),
        *pipeline.check_summary(recipe, held),
        *pipeline.pre_flight_notes(recipe, held),
        *pipeline.outside_calls(recipe, held),
        *(f"warning: {w}" for w in (getattr(val_report, "warnings", ()) or ())),
        *_processor_note(recipe),
        *(f"Compatibility: {w}" for w in getattr(val_report, "warnings", ()) or ()),
    ]

    print(yaml.safe_dump(raw, sort_keys=False), end="")
    for line in said:
        print(f"# {line}")
    print("# Dry run (read-only): nothing was written to disk.")
    return EXIT_OK


PROCESSOR_NOTE = (
    "Training runs on the processor: Actuator found no supported GPU it can train on. It works "
    "but is slow, and it is not recommended for more than the built-in sample or the smallest "
    "model; for real training, use a computer with an NVIDIA graphics card, an Apple silicon Mac, "
    "or another supported GPU."
)

MAC_PROCESSOR_NOTE = (
    "On this Mac this recipe runs on the processor, not the Mac's graphics, because it names no "
    "device. It works but is slow, and it is not recommended for more than the built-in sample or "
    "the smallest model. To use the Mac's graphics, add `device: mps` and `dtype: float32` under "
    "`training:`, or use the Mac's own engine (`engine: mlx`) where the recipe allows it; "
    "`actuator train` chooses one of these by itself."
)


def _processor_note(recipe: Any) -> list[str]:
    """The standing note where the run trains on the processor, by :func:`_plan`'s own rule for
    where it trains: :data:`PROCESSOR_NOTE` where this computer has no graphics card it can train
    on (``hardware.detect`` gives ``cpu``: no NVIDIA driver, or every card hidden by
    ``CUDA_VISIBLE_DEVICES``); :data:`MAC_PROCESSOR_NOTE` on an Apple Silicon Mac where the
    recipe's engine is not mlx and it declares no ``training.device`` (the general engine then
    trains on the processor: ``appliance.appliance_device`` takes MPS only when declared; a
    recipe declaring ``device: cpu`` chose the processor and is told nothing); else nothing (a
    graphics card, this Mac through mlx or ``training.device: mps``, or the unsloth engine,
    which ``engine.unavailable`` refuses off an NVIDIA GPU before it trains). Stdlib and
    ``hardware`` only, so the recipe check (``actuator validate``, ``POST /v0/validate``) says
    it without torch."""
    from actuator.recipes import hardware

    settings = getattr(recipe, "trainer_settings", None)
    device = getattr(settings, "device", None)
    if getattr(settings, "engine", None) in ("mlx", "unsloth") or device in ("mps", "cuda", "xpu"):
        return []
    kind = hardware.detect().kind
    if kind == "cpu":
        return [] if hardware.other_gpu_accelerator() else [PROCESSOR_NOTE]
    if kind == "mps" and device is None:
        return [MAC_PROCESSOR_NOTE]
    return []


def _plan(
    recipe: Any,
    folder: Path,
    data: str | None,
    gpus: int,
    notes: Sequence[str] = (),
    *,
    held: Any = None,
) -> list[str]:
    """The plan said before a run: ``held`` is what it holds back (``pipeline.plan_held_out``)
    where its split is not written yet, else the split its dataset names is read. Its notes say
    why no check is made where none is, how many copies of held-back examples are set aside, and
    every call to a service outside this computer (``pipeline.outside_calls``)."""
    from actuator.recipes import hardware

    dataset = getattr(getattr(recipe, "transform", None), "dataset", None)
    environment = getattr(getattr(recipe, "transform", None), "environment", None)
    settings = getattr(recipe, "trainer_settings", None)
    split = None
    notes = list(notes)
    if dataset and rows.split_parts(dataset) is not None:
        record = Path(dataset).expanduser().parent / "split.json"
        if record.is_file():
            split = json.loads(record.read_text(encoding="utf-8"))
    elif held is not None and held.counts() is not None:
        counts = held.counts()
        split = {
            "source": {"path": held.source},
            "rows": counts["rows"],
            "shape": held.rows.shape,
            "unseen": held.parts["unseen"],
            **({"dev": held.parts["dev"]} if held.parts.get("dev") else {}),
            "copies_set_aside": counts["copies_set_aside"],
        }
    if held is not None and held.advisory:
        notes.append(held.advisory)
    if split and split.get("copies_set_aside"):
        copies = split["copies_set_aside"]
        notes.append(
            f"{copies:,} repeated example{'s are' if copies != 1 else ' is'} set aside, so each "
            f"held-back example is judged once and none of them is trained on"
        )
    if hasattr(recipe, "transform"):
        from actuator.recipes import pipeline

        notes += pipeline.pre_flight_notes(recipe, held)
        notes += pipeline.outside_calls(recipe, held)
    if getattr(settings, "engine", None) == "mlx" or getattr(settings, "device", None) == "mps":
        where = "this Mac"
    elif getattr(settings, "device", None) == "cpu" or hardware.detect().kind != "cuda":
        where = "this computer's processor (CPU)"
        notes += _processor_note(recipe)
    else:
        from actuator.cli import launch

        where = "an NVIDIA GPU" if gpus == 1 else f"{gpus} NVIDIA GPUs"
        if launch._serves(recipe):
            where += ", and another for vLLM's server"
    name = data or (split["source"]["path"] if split else str(environment or dataset))
    return render_plan(
        recipe, folder=folder, data=name, split=split, where=where, notes=notes, gpus=gpus
    )


def _run(args: Any, recipe: Any) -> int:
    from actuator.cli import launch

    if not launch.inside_launch():
        return launch.relaunch(args, recipe)
    from actuator.recipes.pipeline import run_recipe

    return run_recipe(args)


def _discard_untrained(owned: dict[str, Any], run_dir: Path) -> bool:
    from actuator.recipes.pipeline import RUN_ARTIFACTS

    if (
        not any((run_dir / name).exists() for name in RUN_ARTIFACTS)
        and not (run_dir / "checkpoints").exists()
    ):
        _discard(Path(owned["dir"]), created=bool(owned["created"]))
        return True
    return False


# ---------------------------------------------------------------------------
# stop / doctor / explain
# ---------------------------------------------------------------------------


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


def _doctor(*, models: bool = True) -> dict[str, Any]:
    """Hardware, libraries, engines, tools, disk space, and model fit report. ``models``: with
    the listed models' fit and the default model (:func:`_doctor_models`), which read each listed
    model's files, from the Hugging Face Hub where they are not on this computer; without, both
    are ``None`` (the server learns them off the request, ``server/learned.py``)."""
    import importlib.metadata
    import platform

    from actuator.adapters.mlx import mlx_unavailable
    from actuator.harness.contracts import container_runs_refusal, container_runtime_refusal
    from actuator.recipes import hardware

    def version(name: str) -> str | None:
        if name == "actuator":
            from actuator import version as own

            return own()
        if name == "unsloth":  # in Unsloth's own environment beside this one, where it is there
            from actuator.adapters.trl.unsloth import installed_version

            return installed_version()
        try:
            return importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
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
        else f"the trl extra is not installed here: {install_command('trl')}"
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
        f"(downloaded automatically on first `actuator export --gguf` when online)."
        if missing
        else None
    )
    listed = _doctor_models(machine) if models else {"models": None, "default_model": None}
    host = hardware.host_memory()
    from actuator.eval.providers import detect_local_clis

    local_clis = detect_local_clis()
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
        # Why this OS cannot run agent-task containers at all (None on Linux), and whether the
        # Docker runtime (>= 28) is currently ready (None when ready).
        "agent_tasks": container_runs_refusal(),
        "agent_tasks_runtime": container_runtime_refusal(),
        "other_gpu": hardware.other_gpu_accelerator() if machine.kind == "cpu" else None,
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
        "local_clis": local_clis,
        "hugging_face": hub,
        "hub": {"signed_in": hub.get("token_saved"), "offline": hub.get("offline")},
        "telemetry": {"DO_NOT_TRACK": os.environ.get("DO_NOT_TRACK")},
        "disk": [disk(place) for place in places],
        "disk_free_gib": {
            "root": disk(hardware.home())["free_gib"],
            "hf_home": disk(Path(hub["cache"]))["free_gib"] if hub["installed"] else None,
        },
        **listed,
        "home": str(hardware.home()),
    }


def _doctor_models(machine: Any) -> dict[str, Any]:
    """The report's ``models`` (each listed model's fit here, ``hardware.fits``) and
    ``default_model`` (the one ``train`` trains without ``--model``, ``hardware.default_model``).
    Both read each listed model's files, from the Hugging Face Hub where they are not on this
    computer."""
    from actuator.recipes import hardware

    try:
        entry, why = hardware.default_model(machine)
    except Exception:  # noqa: BLE001 - doctor reports hardware fit best-effort
        entry, why = None, "model fit check unavailable"
    try:
        model_fits = hardware.fits(machine)
    except Exception:  # noqa: BLE001 - doctor reports hardware fit best-effort
        model_fits = []
    return {
        "models": model_fits,
        "default_model": {
            "id": entry["id"] if entry else None,
            "revision": entry["revision"] if entry else None,
            "reason": why,
        },
    }


_JOINS = "Comes with the Training Engine, which is not installed on this computer yet."


def _doctor_plain(report: Mapping[str, Any]) -> dict[str, dict[str, str]]:
    """For each engine and tool of ``report`` (:func:`_doctor`'s) that is not ready, one sentence
    for a person using the app, from the report's facts alone: what is true of it on this
    computer, naming no flag, command, setting key, library or file path (``errors.plain``'s
    rule); ``{"engines": {name: sentence}, "tools": {name: sentence}}``. What cannot run here says
    so; the command line's reasons (``engines``, ``tools``) keep their own words."""
    from actuator import engine

    packages, device = report["packages"], report["device"]
    trains = packages.get("torch") is not None and packages.get("trl") is not None
    apple = report["os"]["system"] == "Darwin" and report["os"]["machine"] == "arm64"
    nvidia = "Trains only on an NVIDIA graphics card, and this computer has none."

    def unsloth() -> str:
        missing = packages.get("unsloth") is None
        if device != "cuda":
            return nvidia
        if not trains:
            return (
                "Needs the Training Engine and the Unsloth add-on, neither installed on this "
                "computer yet."
                if missing
                else "Needs the Training Engine, which is not installed on this computer yet."
            )
        if missing:
            return "The Unsloth add-on is not installed on this computer yet."
        from actuator.adapters.trl.unsloth import environment_problem

        if environment_problem() is not None:  # left beside a newer TRL, or another version's
            return "The Unsloth add-on needs installing again for this version of Actuator."
        return "Installed, but it cannot use this computer's NVIDIA graphics card."

    def vllm() -> str:
        if device != "cuda":
            return (
                "Runs only on an NVIDIA graphics card, which this computer does not have; "
                "training works without it."
            )
        if packages.get("vllm") is None:
            return "Not installed on this computer; training works without it."
        if not trains:
            return "Needs the Training Engine, which is not installed on this computer yet."
        return (
            "Installed, but the training libraries here cannot use it; training works without it."
        )

    said = {
        "actuator": lambda: _JOINS,
        "trl": lambda: _JOINS,
        "unsloth": unsloth,
        "mlx": lambda: (
            _JOINS if apple else "Trains only on a Mac with Apple silicon, and this computer is "
            "not one."
        ),
        "vllm": vllm,
    }
    engines = {
        name: said[name]()
        for name, why in report["engines"].items()
        if why is not None and name in said
    }
    tools = {}
    if report["tools"].get("gguf") is not None:
        tools["gguf"] = (
            "The tools that make a model file are not on this computer yet. They are downloaded "
            "the first time a model file is made, and come with the Training Engine."
            if engine.tools_published()
            else "The tools that make a model file are not made for this kind of computer."
        )
    return {"engines": engines, "tools": tools}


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
    if report.get("agent_tasks"):
        print(f"- agent tasks: {report['agent_tasks']}")
    elif report.get("agent_tasks_runtime"):
        print(f"- agent tasks: {report['agent_tasks_runtime']}")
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
    print("- local CLIs:")
    for cli_info in report.get("local_clis") or ():
        if cli_info.get("installed"):
            ver = f" ({cli_info['version']})" if cli_info.get("version") else ""
            print(
                f"  - {cli_info['name']} [{cli_info['spec_prefix']}]: "
                f"{cli_info['command']}{ver}"
            )
        else:
            print(f"  - {cli_info['name']} [{cli_info['spec_prefix']}]: not found")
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


def _read_pipeline_receipt(run_dir: Path) -> dict[str, Any] | None:
    """Return the parsed JSON object if ``<run_dir>/receipt.json`` is an ``actuator.pipeline/v1``
    document, else ``None``."""
    receipt_file = run_dir / "receipt.json"
    if not receipt_file.is_file():
        return None
    try:
        raw = json.loads(receipt_file.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if isinstance(raw, dict) and raw.get("schema") == "actuator.pipeline/v1":
        return raw
    return None


def verify_pipeline_receipt(run_dir: Path, document: Mapping[str, Any]) -> list[str]:
    """Verify an ``actuator.pipeline/v1`` receipt, every sealed stage receipt, and every eval
    stage's ``quantized.json`` verdict against its recorded SHA-256 digest and ``.sha256`` file."""
    from actuator.audit.evidence import digest_file, digest_problems
    from actuator.recipes import sequence

    problems = list(digest_problems(run_dir / "receipt.json"))
    root = run_dir.resolve()
    for stage in document.get("stages") or ():
        if not isinstance(stage, Mapping):
            continue
        stage_id = str(stage.get("stage_id") or "")
        rel = stage.get("receipt_path")
        expected = stage.get("receipt_sha256")
        stage_doc: Mapping[str, Any] | None = None
        stage_path: Path | None = None
        if isinstance(rel, str) and rel:
            stage_path = (run_dir / rel).resolve()
            if not stage_path.is_relative_to(root) or not stage_path.is_file():
                problems.append(f"{rel}: missing stage receipt")
                stage_path = None
            else:
                problems.extend(digest_problems(stage_path))
                if isinstance(expected, str) and expected:
                    actual = digest_file(stage_path)
                    if actual != expected:
                        problems.append(
                            f"{rel}: digest mismatch (expected {expected}, got {actual})"
                        )
                try:
                    parsed_stage = json.loads(stage_path.read_text(encoding="utf-8"))
                except (OSError, ValueError):
                    parsed_stage = None
                if isinstance(parsed_stage, Mapping):
                    stage_doc = parsed_stage
                else:
                    problems.append(f"{rel}: malformed stage receipt JSON")

        if stage.get("kind") == "eval":
            q_path = run_dir / stage_id / "quantized.json"
            made = stage.get("output_artifact")
            if not q_path.is_file() and isinstance(made, str) and made:
                q_path = Path(made) / "quantized.json"

            expected_q_sha = stage.get("quantized_sha256")
            if not expected_q_sha and stage_doc is not None:
                expected_q_sha = stage_doc.get("quantized_sha256")
            stage_meta = stage_doc.get("metadata") if isinstance(stage_doc, Mapping) else None
            expects_quantized = bool(expected_q_sha) or (
                isinstance(stage_meta, Mapping) and bool(stage_meta.get("quantized_file"))
            )

            if q_path.is_file() or expects_quantized:
                if not q_path.is_file():
                    problems.append(f"{stage_id}/quantized.json: missing quantized verdict")
                else:
                    for q_prob in digest_problems(q_path):
                        problems.append(f"{stage_id}/{q_prob}")
                    if isinstance(expected_q_sha, str) and expected_q_sha:
                        actual_q = digest_file(q_path)
                        if actual_q != expected_q_sha:
                            problems.append(
                                f"{stage_id}/quantized.json: digest mismatch "
                                f"(expected {expected_q_sha}, got {actual_q})"
                            )
                    try:
                        q_doc = json.loads(q_path.read_text(encoding="utf-8"))
                    except (OSError, ValueError):
                        q_doc = None
                    if not isinstance(q_doc, Mapping) or not isinstance(q_doc.get("files"), list):
                        problems.append(
                            f"{stage_id}/quantized.json: malformed quantized verdict JSON"
                        )

            if stage_doc is not None and stage_path is not None:
                recorded_art_digest = stage_doc.get("artifact_digest")
                out_art = stage_doc.get("output_artifact")
                if (
                    isinstance(recorded_art_digest, str)
                    and recorded_art_digest
                    and isinstance(out_art, str)
                    and out_art
                ):
                    current_art_digest = sequence._compute_artifact_digest(
                        out_art, stage_path.parent
                    )
                    if current_art_digest != recorded_art_digest:
                        problems.append(
                            f"{stage_id}: stage artifact digest mismatch "
                            f"(expected {recorded_art_digest}, got {current_art_digest})"
                        )
    return problems


def pipeline_verdicts(run_dir: Path, stages: Sequence[Any]) -> list[dict[str, Any]]:
    """Each eval stage's comparison, as its ``quantized.json`` (``eval/quantized.py``) records
    it: one entry per judged file with its numbers (:func:`verdict_item`), or the stage and
    ``missing`` where the file cannot be read (never a number it does not hold)."""
    found: list[dict[str, Any]] = []
    for stage in stages:
        if not isinstance(stage, Mapping) or stage.get("kind") != "eval":
            continue
        stage_id = str(stage.get("stage_id"))
        path = run_dir / stage_id / "quantized.json"
        made = stage.get("output_artifact")  # a stage resumed from another folder judged there
        if not path.is_file() and isinstance(made, str) and made:
            path = Path(made) / "quantized.json"
        try:
            doc = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            doc = None
        if not isinstance(doc, Mapping) or not isinstance(doc.get("files"), list):
            found.append({"stage_id": stage_id, "missing": str(path)})
            continue
        entries = [entry for entry in (doc.get("files") or ()) if isinstance(entry, Mapping)]
        if entries:
            for idx, entry in enumerate(entries):
                found.append(
                    {
                        "stage_id": stage_id,
                        **verdict_item(doc, entry, include_document_verdicts=(idx == 0)),
                    }
                )
        elif (
            _summarize_long_context(doc) is not None or _summarize_agent_verdict(doc) is not None
        ):
            found.append(
                {
                    "stage_id": stage_id,
                    **verdict_item(
                        doc,
                        {"file": doc.get("runtime") or "eval"},
                        include_document_verdicts=True,
                    ),
                }
            )
    return found


def _is_strict_int(value: Any) -> bool:
    return isinstance(value, int) and not isinstance(value, bool)


def _extract_p_value(block: Mapping[str, Any]) -> float:
    for key in ("p_one_sided", "p_value"):
        val = block.get(key)
        if isinstance(val, (int, float)) and not isinstance(val, bool) and math.isfinite(float(val)):
            return float(val)
    return 1.0


def _summarize_long_context(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    """Compact long-context recall summary from ``quantized.json['long_context_recall']``."""
    lc = doc.get("long_context_recall")
    if not isinstance(lc, Mapping):
        return None
    raw_lengths = lc.get("lengths")
    rows: list[Mapping[str, Any]] = []
    if isinstance(raw_lengths, Sequence) and not isinstance(raw_lengths, (str, bytes)):
        rows = [r for r in raw_lengths if isinstance(r, Mapping)]
    elif isinstance(raw_lengths, Mapping):
        rows = [
            {"context": k, **v} for k, v in raw_lengths.items() if isinstance(v, Mapping)
        ]
    passed = lc.get("overall_passed")
    total = lc.get("overall_total")
    ref_passed = lc.get("reference_overall_passed")
    max_len = 0
    sum_p = 0
    sum_t = 0
    for entry_row in rows:
        ctx = entry_row.get("context")
        try:
            max_len = max(max_len, int(ctx))
        except (TypeError, ValueError):
            pass
        p = entry_row.get("passed")
        t = entry_row.get("total")
        if _is_strict_int(p) and _is_strict_int(t):
            sum_p += p
            sum_t += t
    final_p = int(passed) if _is_strict_int(passed) else sum_p
    final_t = int(total) if _is_strict_int(total) else sum_t
    if final_t <= 0 and not rows:
        return None
    out: dict[str, Any] = {
        "passed": final_p,
        "total": final_t,
        "max_length": max_len or None,
        "kv_quant": lc.get("kv_quant"),
        "lengths": [dict(r) for r in rows],
    }
    if _is_strict_int(ref_passed):
        out["reference_passed"] = int(ref_passed)
    return out


def _summarize_agent_verdict(doc: Mapping[str, Any]) -> dict[str, Any] | None:
    """Compact paired agent-loop summary from ``quantized.json['agent_verdict']``."""
    av = doc.get("agent_verdict")
    if not isinstance(av, Mapping):
        return None
    envs = av.get("envs")
    if not isinstance(envs, Mapping):
        envs = {}
    overall = av.get("overall") if isinstance(av.get("overall"), Mapping) else None
    regressed: list[str] = []
    sum_q = 0
    sum_r = 0
    sum_t = 0
    tc_schema = (
        (av.get("tool_call_json") or {}).get("schema_adherence")
        if isinstance(av.get("tool_call_json"), Mapping)
        else None
    )
    if isinstance(tc_schema, Mapping):
        tqp, trp, ttot = (
            tc_schema.get("quant_passed"),
            tc_schema.get("ref_passed"),
            tc_schema.get("total"),
        )
        if _is_strict_int(tqp) and _is_strict_int(trp) and _is_strict_int(ttot):
            sum_q += tqp
            sum_r += trp
            sum_t += ttot
            if tqp < trp and _extract_p_value(tc_schema) <= 0.05:
                regressed.append("tool_call_json")
    for env_name, stats in envs.items():
        if not isinstance(stats, Mapping):
            continue
        qp = stats.get("quant_passed")
        rp = stats.get("ref_passed")
        tot = stats.get("total")
        if _is_strict_int(qp) and _is_strict_int(rp) and _is_strict_int(tot):
            sum_q += qp
            sum_r += rp
            sum_t += tot
            if qp < rp and _extract_p_value(stats) <= 0.05:
                regressed.append(str(env_name))
    q_pass = (
        int(overall["quant_passed"])
        if overall and _is_strict_int(overall.get("quant_passed"))
        else sum_q
    )
    r_pass = (
        int(overall["ref_passed"])
        if overall and _is_strict_int(overall.get("ref_passed"))
        else sum_r
    )
    total = (
        int(overall["total"])
        if overall and _is_strict_int(overall.get("total"))
        else sum_t
    )
    if total <= 0 and not envs and not regressed:
        return None
    return {
        "quant_passed": q_pass,
        "ref_passed": r_pass,
        "total": total,
        "regressed_envs": regressed,
        "envs": dict(envs),
    }


def verdict_item(
    document: Mapping[str, Any],
    entry: Mapping[str, Any],
    *,
    include_document_verdicts: bool = True,
) -> dict[str, Any]:
    """One judged file's numbers, flat, as its ``quantized.json`` (``eval/quantized.py``) holds
    them: the comparison's window as judged and as asked for, the spread ``llama-perplexity``
    prints with its means, where the speed was measured, and any long-context recall or paired
    agent-environment verdict recorded on the entry (or document, when ``include_document_verdicts``
    is true). Every one is ``None`` where the record does not hold it, and :func:`comparison_line`
    then says nothing of it."""
    div = entry.get("divergence_at_32") or {}
    sanity = entry.get("sanity") or {}
    measured = entry.get("measured_on") or {}
    lc = _summarize_long_context(entry)
    if lc is None and include_document_verdicts:
        lc = _summarize_long_context(document)
    av = _summarize_agent_verdict(entry)
    if av is None and include_document_verdicts:
        av = _summarize_agent_verdict(document)
    return {
        "file": entry.get("file"),
        "type": entry.get("type"),
        "kld_mean": entry.get("kld_mean"),
        "kld_stderr": entry.get("kld_stderr"),
        "top_token_agreement": entry.get("top_token_agreement"),
        "exact_match_rate": div.get("exact_match_rate"),
        "token_match_rate": div.get("token_match_rate_32"),
        "n_prompts": div.get("n_prompts"),
        "rollout_tokens": div.get("rollout_tokens"),
        "sanity_passed": sanity.get("passed") if sanity else None,
        "generated_tokens_per_second": entry.get("generated_tokens_per_second"),
        "measured_on": measured.get("backends"),
        "context": document.get("context"),
        "requested_context": document.get("requested_context"),
        "long_context_recall": lc,
        "agent_verdict": av,
    }


def _number(value: Any) -> str:
    """A recorded spread with four decimals, or its one significant digit where four decimals
    would print it as zero."""
    text = f"{value:.4f}"
    return text if float(text) > 0 else f"{value:.1g}"


def comparison_line(item: Mapping[str, Any]) -> str:
    """What one file's comparison holds, in plain words and nothing more: the KLD with its
    spread and the window it was read at, the share of tokens whose top choice is the 16-bit
    model's, how many of the greedy replies match it token for token, whether they are sane,
    and the speed with what it was measured on."""
    parts: list[str] = []
    kld = item.get("kld_mean")
    if isinstance(kld, (int, float)):
        text = f"KLD {kld:.4f}"
        spread = item.get("kld_stderr")
        if isinstance(spread, (int, float)):
            text += f" ± {_number(spread)}"
        window, asked = item.get("context"), item.get("requested_context")
        if isinstance(window, int):
            text += f" ({window:,}-token windows"
            if isinstance(asked, int) and asked != window:
                text += (
                    f"; {asked:,} was asked for, {window:,} is the most the comparison reads"
                )
            text += ")"
        parts.append(text)
    top = item.get("top_token_agreement")
    if isinstance(top, (int, float)):
        parts.append(f"same top token {top:.1%}")
    rate, count = item.get("exact_match_rate"), item.get("n_prompts")
    if isinstance(rate, (int, float)) and isinstance(count, int) and count:
        length = item.get("rollout_tokens")
        first = f"first {length} tokens" if isinstance(length, int) and length > 0 else "replies"
        parts.append(
            f"{first} identical to the 16-bit model's on {round(rate * count)} of {count} prompts"
        )
    match = item.get("token_match_rate")
    if isinstance(match, (int, float)):
        parts.append(f"{match:.0%} of those tokens the same")
    if item.get("sanity_passed") is not None:
        # Sane as far as the rollouts reach: a reply cut at the token cap is not one that ended.
        length = item.get("rollout_tokens")
        replies = f"{length}-token replies" if isinstance(length, int) and length > 0 else "replies"
        parts.append(
            f"{replies} sane" if item["sanity_passed"] else "reply warnings (see quantized.json)"
        )
    speed = item.get("generated_tokens_per_second")
    if isinstance(speed, (int, float)):
        on = item.get("measured_on")
        parts.append(f"{speed:.1f} tok/s generated" + (f" on {on}" if on else ""))
    lc = item.get("long_context_recall")
    if isinstance(lc, Mapping) and isinstance(lc.get("total"), int) and lc["total"] > 0:
        lc_text = f"long-context recall {lc['passed']}/{lc['total']}"
        if isinstance(lc.get("max_length"), int) and lc["max_length"] > 0:
            lc_text += f" (up to {lc['max_length']:,} tokens)"
        parts.append(lc_text)
    av = item.get("agent_verdict")
    if isinstance(av, Mapping) and isinstance(av.get("total"), int) and av["total"] > 0:
        av_text = (
            f"agent verdict {av['quant_passed']}/{av['total']} "
            f"(ref {av['ref_passed']}/{av['total']})"
        )
        regressed = av.get("regressed_envs") or ()
        if regressed:
            av_text += f" [regressed: {', '.join(str(e) for e in regressed)}]"
        parts.append(av_text)
    return ", ".join(parts)


def _verdict_line(item: Mapping[str, Any]) -> str:
    """One eval stage's comparison of one file in a line: what it holds, nothing more."""
    if item.get("missing"):
        return f"verdict {item['stage_id']}: no comparison could be read ({item['missing']})"
    parts = [f"verdict {item['stage_id']}: {item.get('file')}", comparison_line(item)]
    return ", ".join(part for part in parts if part)


def _render_pipeline_plain(document: Mapping[str, Any]) -> list[str]:
    name = document.get("name") or "pipeline"
    stages = [s for s in (document.get("stages") or ()) if isinstance(s, Mapping)]
    lines = [
        f"Pipeline: {name}",
        f"Model: {document.get('model')}",
        f"Stages: {len(stages)}",
        f"Final artifact: {document.get('final_artifact')}",
    ]
    for st in stages:
        lines.append(
            f"Stage {st.get('stage_id')} ({st.get('kind')}): {st.get('status')} -> "
            f"{st.get('output_artifact')}"
        )
    lines.extend(_verdict_line(item) for item in document.get("verdicts") or ())
    return lines


def _render_pipeline_lines(document: Mapping[str, Any], *, markdown: bool = False) -> list[str]:
    name = document.get("name") or "pipeline"
    stages = [s for s in (document.get("stages") or ()) if isinstance(s, Mapping)]
    if markdown:
        lines = [
            f"# Pipeline: {name}",
            "",
            f"- **Model:** `{document.get('model')}`",
            f"- **Stages:** {len(stages)}",
            f"- **Final artifact:** `{document.get('final_artifact')}` "
            f"({document.get('final_artifact_kind')})",
        ]
        if document.get("reference_16bit"):
            lines.append(f"- **16-bit reference:** `{document.get('reference_16bit')}`")
        if stages:
            lines.append("")
            lines.append("## Stages")
            for st in stages:
                lines.append(
                    f"- `{st.get('stage_id')}` ({st.get('kind')}): {st.get('status')} -> "
                    f"`{st.get('output_artifact')}` ({st.get('artifact_kind')})"
                )
        verdicts = document.get("verdicts") or []
        if verdicts:
            lines.append("")
            lines.append("## Verdict")
            lines.extend(f"- {_verdict_line(item)}" for item in verdicts)
        problems = document.get("integrity_problems") or []
        if problems:
            lines.append("")
            lines.append("## Evidence integrity")
            for problem in problems:
                lines.append(f"- MISMATCH: {problem}")
        return lines
    lines = [
        f"Pipeline: {name}",
        f"Model: {document.get('model')}",
        f"Stages: {len(stages)}",
    ]
    for st in stages:
        lines.append(
            f"  - {st.get('stage_id')} ({st.get('kind')}): {st.get('status')} -> "
            f"{st.get('output_artifact')} ({st.get('artifact_kind')})"
        )
    lines.append(
        f"Final artifact: {document.get('final_artifact')} ({document.get('final_artifact_kind')})"
    )
    if document.get("reference_16bit"):
        lines.append(f"16-bit reference: {document.get('reference_16bit')}")
    lines.extend(_verdict_line(item) for item in document.get("verdicts") or ())
    for problem in document.get("integrity_problems") or ():
        lines.append(f"  MISMATCH: {problem}")
    return lines


def _resolve_explain_bundle_dir(path: Path) -> Path | None:
    """Return the exported bundle directory when ``path`` points at one, else ``None``.

    Normal run directories (which hold a top-level ``receipt.json`` alongside an optional
    ``bundle/`` output subdirectory) stay on the standard ``verify_receipt`` path.
    """
    if path.is_file() and path.name == "bundle_manifest.json":
        return path.parent
    if (path / "bundle_manifest.json").is_file():
        return path
    if (
        not (path / "receipt.json").is_file()
        and (path / "bundle" / "bundle_manifest.json").is_file()
    ):
        return path / "bundle"
    return None


def _render_bundle_plain(
    document: Mapping[str, Any],
    receipt_doc: Mapping[str, Any] | None = None,
) -> list[str]:
    """Plain-English explanation for an exported harness/model delivery bundle."""
    from actuator.audit import narrate

    kind = str(document.get("artifact_kind") or "bundle").replace("_", " ")
    acl = document.get("acl_scope") or "unspecified"
    sha = str(document.get("bundle_sha256") or "")
    sha_clause = f", SHA-256 {sha[:16]}..." if sha else ""
    parts: list[str] = []
    if document.get("has_adapter"):
        parts.append("model adapter")
    if document.get("has_harness_patch"):
        parts.append("harness patch")
    if document.get("has_verdict"):
        parts.append("paired verdict")
    if document.get("has_receipt"):
        parts.append("bundled receipt")
    contents = ", ".join(parts) if parts else "manifest files"
    total = int(document.get("file_count") or 0)
    verified = int(document.get("verified_file_count") or 0)
    problems = list(document.get("integrity_problems") or ())
    if not problems:
        verify_clause = f"{verified} of {total} file(s) verified against bundle_manifest.json"
    else:
        verify_clause = (
            f"{verified} of {total} file(s) verified against bundle_manifest.json "
            f"({len(problems)} integrity problem(s))"
        )
    out = [
        (
            f"Exported {kind} bundle (access scope '{acl}'{sha_clause}): "
            f"contains {contents}; {verify_clause}."
        )
    ]

    model = document.get("model")
    run_id = document.get("run_id")
    if model or run_id:
        identity = (
            f"run '{run_id}' on model '{model}'"
            if (run_id and model)
            else (f"model '{model}'" if model else f"run '{run_id}'")
        )
        out.append(f"Bundled provenance records {identity}.")

    hv = document.get("harness_verdict")
    receipt_has_hv = bool(
        isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("harness_verdict"), Mapping)
    )
    reasoning_said = False
    if isinstance(receipt_doc, Mapping):
        try:
            out.extend(narrate.render_receipt_plain(receipt_doc))
            receipt_hv = receipt_doc.get("harness_verdict")
            reasoning_said = "trained_reasoning" in receipt_doc or (
                isinstance(receipt_hv, Mapping) and "trained_reasoning" in receipt_hv
            )
        except (KeyError, TypeError, ValueError):
            gate = document.get("ship_gate")
            if isinstance(gate, Mapping):
                status = str(gate.get("status") or "unknown").upper()
                reason = str(gate.get("reason") or "").strip()
                out.append(
                    f"Bundled ship-gate verdict: {status}" + (f" ({reason})." if reason else ".")
                )

    if isinstance(hv, Mapping) and not receipt_has_hv:
        out.extend(narrate.plain_harness_verdict(hv))
        reasoning_said = reasoning_said or "trained_reasoning" in hv
    elif not isinstance(hv, Mapping) and isinstance(document.get("verdict_summary"), Mapping):
        vs = document["verdict_summary"]
        metric = vs.get("primary_metric") or "avg@k"
        verdict = vs.get("verdict") or "indeterminate"
        base_v = vs.get("base_avg_at_k")
        cand_v = vs.get("candidate_avg_at_k")
        delta_v = vs.get("delta_avg_at_k")
        if all(isinstance(v, (int, float)) for v in (base_v, cand_v, delta_v)):
            out.append(
                f"Bundled harness verdict ({metric}): {float(base_v):.3f} -> "
                f"{float(cand_v):.3f} (delta {float(delta_v):+.3f}, verdict: {verdict})."
            )
    if not reasoning_said:
        if document.get("reasoning_warning"):
            out.append(f"Warning: {document['reasoning_warning']}")
        elif document.get("has_adapter"):
            from actuator.harness.contracts import reasoning_advice

            advice = reasoning_advice(document.get("trained_reasoning"))
            if advice:
                out.append(advice)
    return out


def _explain_bundle_dir(
    bundle_dir: Path,
    *,
    as_md: bool = False,
    verbose: bool = False,
) -> tuple[list[str], dict[str, Any], Mapping[str, Any] | None, int]:
    """Verify and render an exported delivery bundle directory using ``bundle_manifest.json``."""
    from actuator.audit.receipt import EVIDENCE_NOT_VERIFIED, WIDTH, ReceiptError, read_receipt
    from actuator.eval.harness_verdict import verify_harness_bundle

    verified_ok, problems = verify_harness_bundle(bundle_dir)

    manifest: dict[str, Any] = {}
    manifest_path = bundle_dir / "bundle_manifest.json"
    with contextlib.suppress(OSError, json.JSONDecodeError):
        loaded_manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        if isinstance(loaded_manifest, dict):
            manifest = loaded_manifest

    raw_files = manifest.get("files")
    files_map = raw_files if isinstance(raw_files, dict) else {}
    file_count = len(files_map)
    if verified_ok:
        verified_file_count = file_count
    else:
        failed_files = {
            rel
            for rel in files_map
            if any(
                prob == f"Missing bundle file: {rel}"
                or prob.startswith(f"SHA256 mismatch for {rel}:")
                for prob in problems
            )
        }
        verified_file_count = max(0, file_count - len(failed_files))

    artifact_kind = str(manifest.get("artifact_kind") or "bundle")
    acl_scope = (
        str(manifest["acl_scope"]).strip()
        if isinstance(manifest.get("acl_scope"), str) and manifest["acl_scope"].strip()
        else None
    )
    bundle_sha256 = (
        str(manifest["bundle_sha256"]).strip()
        if isinstance(manifest.get("bundle_sha256"), str) and manifest["bundle_sha256"].strip()
        else None
    )
    has_adapter = bool(manifest.get("has_adapter"))
    has_harness_patch = bool(manifest.get("has_harness_patch"))
    has_verdict = bool(manifest.get("has_verdict"))
    has_receipt = bool(manifest.get("has_receipt"))

    verdict_doc: dict[str, Any] | None = None
    verdict_path = bundle_dir / "verdict.json"
    if verdict_path.is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            loaded_v = json.loads(verdict_path.read_text(encoding="utf-8"))
            if isinstance(loaded_v, dict):
                verdict_doc = loaded_v

    receipt_doc: dict[str, Any] | None = None
    if (bundle_dir / "receipt.json").is_file():
        with contextlib.suppress(ReceiptError, OSError, json.JSONDecodeError, ValueError):
            receipt_doc = read_receipt(bundle_dir)

    run_info = (
        dict(receipt_doc.get("run") or {})
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("run"), Mapping)
        else {}
    )
    model = str(run_info["model"]).strip() if run_info.get("model") else None
    if model is None and (bundle_dir / "adapter" / "adapter_config.json").is_file():
        with contextlib.suppress(OSError, json.JSONDecodeError):
            cfg = json.loads((bundle_dir / "adapter" / "adapter_config.json").read_text(encoding="utf-8"))
            if isinstance(cfg, dict) and isinstance(cfg.get("base_model_name_or_path"), str):
                cand_model = cfg["base_model_name_or_path"].strip()
                if cand_model:
                    model = cand_model
    run_id = str(run_info["id"]).strip() if run_info.get("id") else None
    transform = str(run_info["transform"]).strip() if run_info.get("transform") else None
    ship_gate = (
        dict(receipt_doc["ship_gate"])
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("ship_gate"), Mapping)
        else None
    )
    heldout = (
        dict(receipt_doc["heldout"])
        if isinstance(receipt_doc, Mapping) and isinstance(receipt_doc.get("heldout"), Mapping)
        else None
    )
    harness_verdict = verdict_doc or (
        dict(receipt_doc["harness_verdict"])
        if isinstance(receipt_doc, Mapping)
        and isinstance(receipt_doc.get("harness_verdict"), Mapping)
        else None
    )
    verdict_summary = (
        dict(manifest["verdict_summary"])
        if isinstance(manifest.get("verdict_summary"), Mapping)
        else None
    )
    from actuator.harness.contracts import describe_reasoning, normalize_reasoning, reasoning_known

    reasoning_sources = (
        manifest,
        harness_verdict or {},
        receipt_doc if isinstance(receipt_doc, Mapping) else {},
    )
    trained_reasoning = next(
        (
            normalize_reasoning(src["trained_reasoning"])
            for src in reasoning_sources
            if isinstance(src.get("trained_reasoning"), Mapping)
        ),
        None,
    )
    evaluated_reasoning = (
        normalize_reasoning(harness_verdict["evaluated_reasoning"])
        if isinstance(harness_verdict, Mapping)
        and isinstance(harness_verdict.get("evaluated_reasoning"), Mapping)
        else None
    )
    reasoning_warning = next(
        (
            str(src["reasoning_warning"])
            for src in (harness_verdict or {}, verdict_summary or {})
            if src.get("reasoning_warning")
        ),
        None,
    )

    document: dict[str, Any] = {
        "schema": "actuator.bundle_explain/v1",
        "bundle_dir": str(bundle_dir),
        "manifest_schema": manifest.get("schema"),
        "artifact_kind": artifact_kind,
        "acl_scope": acl_scope,
        "bundle_sha256": bundle_sha256,
        "has_adapter": has_adapter,
        "has_harness_patch": has_harness_patch,
        "has_verdict": has_verdict,
        "has_receipt": has_receipt,
        "verified": verified_ok,
        "file_count": file_count,
        "verified_file_count": verified_file_count,
        "integrity_problems": list(problems),
        "model": model,
        "run_id": run_id,
        "transform": transform,
        "ship_gate": ship_gate,
        "heldout": heldout,
        "harness_verdict": harness_verdict,
        "verdict_summary": verdict_summary,
        "trained_reasoning": trained_reasoning,
        "evaluated_reasoning": evaluated_reasoning,
        "reasoning_warning": reasoning_warning,
    }

    def _reasoning_text(setting: Mapping[str, Any] | None) -> str:
        return describe_reasoning(setting) if reasoning_known(setting) else "not recorded"

    code = (
        EXIT_BLOCKED
        if isinstance(ship_gate, Mapping) and ship_gate.get("blocks_export")
        else EXIT_OK
    )

    def _kv(label: str, value: object) -> str:
        return f"  {label:<30} {value}"

    if as_md:
        lines: list[str] = [
            f"# Exported bundle, explained — `{artifact_kind}`",
            "",
            (
                "*Compiled from `bundle_manifest.json` by `actuator explain --md`. "
                "Deterministic: every digest is re-computed from the bundled files.*"
            ),
            "",
            "| | |",
            "|---|---|",
            f"| bundle dir | `{bundle_dir}` |",
            f"| artifact kind | `{artifact_kind}` |",
            f"| acl scope | `{acl_scope or 'unspecified'}` |",
            f"| bundle sha256 | `{bundle_sha256 or 'unrecorded'}` |",
            f"| has adapter | {'yes' if has_adapter else 'no'} |",
            f"| has harness patch | {'yes' if has_harness_patch else 'no'} |",
            f"| has verdict | {'yes' if has_verdict else 'no'} |",
            f"| has receipt | {'yes' if has_receipt else 'no'} |",
            f"| verified files | {verified_file_count} / {file_count} |",
        ]
        if run_id:
            lines.append(f"| run id | `{run_id}` |")
        if model:
            lines.append(f"| model | `{model}` |")
        if transform:
            lines.append(f"| transform | `{transform}` |")
        lines.append("")

        if ship_gate is not None:
            lines += [
                "## Ship-gate",
                "",
                (
                    f"* verdict: **{str(ship_gate.get('status', '')).upper()}**, "
                    f"certified `{ship_gate.get('certified')}`, "
                    f"blocks export `{ship_gate.get('blocks_export')}`"
                ),
            ]
            if ship_gate.get("reason"):
                lines += ["", f"> {ship_gate['reason']}", ""]
            else:
                lines.append("")

        hv_display = harness_verdict or verdict_summary
        if isinstance(hv_display, Mapping):
            lines += [
                "## Harness verdict",
                "",
                f"* verdict: **{str(hv_display.get('verdict', 'indeterminate')).upper()}**",
            ]
            if "base_avg_at_k" in hv_display and "candidate_avg_at_k" in hv_display:
                k_att = hv_display.get("k_attempts", 1)
                base_v = float(hv_display["base_avg_at_k"])
                cand_v = float(hv_display["candidate_avg_at_k"])
                delta_v = float(hv_display.get("delta_avg_at_k", cand_v - base_v))
                lines.append(
                    f"* avg@{k_att}: `{base_v:.4f}` -> `{cand_v:.4f}` (delta `{delta_v:+.4f}`)"
                )
            lines.append("")

        if trained_reasoning is not None or reasoning_warning:
            lines += [
                "## Reasoning setting",
                "",
                f"* trained with: {_reasoning_text(trained_reasoning)}",
                *(
                    [f"* judged with: {_reasoning_text(evaluated_reasoning)}"]
                    if evaluated_reasoning is not None
                    else []
                ),
                *(["", f"> **WARNING:** {reasoning_warning}"] if reasoning_warning else []),
                "",
            ]

        lines += ["## Evidence integrity", ""]
        if problems:
            lines += [f"**MISMATCH.** {EVIDENCE_NOT_VERIFIED}:", ""]
            lines += [f"* {problem}" for problem in problems]
        else:
            lines.append(
                f"All {verified_file_count} bundled file(s) and `bundle_sha256` match "
                "`bundle_manifest.json`."
            )
        lines.append("")
        return lines, document, receipt_doc, code

    lines = [
        "=" * WIDTH,
        "  Actuator — exported bundle",
        "=" * WIDTH,
        _kv("bundle dir", bundle_dir),
        _kv("artifact kind", artifact_kind),
        _kv("acl scope", acl_scope or "unspecified"),
        _kv("bundle sha256", bundle_sha256 or "unrecorded"),
        _kv(
            "contents",
            (
                f"adapter={'yes' if has_adapter else 'no'}  ·  "
                f"harness_patch={'yes' if has_harness_patch else 'no'}  ·  "
                f"verdict={'yes' if has_verdict else 'no'}  ·  "
                f"receipt={'yes' if has_receipt else 'no'}"
            ),
        ),
        _kv("verified files", f"{verified_file_count} / {file_count}"),
    ]
    if run_id or model:
        identity = (
            f"{run_id}  on  {model}" if (run_id and model) else (model or run_id or "")
        )
        lines.append(_kv("run / model", identity))
    if transform:
        lines.append(_kv("transform", transform))

    if ship_gate is not None:
        lines.append("\n  SHIP-GATE  (from bundled receipt.json)")
        lines.append(_kv("verdict", str(ship_gate.get("status", "")).upper()))
        lines.append(_kv("certified", ship_gate.get("certified")))
        lines.append(_kv("blocks export", ship_gate.get("blocks_export")))
        if ship_gate.get("reason"):
            lines.append(_kv("reason", ship_gate["reason"]))

    if isinstance(heldout, Mapping) and heldout.get("n"):
        lines.append("\n  HELDOUT  (from bundled receipt.json)")
        lines.append(
            _kv(
                "counts",
                (
                    f"better {heldout.get('better', 0)} · worse {heldout.get('worse', 0)} · "
                    f"ties {heldout.get('ties', 0)} of {heldout.get('n')}"
                ),
            )
        )

    hv_display = harness_verdict or verdict_summary
    if isinstance(hv_display, Mapping):
        lines.append("\n  HARNESS VERDICT")
        lines.append(_kv("verdict", str(hv_display.get("verdict", "indeterminate")).upper()))
        if "base_avg_at_k" in hv_display and "candidate_avg_at_k" in hv_display:
            k_att = hv_display.get("k_attempts", 1)
            base_v = float(hv_display["base_avg_at_k"])
            cand_v = float(hv_display["candidate_avg_at_k"])
            delta_v = float(hv_display.get("delta_avg_at_k", cand_v - base_v))
            lines.append(
                _kv(
                    f"avg@{k_att}",
                    f"{base_v:.4f} -> {cand_v:.4f}  (delta {delta_v:+.4f})",
                )
            )
        if "n_test" in hv_display:
            lines.append(
                _kv(
                    "tasks / infra errors",
                    f"{hv_display.get('n_test')} task(s)  ·  "
                    f"infra_errors={hv_display.get('infra_errors', 0)}",
                )
            )

    if trained_reasoning is not None or reasoning_warning:
        lines.append("\n  REASONING SETTING")
        lines.append(_kv("trained with", _reasoning_text(trained_reasoning)))
        if evaluated_reasoning is not None:
            lines.append(_kv("judged with", _reasoning_text(evaluated_reasoning)))
        if reasoning_warning:
            lines.append(_kv("WARNING", reasoning_warning))

    if verbose and files_map:
        lines.append("\n  BUNDLED FILES")
        for rel, info in sorted(files_map.items()):
            digest = info.get("sha256", "") if isinstance(info, Mapping) else ""
            lines.append(_kv(f"  {rel}", f"{str(digest)[:23]}…"))

    lines.append("\n  EVIDENCE INTEGRITY")
    if problems:
        for problem in problems:
            lines.append(_kv("  MISMATCH", problem))
        lines.append(
            f"  {EVIDENCE_NOT_VERIFIED}. "
            "Its numbers and verdict are not established by these files."
        )
    else:
        lines.append(
            _kv(
                "status",
                f"verified ({verified_file_count} file(s) match bundle_manifest.json)",
            )
        )
    lines.append("=" * WIDTH)
    return lines, document, receipt_doc, code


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
    bundle_dir = _resolve_explain_bundle_dir(run_dir)
    has_receipt = (run_dir / "receipt.json").is_file()
    where_json = "integrity_problems in the emitted document"
    pipeline_doc = _read_pipeline_receipt(run_dir) if has_receipt else None
    if pipeline_doc is not None:
        problems = verify_pipeline_receipt(run_dir, pipeline_doc)
        document = {
            **pipeline_doc,
            "integrity_problems": problems,
            "verdicts": pipeline_verdicts(run_dir, pipeline_doc.get("stages") or ()),
        }
        subject, code = "the pipeline", EXIT_OK
        payload, plainly = document, _render_pipeline_plain
        lines = _render_pipeline_lines(document, markdown=as_md)
    elif bundle_dir is not None:
        lines, document, bundled_receipt, code = _explain_bundle_dir(
            bundle_dir,
            as_md=as_md,
            verbose=getattr(args, "verbose", False),
        )
        subject = "the bundle"
        payload = document

        def plainly(doc: Mapping[str, Any]) -> list[str]:
            return _render_bundle_plain(doc, bundled_receipt)
    elif not has_receipt and (run_dir / "search.json").is_file():
        from actuator.search.document import explain_search_dir, render_search_plain

        lines, document = explain_search_dir(run_dir)
        subject, code = "the search", _search_cli().exit_code(document)
        payload, plainly = document, render_search_plain
    else:
        from actuator.audit.receipt import read_receipt, render_receipt, verify_receipt

        subject = "the run"
        if not has_receipt:
            from actuator.recipes.pipeline import REFUSED_FILE

            refused = run_dir / REFUSED_FILE
            if refused.is_file():
                raise ActuatorRefusal(
                    f"The run was refused and ended with no receipt ({refused}): "
                    f"{refused.read_text(encoding='utf-8').strip()}"
                )
        if as_json or as_md:
            brief = narrate.compile_brief(args.run_dir)
            document = read_receipt(args.run_dir)
            problems = list(brief.evidence)
            payload, lines = brief.as_dict(), narrate.render_brief_md(brief)
            where_json = "'evidence' in the emitted document"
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
            if as_md and subject in ("the run", "the pipeline", "the bundle")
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
