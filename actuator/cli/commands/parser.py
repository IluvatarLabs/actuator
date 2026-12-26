"""The ``actuator`` CLI parser, subcommand registry, and typed SDK options builder."""

from __future__ import annotations

import argparse
import copy
import functools
import importlib
import json
import sys
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any, NoReturn

import actuator
from actuator.cli import (
    agent_docs,
    artifact,
    chat,
    company_brain_cli,
    compress,
    corpus_cli,
    diff_cli,
    export_flags,
    flags,
    steer_cli,
)
from actuator.cli.commands import doctor, explain, record_refusal, run, train, validate
from actuator.cli.declare import FlagTable, register
from actuator.data import cli as data_cli
from actuator.doors import abliterate_cli, convert_cli, merge_cli
from actuator.errors import ActuatorRefusal
from actuator.eval.spec import is_canary_suite_spec
from actuator.kernels.cli import add_kernel_opt_subparser
from actuator.recipes import named
from actuator.recipes.schema import flags as recipe_flags

_NO_STUDIO = (
    "requires Actuator Studio (licensed under AGPL-3.0-only), which is not installed. "
    'Install it with: pip install actuator-studio  (or pip install "actuator-train[app]").'
)
PRIMARY_COMMANDS = {
    "ui": "open the web UI in your browser",
    "train": "auto-fit hardware, train a model on your data, and compute its Verdict",
    "run": "execute a YAML recipe end-to-end (--dry-run for read-only preview)",
    "chat": "talk to a trained model, one reply per turn; --compare also asks the model it started "
    "from, --image shows it a picture (--json: one turn, for scripts)",
    "export": "export a trained model: GGUF/Ollama, vLLM, MLX, torchao, or LoRA adapter",
    "eval": "score a saved model, or judge it against another, the way a run judges its own",
    "push": "upload a trained model and model card to Hugging Face Hub (private by default)",
    "merge": "merge models via mergekit YAML or compose LoRA adapters (--lora-soup / --super-adapter)",
    "recipes": "browse presets and list or fetch production YAML recipes from the catalog",
    "doctor": "inspect GPUs, VRAM, installed extras, and which models fit this machine",
}
MORE_COMMANDS = {
    "convert": "convert a dense transformer into a Gated DeltaNet hybrid (RADLADS) and check chat, "
    "NIAH, and verdict",
    "abliterate": "remove refusals or calibrate over-refusals with native directional surgery and "
    "judge against original",
    "steer": "extract portable activation-steering vectors and optionally bake them into an adapter "
    "or model",
    "diff": "inspect token KL, activation drift, LoRA intruder dimensions, and concept shifts vs base",
    "compress": "weight rotation, MoE pruning, MLP slicing, vocab trimming, EoRA recovery, and "
    "soft-prompt composition",
    "company-brain": "manage a two-layer company brain store (ingest, ACL-filtered query, "
    "consolidate, revoke, status)",
    "corpus": "draft a vibe-corpus spec from a topic, pull traces from SITREP/observability tools, "
    "or inspect a corpus",
    "data": "validate, split, generate, filter, import traces, synthesize Harbor tasks, search or "
    "push datasets",
    "proxy": "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google",
    "env": "inspect and run pre-flight integrity checks on RL environments",
    "kernel-opt": "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export verified "
    "serving-kits",
    "serve": "serve the Actuator Studio web app and FastAPI + SSE Job API",
    "mcp": "connect an AI coding assistant on this computer (Claude Code, Codex) to the running "
    "Actuator",
    "stop": "ask a running job to stop after the current step, keep its model, and judge it",
    "resume": "continue training from a run's latest rolling checkpoint",
    "explain": "verify and print the Verdict and receipt of a run (--plain/--md/--json)",
    "agent-docs": "print a compact CLI, YAML recipe, RL, and Python SDK reference for coding agents",
    "validate": "validate a YAML recipe without loading models or using a GPU",
    "search": "search training hyperparameters with Optuna and report the best candidate",
}


class _Missing:
    def __init__(self, why: str) -> None:
        self.why = why

    def add_arguments(self, parser: argparse.ArgumentParser) -> None:
        parser.add_argument("args", nargs=argparse.REMAINDER, help=argparse.SUPPRESS)
        parser.set_defaults(_missing_stub=True)

    def run(self, args: argparse.Namespace) -> int:
        raise ActuatorRefusal(f"`actuator {args.command}` {self.why}")


def _optional(module: str, hint: str | None = None) -> Any:
    try:
        return importlib.import_module(module)
    except ImportError as exc:
        return _Missing(hint or f"is unavailable: {exc}")


def split_canary_from_data(argv: Sequence[str]) -> list[str]:
    """Disambiguate ``train --canary DATA`` so DATA is not parsed as a canary suite."""
    items = list(argv)
    if next((tok for tok in items if not tok.startswith("-")), None) not in ("train", "run"):
        return items
    end = items.index("--") if "--" in items else len(items)
    for at, following in enumerate(items[1:end]):
        if (
            items[at] == "--canary"
            and not following.startswith("-")
            and not is_canary_suite_spec(following)
        ):
            try:
                is_data = (
                    any(ch in following for ch in "/\\.:") or Path(following).expanduser().exists()
                )
            except OSError:
                is_data = False
            if is_data:
                items[at] = "--canary=general"
    return items


class _HelpFormatter(argparse.HelpFormatter):
    def _format_action(self, action: argparse.Action) -> str:
        if not isinstance(action, argparse._SubParsersAction) or action.dest != "command":
            return super()._format_action(action)
        lines = [super(_HelpFormatter, self)._format_action(c) for c in action._get_subactions()]
        lines.insert(len(PRIMARY_COMMANDS), "\nMore commands:\n")
        return "".join(lines)


class _Parser(argparse.ArgumentParser):
    def parse_known_args(self, args: Any = None, namespace: Any = None) -> Any:
        return super().parse_known_args(
            split_canary_from_data(sys.argv[1:] if args is None else args), namespace
        )

    def error(self, message: str) -> NoReturn:
        record_refusal(ActuatorRefusal(f"{self.prog}: error: {message}"))
        super().error(message)


def _add_check_flags(parser: argparse.ArgumentParser, eval_flag: FlagTable) -> None:
    checks = parser.add_argument_group("evaluation & export")
    register(checks, eval_flag, flags.EvalFlags)
    recipe_flags.add_flags(checks, "eval.", "export.")
    control = parser.add_argument_group(
        "optional ML-native control (omitted when not passed; zero calibration passes)"
    )
    register(control, flags.ControlFlags)
    recipe_flags.add_flags(control, "control.")


def build_parser() -> argparse.ArgumentParser:
    parser = _Parser(
        prog="actuator",
        formatter_class=_HelpFormatter,
        usage="actuator [-h] [-V] COMMAND ...",
        description=(
            "Fine-tune a language model on your own data, on your own machine, "
            "and find out whether it got better."
        ),
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {actuator.__version__}"
    )
    sub = parser.add_subparsers(
        dest="command", title="Primary commands", metavar="COMMAND", prog="actuator"
    )

    def cmd(
        name: str, handler: Callable[[Any], int], *tables: FlagTable, **opts: Any
    ) -> argparse.ArgumentParser:
        added = sub.add_parser(name, help=PRIMARY_COMMANDS.get(name) or MORE_COMMANDS[name], **opts)
        added.set_defaults(_handler=handler)
        register(added, *tables)
        return added

    def from_mod(name: str, module: Any) -> argparse.ArgumentParser:
        added = cmd(name, module.run)
        module.add_arguments(added)
        return added

    serve = _optional("actuator.server.cli", _NO_STUDIO)
    from_mod("ui", serve).set_defaults(open=True)

    training = cmd(
        "train",
        train.cmd_train,
        flags.TrainFlags,
        description=(
            "Auto-fit hardware, compile your data into a clean recipe.yaml, train in one "
            "process by default, and compute a Before/After Verdict. Pass --dry-run for a "
            "strictly read-only preview that writes nothing to disk."
        ),
    )
    lengths = training.add_mutually_exclusive_group()
    for name in flags.PRESETS:
        (lengths if name in named.modes() else training).add_argument(
            f"--{name}",
            dest="recipes",
            action="append_const",
            const=name,
            help=f"--recipe {name}: {named.about(name)}",
        )
    register(training, flags.TrainPlanFlags)
    _add_check_flags(training, flags.TrainEvalFlag)
    harness = training.add_argument_group("agent harness & co-optimization")
    register(harness, flags.TrainHarnessFlags)
    recipe_flags.add_flags(harness, *flags.OF_A_HARNESS)
    recipe_flags.add_flags(
        training.add_argument_group("embeddings & rerankers (--goal embed / --goal rerank)"),
        "transform.embed.",
    )
    elsewhere = ("eval.", "export.", "control.", "transform.embed.", *flags.OF_A_HARNESS)
    others = (p for p in recipe_flags.flagged() if not p.startswith(elsewhere))
    recipe_flags.add_flags(
        training.add_argument_group("recipe settings", recipe_flags.ABOUT), *others
    )

    running = cmd("run", run.cmd_run, flags.RunFlags, allow_abbrev=False)
    _add_check_flags(running, flags.RunEvalFlag)
    recipe_flags.add_flags(running, *flags.OVER_A_RECIPE)

    cmd("chat", chat.run, chat.ChatFlags)
    export_flags.add_export_arguments(cmd("export", artifact.export))
    register(from_mod("eval", _optional("actuator.eval.cli")), flags.RegradeFlags)
    cmd("push", artifact.push, export_flags.PushFlags)
    from_mod("merge", merge_cli)

    actions = cmd("recipes", validate.cmd_recipes, flags.RecipesFlags).add_subparsers(
        dest="recipes_action", metavar="{list,fetch}"
    )
    register(
        actions.add_parser("list", help="list production YAML recipes in the catalog"),
        flags.RecipesListFlags,
    )
    register(
        actions.add_parser("fetch", help="print or copy a catalog YAML recipe"),
        flags.RecipesFetchFlags,
    )

    cmd("doctor", doctor.cmd_doctor, flags.DoctorFlags)
    for name, mod in (
        ("convert", convert_cli),
        ("abliterate", abliterate_cli),
    ):
        from_mod(name, mod)
    cmd("steer", steer_cli.run, steer_cli.SteerFlags)
    cmd("diff", diff_cli.run, diff_cli.DiffFlags)
    for name, mod in (
        ("compress", compress),
        ("company-brain", company_brain_cli),
        ("corpus", corpus_cli),
        ("data", data_cli),
    ):
        from_mod(name, mod)

    checks = cmd("env", validate.cmd_env).add_subparsers(dest="env_action", metavar="{check}")
    register(
        checks.add_parser(
            "check", help="check that an RL environment scores correct answers and cannot be gamed"
        ),
        flags.EnvCheckFlags,
    )
    from_mod("serve", serve)
    from_mod("mcp", _optional("actuator.server.mcp_stdio", _NO_STUDIO))
    cmd("stop", run.cmd_stop, flags.StopFlags)
    resume = cmd(
        "resume",
        run.cmd_resume,
        flags.ResumeFlags,
        allow_abbrev=False,
        description=(
            "Train on from RUN's latest rolling checkpoint (in RUN/checkpoints) into a new run "
            "directory, leaving RUN untouched."
        ),
    )
    explaining = cmd("explain", explain.cmd_explain, flags.ExplainFlags)
    cmd("agent-docs", agent_docs.run, agent_docs.AgentDocsFlags)
    validating = cmd("validate", validate.cmd_validate, flags.ValidateFlags)
    from_mod("search", _optional("actuator.search.cli"))
    from_mod("proxy", _optional("actuator.proxy.cli"))
    add_kernel_opt_subparser(sub)

    for added in (training, running):
        register(added, flags.GpusFlag)
    for added in (training, running, resume):
        register(added, flags.OffloadFlag)
    detail = (
        "print every detail instead of the short account: stage details, full report, "
        "library warnings, and per-step loss/lr/speed/memory progress"
    )
    for added, effect in (
        (training, detail),
        (running, detail),
        (resume, detail),
        (validating, "also print the parsed recipe document (with --json: as its parsed key)"),
        (explaining, "also print each evidence bundle's comparison details"),
    ):
        added.add_argument("-v", "--verbose", action="store_true", help=effect)
    return parser


def subcommands_of(command: str = "") -> argparse._SubParsersAction:
    p = subcommands_of().choices[command] if command else _built()
    return next(a for a in p._actions if isinstance(a, argparse._SubParsersAction))


@functools.cache
def _built() -> argparse.ArgumentParser:
    return build_parser()


def _one(action: argparse.Action, value: Any) -> Any:
    if isinstance(value, Path):
        value = str(value)
    if action.type in (int, float) or (callable(action.type) and isinstance(value, str)):
        value = action.type(value)
    if action.choices is not None and value not in action.choices:
        choices = ", ".join(map(repr, action.choices))
        raise ActuatorRefusal(f"Invalid {action.dest}={value!r}; expected one of: {choices}.")
    return value


def _typed(action: argparse.Action, value: Any) -> Any:
    if value is True and action.nargs == "?":
        return action.const
    if action.default is argparse.SUPPRESS:
        text = value if isinstance(value, str) else json.dumps(value, default=str)
        try:
            return recipe_flags.value_of(action.dest, text)
        except ValueError as exc:
            raise ActuatorRefusal(f"{action.option_strings[0]} {exc}.") from None
    if action.nargs == 0 and isinstance(action.const, bool):
        return bool(value)
    several = (
        [value] if isinstance(value, (str, Path)) or not isinstance(value, Sequence) else value
    )
    if action.nargs in ("*", "+") or not isinstance(action, argparse._StoreAction):
        return [_one(action, item) for item in several] if action.nargs != 0 else value
    if isinstance(value, Mapping):
        several = [f"{k}={v}" for k, v in value.items()]
    return _one(action, value if several == [value] else ",".join(map(str, several)))


def _names(flag: argparse.Action) -> list[str]:
    spelled = [opt.lstrip("-").replace("-", "_") for opt in flag.option_strings]
    return spelled if isinstance(flag, argparse._AppendConstAction) else [flag.dest, *spelled]


def names_of(command: str) -> set[str]:
    return {name for flag in subcommands_of().choices[command]._actions for name in _names(flag)}


def options(command: str, **given: Any) -> argparse.Namespace:
    """Build an ``argparse.Namespace`` for ``actuator COMMAND`` from its live flag defaults."""
    p = subcommands_of().choices[command]
    given = {k: v for k, v in given.items() if v is not None}
    found = argparse.Namespace(command=command, claimed=None, created=None)
    named_by: dict[str, str] = {}
    for flag in p._actions:
        name = next((n for n in _names(flag) if n in given and n not in named_by), None)
        if name is None:
            if flag.default is not argparse.SUPPRESS and not hasattr(found, flag.dest):
                setattr(found, flag.dest, copy.copy(flag.default))
            continue
        named_by[name] = flag.dest
        value = given[name]
        if isinstance(flag, argparse._AppendConstAction):
            found.recipes += [flag.const] * bool(value)
        elif value is not False or flag.nargs == 0 or flag.default is argparse.SUPPRESS:
            setattr(found, flag.dest, _typed(flag, value))
        else:
            setattr(found, flag.dest, copy.copy(flag.default))
    unknown = given.keys() - named_by.keys()
    if unknown:
        raise TypeError(f"actuator.{command}() got an unexpected keyword argument {min(unknown)!r}")
    for group in p._mutually_exclusive_groups:
        chosen = dict.fromkeys(f.dest for f in group._group_actions if given.get(f.dest))
        if len(chosen) > 1:
            raise ActuatorRefusal(f"{command} takes one of {' and '.join(chosen)}, not both.")
    return found
