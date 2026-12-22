"""CLI parser construction, canary argv guard, eval/control flag parsing, and exit constants."""

from __future__ import annotations

import argparse
import importlib
import sys
from collections.abc import Mapping, Sequence
from typing import Any, NoReturn

from actuator.cli import agent_docs as agent_docs_cli
from actuator.cli import artifact as artifact_cli
from actuator.cli import chat as chat_cli
from actuator.cli import company_brain_cli, corpus_cli, diff_cli, steer_cli
from actuator.cli import compress as compress_cli
from actuator.cli.commands._parser_flags import (
    _CANARY_ZERO_ARG_FLAGS,
    DEFAULT_EVAL_MODE as DEFAULT_EVAL_MODE,
    DEFAULT_EXPORT_MODE as DEFAULT_EXPORT_MODE,
    EVAL_MODES as EVAL_MODES,
    EXIT_BLOCKED as EXIT_BLOCKED,
    EXIT_CRASH as EXIT_CRASH,
    EXIT_INDETERMINATE as EXIT_INDETERMINATE,
    EXIT_OK,
    EXIT_REFUSED as EXIT_REFUSED,
    EXPORT_MODES as EXPORT_MODES,
    RECIPE_FILENAME as RECIPE_FILENAME,
    _add_v2_execution_flags,
    _looks_like_data_spec as _looks_like_data_spec,
    parse_control_flags as parse_control_flags,
    preprocess_canary_argv,
    record_refusal,
    refuse_unscored_canary as refuse_unscored_canary,
    resolve_eval_flags as resolve_eval_flags,
    typed_mode as typed_mode,
)
from actuator.data import cli as data_cli
from actuator.data import rows
from actuator.doors import abliterate_cli, convert_cli, merge_cli
from actuator.errors import ActuatorRefusal

_FILES = f"{', '.join(rows.SUFFIXES[:-1])} or {rows.SUFFIXES[-1]}"


def _load_optional_cli(
    module_name: str, command: str, help_text: str, *, missing_hint: str | None = None
) -> Any:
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


def eval_cli_mod() -> Any:
    return _load_optional_cli(
        "actuator.eval.cli",
        "eval",
        "score a saved model, or judge it against another, the way a run judges its own",
    )


def search_cli_mod() -> Any:
    return _load_optional_cli(
        "actuator.search.cli",
        "search",
        "search training hyperparameters with Optuna and report the best candidate",
    )


def proxy_cli_mod() -> Any:
    return _load_optional_cli(
        "actuator.proxy.cli",
        "proxy",
        "run a local capture proxy to record agent sessions across OpenAI, Anthropic, and Google",
    )


_STUDIO_HINT = (
    "requires Actuator Studio (licensed under AGPL-3.0-only), which is not installed. "
    'Install it with: pip install actuator-studio  (or pip install "actuator-train[app]").'
)
serve_cli = _load_optional_cli(
    "actuator.server.cli",
    "serve",
    "serve the Actuator Studio web app and FastAPI + SSE Job API",
    missing_hint=_STUDIO_HINT,
)
mcp_cli = _load_optional_cli(
    "actuator.server.mcp_stdio",
    "mcp",
    "connect an AI coding assistant on this computer (Claude Code, Codex) to the running Actuator",
    missing_hint=_STUDIO_HINT,
)

PRIMARY_COMMANDS: tuple[tuple[str, str], ...] = (
    ("ui", "open the web UI in your browser"),
    ("train", "auto-fit hardware, train a model on your data, and compute its Verdict"),
    ("run", "execute a YAML recipe end-to-end (--dry-run for read-only preview)"),
    (chat_cli.COMMAND, chat_cli.HELP),
    ("export", "export a trained model: GGUF/Ollama, vLLM, MLX, torchao, or LoRA adapter"),
    ("eval", "score a saved model, or judge it against another, the way a run judges its own"),
    ("push", "upload a trained model and model card to Hugging Face Hub (private by default)"),
    (merge_cli.COMMAND, merge_cli.HELP),
    ("recipes", "browse presets and list or fetch production YAML recipes from the catalog"),
    ("doctor", "inspect GPUs, VRAM, installed extras, and which models fit this machine"),
)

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
    (
        "kernel-opt",
        (
            "profile hotspots, run env:kernel-bench, optimize GPU kernels, and export "
            "verified serving-kits"
        ),
    ),
    (serve_cli.COMMAND, serve_cli.HELP),
    (mcp_cli.COMMAND, mcp_cli.HELP),
    ("stop", "ask a running job to stop after the current step, keep its model, and judge it"),
    ("resume", "continue training from a run's latest rolling checkpoint"),
    ("explain", "verify and print the Verdict and receipt of a run (--plain/--md/--json)"),
    (agent_docs_cli.COMMAND, agent_docs_cli.HELP),
    ("validate", "validate a YAML recipe without loading models or using a GPU"),
    ("search", "search training hyperparameters with Optuna and report the best candidate"),
)

COMMANDS: tuple[tuple[str, str], ...] = (*PRIMARY_COMMANDS, *MORE_COMMANDS)
_PRIMARY_NAMES = frozenset(name for name, _ in PRIMARY_COMMANDS)
_MORE_NAMES = frozenset(name for name, _ in MORE_COMMANDS)


class _GroupedHelpFormatter(argparse.HelpFormatter):
    def _format_action(self, action: argparse.Action) -> str:
        if isinstance(action, argparse._SubParsersAction):
            choices = list(action._get_subactions())
            primary = [c for c in choices if c.dest in _PRIMARY_NAMES]
            more = [c for c in choices if c.dest in _MORE_NAMES]
            if primary and more:
                fmt = super()._format_action
                lines = [fmt(subaction) for subaction in primary]
                lines.append("\nMore commands:\n")
                lines.extend(fmt(subaction) for subaction in more)
                return "".join(lines)
        return super()._format_action(action)


class _Parser(argparse.ArgumentParser):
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
        return super().parse_known_args(
            preprocess_canary_argv(raw, zero_arg_flags=self._zero_arg_flags_for(subcmd)), namespace
        )

    def error(self, message: str) -> NoReturn:
        record_refusal(ActuatorRefusal(f"{self.prog}: error: {message}"))
        super().error(message)


def _add_train_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser],
    help_of: Mapping[str, str],
    named_mod: Any,
    goals: tuple[str, ...],
) -> argparse.ArgumentParser:
    presets = named_mod.available()
    preset_modes = named_mod.modes()
    default_preset = named_mod.DEFAULT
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
        f"a local {_FILES} file, example:<name> (e.g. example:tiny-sft), a Hub dataset id, or "
        "an RL environment (env:<name>, vf:<env>, harbor:<dataset>, openenv:<url>); pass "
        "several to mix"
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
        help=(
            "fraction of distinct rows held out for dev (default: "
            f"{data_cli.SPLIT_DEFAULTS['dev']} with select_best, else 0)"
        ),
    )
    train.add_argument(
        "--unseen",
        type=float,
        default=None,
        metavar="F",
        help=(
            "fraction of distinct rows held out unseen for Verdict, at least 5 (default: a "
            "tenth, at least 5 and at most 200, the rows judged; none below 30 distinct rows)"
        ),
    )
    train.add_argument(
        "--model",
        default=None,
        help=(
            "model to train: owner/repo[@revision] or local path (default: auto-picked for "
            "hardware)"
        ),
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
            "router trains a cost-quality model router; es runs backprop-free Evolution "
            "Strategies; circuit-breaker hardens safety guardrails; self-distill (aliases: "
            "sdft, opsd) learns from a hint or reference answer in each row"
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
        help=(
            f"named preset ({', '.join(presets)}); repeatable; {default_preset} applies by default"
        ),
    )
    lengths = train.add_mutually_exclusive_group()
    for name in presets:
        (lengths if name in preset_modes else train).add_argument(
            f"--{name}",
            dest="recipes",
            action="append_const",
            const=name,
            help=f"--recipe {name}: {named_mod.about(name)}",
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
        help=(
            "how much the frozen --teacher's guidance counts beside the reward on GRPO, "
            "above 0 (for example 0.1)"
        ),
    )
    train.add_argument(
        "--teacher-model-kind",
        choices=("base", "ema", "live"),
        default=None,
        help=(
            "which weights score answers beside the hint on --goal self-distill: ema, a "
            "moving average of the trained weights (default); base, the original weights; "
            "live, the trained weights themselves"
        ),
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
            "GRPO with a judge beside a checker: veto, the judge can only take points away "
            "from what the checker gives; score, the judge's own score counts"
        ),
    )
    train.add_argument(
        "--reward-normalization",
        type=lambda v: "per_reward" if v == "gdpo" else v,
        choices=("group", "batch", "none", "per_reward"),
        default=None,
        help=(
            "how GRPO scales its rewards: group, batch, none, or per_reward (each reward "
            "balanced on its own before they are added)"
        ),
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
            "reward for GRPO/ES prompts: env:math-verify, trl:accuracy_reward, "
            "format-invariants, judge:<model>, or FILE.py:FUNCTION (comma-separated, "
            "optional =WEIGHT)"
        ),
    )

    emb = train.add_argument_group("Embeddings & Rerankers (--goal embed / --goal rerank)")
    emb.add_argument(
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
        help=(
            "embedding or reranker training loss (default: auto selects cached_mnrl/cosent "
            "for embed, bce/cmnrl for rerank)"
        ),
    )
    emb.add_argument(
        "--matryoshka-dims",
        default=None,
        metavar="DIMS",
        help=(
            "comma-separated Matryoshka truncation dimensions for --goal embed (e.g. "
            "64,128,256,512)"
        ),
    )
    emb.add_argument(
        "--embed-mini-batch",
        type=int,
        default=None,
        metavar="INT",
        help="GradCache sub-batch size for cached_mnrl / cmnrl (default: 16)",
    )
    emb.add_argument(
        "--query-prefix",
        default=None,
        metavar="TEXT",
        help="optional prefix prepended to queries (e.g. 'query: ' for prefix-conditioned models)",
    )
    emb.add_argument(
        "--document-prefix",
        default=None,
        metavar="TEXT",
        help=(
            "optional prefix prepended to documents/passages (e.g. 'passage: ' for "
            "prefix-conditioned models)"
        ),
    )

    train.add_argument(
        "--out", default=None, help="output run directory (default: runs/<data>-<date>-<time>)"
    )
    train.add_argument(
        "--dry-run",
        action="store_true",
        help="strictly read-only preview: print runnable YAML without writing anything to disk",
    )
    train.add_argument(
        "--plan",
        action="store_true",
        help=(
            "read-only deterministic RunPlan preview (VRAM, batch/tokens, auto-LR, and cost "
            "estimate; zero weight load)"
        ),
    )
    train.add_argument(
        "--max-cost-usd",
        dest="max_cost_usd",
        type=float,
        default=None,
        metavar="USD",
        help=(
            "hard maximum spend cap in USD enforced across judge/reflection API calls and "
            "GPU wall-time"
        ),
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
        help=(
            "decontaminate training rows against eval datasets, task directories, repos, or "
            "files (repeatable)"
        ),
    )
    train.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "with --dry-run or --plan: print structured JSON preview (recipe, settings, "
            "estimate, run_plan, refusal)"
        ),
    )
    _add_v2_execution_flags(train, is_train=True)

    hg = train.add_argument_group("agent harness & co-optimization")
    hg.add_argument(
        "--harness",
        default=None,
        metavar="NAME",
        help="external agent harness owning the tool loop (e.g. pi, opencode, hermes, codex)",
    )
    hg.add_argument(
        "--coopt",
        choices=("off", "alternating"),
        default="off",
        help=(
            "harness-model co-optimization schedule (off or alternating); alternating also "
            "trains the model alone on the same rollout budget, one more training run, so "
            "the verdict can say whether doing both beat either alone"
        ),
    )
    hg.add_argument(
        "--harness-opt",
        dest="harness_opt",
        choices=("gepa", "skillopt"),
        default=None,
        help=(
            "harness refinement engine (gepa or skillopt); frozen-weight unless paired with "
            "--coopt alternating"
        ),
    )
    hg.add_argument(
        "--reflection-model",
        dest="reflection_model",
        default=None,
        metavar="MODEL",
        help=(
            "reflection LM used by GEPA/SkillOpt to propose harness refinements (overrides "
            "recipe/env)"
        ),
    )
    hg.add_argument(
        "--reflection-api-base",
        dest="reflection_api_base",
        default=None,
        metavar="URL",
        help="OpenAI-compatible API base URL for --reflection-model",
    )
    hg.add_argument(
        "--guard",
        action="store_true",
        help="enable the ATIF tool-call guard proxy during harness rollouts",
    )
    hg.add_argument(
        "--efficiency-shaping",
        dest="efficiency_shaping",
        action="store_true",
        help="enable success-gated tool-call efficiency shaping for GRPO harness runs",
    )
    named_mod.add_flags(train)
    return train


def _add_run_parser(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], help_of: Mapping[str, str]
) -> argparse.ArgumentParser:
    run = sub.add_parser("run", help=help_of["run"], allow_abbrev=False)
    run.add_argument("recipe", help="path to a recipe YAML (or catalog recipe id)")
    run.add_argument("--out", default=None, help="override the recipe's report directory")
    run.add_argument(
        "--dry-run", action="store_true", help="read-only validation and resolved YAML preview"
    )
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
        help=(
            "override the recipe's GGUF filename (or first shard path) inside a Hub GGUF repository"
        ),
    )
    run.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help="for pipeline recipes: override calibration_data",
    )
    run.add_argument(
        "--eval-data", default=None, metavar="FILE", help="for pipeline recipes: override eval_data"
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
        help=(
            "override reflection LM for harness_refine / coopt / trace_repair / "
            "skillopt_sleep pipeline steps"
        ),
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
    _add_v2_execution_flags(run, is_train=False)
    return run


def _add_more_parsers(
    sub: argparse._SubParsersAction[argparse.ArgumentParser], help_of: Mapping[str, str]
) -> tuple[argparse.ArgumentParser, argparse.ArgumentParser, argparse.ArgumentParser]:
    for mod in (
        convert_cli,
        abliterate_cli,
        steer_cli,
        diff_cli,
        compress_cli,
        company_brain_cli,
        corpus_cli,
        data_cli,
    ):
        mod.add_arguments(sub.add_parser(mod.COMMAND, help=help_of[mod.COMMAND]))

    env_sub = sub.add_parser("env", help=help_of["env"]).add_subparsers(
        dest="env_action", metavar="{check}"
    )
    ec = env_sub.add_parser(
        "check", help="check that an RL environment scores correct answers and cannot be gamed"
    )
    ec.add_argument(
        "env_spec",
        metavar="ENV",
        help=(
            "environment identifier (e.g. env:math-verify, env:python-exec, vf:<name>, "
            "openenv:<url>)"
        ),
    )
    ec.add_argument(
        "--data",
        default=None,
        metavar="FILE",
        help=(
            "your training rows (JSONL/JSON/CSV/Parquet): checked as the environment's "
            "tasks, and against --eval-data for copies"
        ),
    )
    ec.add_argument(
        "--eval-data",
        default=None,
        metavar="FILE",
        help="your held-back rows: any that copy a training row are reported",
    )
    ec.add_argument(
        "--probes",
        action=argparse.BooleanOptionalAction,
        default=True,
        help="also try known cheating answers on the environment's scoring (default: on)",
    )
    ec.add_argument(
        "--max-tasks", type=int, default=8, metavar="N", help="most tasks to check (default: 8)"
    )
    ec.add_argument(
        "--json", dest="as_json", action="store_true", help="emit structured JSON integrity report"
    )

    serve_cli.add_arguments(sub.add_parser(serve_cli.COMMAND, help=help_of[serve_cli.COMMAND]))
    mcp_cli.add_arguments(sub.add_parser(mcp_cli.COMMAND, help=help_of[mcp_cli.COMMAND]))
    sub.add_parser("stop", help=help_of["stop"]).add_argument(
        "run", metavar="RUN", help="the run's directory (--out)"
    )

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
    resume.add_argument(
        "--out", default=None, metavar="DIR", help="output directory (default: RUN-resumed)"
    )
    resume.add_argument(
        "--overwrite", action="store_true", help="reuse/replace existing --out directory"
    )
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
            "in training.vllm_mode: sequential or streamed packed-GGUF GRPO, stop cleanly "
            "after completing 1-indexed round N"
        ),
    )

    explain = sub.add_parser("explain", help=help_of["explain"])
    explain.add_argument("run_dir", help="report directory written by train, run, or search")
    explain.add_argument(
        "--json", dest="as_json", action="store_true", help="emit structured JSON brief"
    )
    explain.add_argument("--md", dest="as_md", action="store_true", help="emit Markdown brief")
    explain.add_argument(
        "--plain", dest="as_plain", action="store_true", help="emit plain sentences"
    )
    agent_docs_cli.add_arguments(
        sub.add_parser(agent_docs_cli.COMMAND, help=help_of[agent_docs_cli.COMMAND])
    )

    validate = sub.add_parser("validate", help=help_of["validate"])
    validate.add_argument("recipe", help="path to a recipe YAML")
    validate.add_argument(
        "--json",
        dest="as_json",
        action="store_true",
        help=(
            "emit JSON (ok, valid, errors, warnings, summary, refused), the shape of the app "
            "server's POST /v0/validate; a refusal is JSON too, with exit code 2"
        ),
    )

    search_cli_mod().add_arguments(sub.add_parser("search", help=help_of["search"]))
    proxy_cli_mod().add_arguments(sub.add_parser("proxy", help=help_of["proxy"]))
    from actuator.kernels.cli import add_kernel_opt_subparser

    add_kernel_opt_subparser(sub)
    return resume, explain, validate


def build_parser() -> argparse.ArgumentParser:
    import actuator
    from actuator.recipes import named as named_mod
    from actuator.recipes.train import GOALS

    parser = _Parser(
        prog="actuator",
        formatter_class=_GroupedHelpFormatter,
        usage="actuator [-h] [-V] COMMAND ...",
        description=(
            "Fine-tune a language model on your own data, on your own machine, and find out "
            "whether it got better."
        ),
    )
    parser.add_argument(
        "-V", "--version", action="version", version=f"%(prog)s {actuator.__version__}"
    )
    help_of = dict(COMMANDS)
    sub = parser.add_subparsers(
        dest="command", title="Primary commands", metavar="COMMAND", prog="actuator"
    )

    ui = sub.add_parser("ui", help=help_of["ui"])
    serve_cli.add_arguments(ui)
    ui.set_defaults(open=True)
    train = _add_train_parser(sub, help_of, named_mod, tuple(GOALS))
    run = _add_run_parser(sub, help_of)
    chat_cli.add_arguments(sub.add_parser(chat_cli.COMMAND, help=help_of[chat_cli.COMMAND]))
    artifact_cli.add_export_arguments(sub.add_parser("export", help=help_of["export"]))

    evaluate = sub.add_parser("eval", help=help_of["eval"])
    eval_cli_mod().add_arguments(evaluate)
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
            "with --regrade: what scores the saved answers again (default: the run's own "
            "reward), e.g. env:math-verify, gsm8k-mini, judge:<model>, rubric:FILE@<model>, "
            "or path/to/file.py:function"
        ),
    )
    evaluate.add_argument(
        "--group-col",
        default="eval_name",
        metavar="COL",
        help=(
            "with --regrade: column or metadata field used for per-group paired stats "
            "(default: eval_name)"
        ),
    )
    artifact_cli.add_push_arguments(sub.add_parser("push", help=help_of["push"]))
    merge_cli.add_arguments(sub.add_parser(merge_cli.COMMAND, help=help_of[merge_cli.COMMAND]))

    recipes = sub.add_parser("recipes", help=help_of["recipes"])
    recipes.add_argument(
        "--category",
        default=None,
        metavar="CAT",
        help=(
            "filter by category (sft, vision, preference, rl, distill, science, safety, "
            "compress, harness)"
        ),
    )
    recipes.add_argument("--json", dest="as_json", action="store_true", help="emit JSON")
    rsub = recipes.add_subparsers(dest="recipes_action", metavar="{list,fetch}")
    rlist = rsub.add_parser("list", help="list production YAML recipes in the catalog")
    rlist.add_argument(
        "--category",
        "--tag",
        dest="category",
        default=argparse.SUPPRESS,
        metavar="CAT",
        help=(
            "filter by category (sft, vision, preference, rl, distill, science, safety, "
            "compress, harness)"
        ),
    )
    rlist.add_argument(
        "--json", dest="as_json", action="store_true", default=argparse.SUPPRESS, help="emit JSON"
    )
    rfetch = rsub.add_parser("fetch", help="print or copy a catalog YAML recipe")
    rfetch.add_argument(
        "recipe_id", metavar="ID", help="catalog recipe id (e.g. sft/qwen3-4b-qlora)"
    )
    rfetch.add_argument(
        "--out", default=None, metavar="PATH", help="write YAML to PATH instead of stdout"
    )
    rfetch.add_argument(
        "--overwrite", action="store_true", help="overwrite PATH if it already exists"
    )
    sub.add_parser("doctor", help=help_of["doctor"]).add_argument(
        "--json", dest="as_json", action="store_true", help="emit JSON"
    )

    resume, explain, validate = _add_more_parsers(sub, help_of)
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
