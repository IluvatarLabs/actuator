"""Declarative CLI flag tables read by argparse and the Python SDK."""

from __future__ import annotations

import argparse
from typing import get_args

from actuator.cli.declare import Flag, arg, as_json, flag
from actuator.data import cli as data_cli, rows
from actuator.recipes import named
from actuator.recipes.schema.fields import EvalMode
from actuator.recipes.train import GOALS

EVAL_MODES = get_args(EvalMode)
DEFAULT_EVAL_MODE = "fast"
PRESETS = named.available()
FILES = f"{', '.join(rows.SUFFIXES[:-1])} or {rows.SUFFIXES[-1]}"

_DATA_HELP = (
    f"a local {FILES} file, example:<name> (e.g. example:tiny-sft), a Hub dataset id, or an RL "
    "environment (env:<name>, vf:<env>, harbor:<dataset>, openenv:<url>); pass several to mix"
)
_API_BASE = flag("OpenAI-compatible API base URL for --reflection-model", metavar="URL")
_CATEGORY = (
    "filter by category (sft, vision, preference, rl, distill, science, safety, compress, "
    "harness, embed, kernels, specialist)"
)


def _eval_flag(default: str | None, extra: str) -> Flag:
    return flag(
        "evaluation mode: fast (default: 1-process in-memory adapter-toggled scoring + greedy "
        "EOS/loop check), strict (fresh-process verification of serialized export bytes), none "
        "(skip eval, train on 100%% of rows), safety (paired 2x2 refusal + over-refusal "
        "calibration), epistemic (abstention + MCQ calibration), or judge:<model> (blind A/B "
        f"pairwise LLM judge){extra}",
        default,
        "{fast,strict,none,safety,epistemic}",
    )


TrainFlags = {
    "data": arg(_DATA_HELP, metavar="DATA", nargs="*", default=[]),
    "data_flag": flag(_DATA_HELP, metavar="DATA", names=("--data",), action="append"),
    "mix_weights": flag("relative weights when mixing multiple DATA sources", metavar="W1,W2,..."),
    "dev": flag(
        f"fraction of distinct rows held out for dev "
        f"(default: {data_cli.SPLIT_DEFAULTS['dev']} with select_best, else 0)",
        float,
        "F",
    ),
    "model": flag(
        "model to train: owner/repo[@revision] or local path (default: auto-picked for hardware)"
    ),
    "columns": flag(
        f"map columns onto {', '.join(rows.TARGETS)} (e.g. question=prompt,answer=completion)",
        metavar="SRC=DST[,SRC=DST]",
    ),
    "goal": flag(
        "auto (default) detects method from data: preference -> DPO, labels -> KTO, prompts -> "
        "GRPO, decision rows -> decision, router traces -> router, else SFT; decision (alias: "
        "classifier) trains calibrated frozen-backbone decision heads; router trains a "
        "cost-quality model router; circuit-breaker hardens safety guardrails; self-distill "
        "(aliases: sdft, opsd) learns from a hint or reference answer in each row",
        "auto",
        choices=GOALS,
    ),
    "method": flag(
        "ergonomic alias for --goal (e.g. --method self-distill, --method circuit-breaker)",
        choices=GOALS,
    ),
    "full_finetuning": flag("train all model weights instead of a LoRA adapter", False),
    "recipes": flag(
        f"named preset ({', '.join(PRESETS)}); repeatable; {named.DEFAULT} applies by default",
        metavar="NAME",
        names=("--recipe",),
        action="append",
        choices=PRESETS,
    ),
}

TrainPlanFlags = {
    "out": flag("output run directory (default: runs/<data>-<date>-<time>)"),
    "dry_run": flag(
        "strictly read-only preview: print runnable YAML without writing anything to disk", False
    ),
    "plan": flag(
        "read-only deterministic RunPlan preview (VRAM, batch/tokens, auto-LR, and cost estimate; zero weight load)",
        False,
    ),
    "exclude_datasets_of": flag(
        "decontaminate training rows against eval datasets, task directories, repos, or files (repeatable)",
        [],
        "PATH_OR_REPO",
    ),
    "as_json": flag(
        "with --dry-run or --plan: print structured JSON preview (recipe, settings, estimate, run_plan, refusal)",
        False,
        names=("--json",),
    ),
}

TrainEvalFlag = {
    "eval": _eval_flag(
        DEFAULT_EVAL_MODE,
        "; train also accepts heldout or a probe pack, or lm-eval:<task>, which only the "
        "strict check scores, so it runs that check",
    )
}
RunEvalFlag = {"eval": _eval_flag(None, "")}
EvalFlags = {
    "no_eval": flag("alias for --eval none: train on 100%% of rows and skip evaluation", False),
    "verify_export": flag(
        "alias for --eval strict: verify serialized export bytes in a fresh process", False
    ),
    "overwrite": flag("reuse or replace an existing --out directory instead of refusing", False),
}
ControlFlags = {
    "replay_mix": flag(
        "mix a general-instruct replay dataset at RATIO (e.g. general.jsonl:0.1)",
        metavar="PATH:RATIO",
    ),
    "early_stop": flag(
        "stop early on dev-loss plateau via TRL EarlyStoppingCallback (enables select_best, patience=3)",
        False,
    ),
}
TrainHarnessFlags = {
    "coopt": flag(
        "harness-model co-optimization schedule (off or alternating); alternating also trains the "
        "model alone on the same rollout budget, one more training run, so the verdict can say "
        "whether doing both beat either alone",
        "off",
        choices=("off", "alternating"),
    ),
    "harness_opt": flag(
        "harness refinement engine (gepa or skillopt); frozen-weight unless paired with --coopt alternating",
        choices=("gepa", "skillopt"),
    ),
    "reflection_model": flag(
        "reflection LM used by GEPA/SkillOpt to propose harness refinements (overrides recipe/env)",
        metavar="MODEL",
    ),
    "reflection_api_base": _API_BASE,
}
RunFlags = {
    "recipe": arg("path to a recipe YAML (or catalog recipe id)"),
    "out": flag("override the recipe's report directory"),
    "dry_run": flag("read-only validation and resolved YAML preview", False),
    "no_cache": flag("re-measure the reference even if a cached baseline matches", False),
    "new_run_id": flag(
        "branch this run into <report>/NAME instead of reusing the directory", metavar="NAME"
    ),
    "model": flag("another model than the recipe's: a Hub id or a folder", metavar="MODEL"),
    "data": flag(
        "another data file: what the recipe trains on, or its calibration_data where it has steps",
        metavar="FILE",
    ),
    "eval_data": flag("for pipeline recipes: override eval_data", metavar="FILE"),
    "export_anyway": flag(
        "for pipeline recipes: allow consuming a model whose run gate blocked export", False
    ),
    "reflection_model": flag(
        "override reflection LM for harness_refine / coopt / trace_repair / skillopt_sleep pipeline steps",
        metavar="MODEL",
    ),
    "reflection_api_base": _API_BASE,
}

PIPELINE_ONLY = ("eval_data", "export_anyway")
OF_ONE_RUN = ("eval", "no_eval", "verify_export", "replay_mix", "early_stop", "no_cache")
OVER_A_RECIPE = ("gguf_file", "pre_flight.allow_high_lr", "training.stop_after_round")
OVER_ALL_STEPS = ("eval.strict_gate", "export.format")
OF_A_HARNESS = ("transform.harness", "transform.guard", "transform.efficiency_weight")

GpusFlag = {
    "gpus": flag("number of GPUs (1: single-process fast path; 2+: accelerate DDP/FSDP2)", 1, "N")
}
OffloadFlag = {"fsdp_offload": flag("with --gpus >= 2: offload FSDP2 parameters to CPU RAM", False)}
DoctorFlags = {"as_json": as_json("emit JSON")}
StopFlags = {"run": arg("the run's directory (--out)", metavar="RUN")}
ResumeFlags = {
    "run": arg("directory of an interrupted run", metavar="RUN"),
    "out": flag("output directory (default: RUN-resumed)", metavar="DIR"),
    "overwrite": flag("reuse/replace existing --out directory", False),
    "export_anyway": flag(
        "continue a pipeline past a train stage whose Ship-Gate held back export", False
    ),
    "gpus": flag("train on N GPUs", int, "N"),
    "stop_after_round": flag(
        "in training.vllm_mode: sequential or streamed packed-GGUF GRPO, stop cleanly after "
        "completing 1-indexed round N",
        int,
        "N",
    ),
}
RegradeFlags = {
    "regrade": flag(
        "rescore saved held-out generations in RUN without loading a model or GPU", False
    ),
    "verifier": flag(
        "with --regrade: what scores the saved answers again (default: the run's own reward), "
        "e.g. env:math-verify, gsm8k-mini, judge:<model>, rubric:FILE@<model>, or "
        "path/to/file.py:function",
        metavar="SPEC",
    ),
    "group_col": flag(
        "with --regrade: column or metadata field used for per-group paired stats (default: eval_name)",
        "eval_name",
        "COL",
    ),
}
ExplainFlags = {
    "run_dir": arg("report directory written by train, run, or search"),
    "as_json": as_json("emit structured JSON brief"),
    "as_md": flag("emit Markdown brief", False, names=("--md",)),
    "as_plain": flag("emit plain sentences", False, names=("--plain",)),
}
ValidateFlags = {
    "recipe": arg("path to a recipe YAML"),
    "as_json": flag(
        "emit JSON (ok, valid, errors, warnings, summary, refused), the shape of the app server's "
        "POST /v0/validate; a refusal is JSON too, with exit code 2",
        False,
        names=("--json",),
    ),
}
RecipesFlags = {"category": flag(_CATEGORY, metavar="CAT"), "as_json": as_json("emit JSON")}
RecipesListFlags = {
    "category": flag(_CATEGORY, argparse.SUPPRESS, "CAT", names=("--category", "--tag")),
    "as_json": flag("emit JSON", argparse.SUPPRESS, names=("--json",), action="store_true"),
}
RecipesFetchFlags = {
    "recipe_id": arg("catalog recipe id (e.g. sft/qwen3-4b-qlora)", metavar="ID"),
    "out": flag("write YAML to PATH instead of stdout", metavar="PATH"),
    "overwrite": flag("overwrite PATH if it already exists", False),
}
EnvCheckFlags = {
    "env_spec": arg(
        "environment identifier (e.g. env:math-verify, env:python-exec, vf:<name>, openenv:<url>)",
        metavar="ENV",
    ),
    "data": flag(
        "your training rows (JSONL/JSON/CSV/Parquet): checked as the environment's tasks, and "
        "against --eval-data for copies",
        metavar="FILE",
    ),
    "eval_data": flag(
        "your held-back rows: any that copy a training row are reported", metavar="FILE"
    ),
    "probes": flag(
        "also try known cheating answers on the environment's scoring (default: on)",
        True,
        action=argparse.BooleanOptionalAction,
    ),
    "max_tasks": flag("most tasks to check (default: 8)", 8, "N"),
    "as_json": as_json("emit structured JSON integrity report"),
}
