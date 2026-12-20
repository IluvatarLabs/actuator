# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Isolated GPU job management, projects, resilient persistence, and live event pub-sub.

GPU-heavy work (training, export, strict evaluation, merge, refusal removal, search,
synthetic data generation) runs in isolated CLI subprocesses so GPU memory is freed
cleanly when a job ends and worker faults cannot take down the server.

Each job's state is mirrored atomically to ``<root>/<id>/job.json``. On startup, any
corrupt ``job.json`` is quarantined into ``<root>/corrupt/`` with a warning instead of
preventing the server from booting.

A job's process outlives a server that dies (it runs in a session of its own), so the next
server on the same folder takes it up: each job's process (``server/runner.py``, which runs the
command and writes down its exit code) is recorded in ``<root>/<id>/process.json`` with its
start time, and a job found running whose process is still the one recorded (the same id, the
same start time and, where recorded (Linux), the same boot, so a reused id is never taken for it)
and is this job's runner (its command line holds ``actuator.server.runner`` and
``<job id>/exit_code`` or ``<job id>\\exit_code``, :func:`_runner_line`) is shown running, with
its progress, can be stopped and kept or cancelled, and its record is finished with the code it
ended with, at the time its runner wrote that code. A process that is not the job's runner is
never adopted or signalled. A job is ``lost`` where its process has gone without a code, or
where a process of it could not be ended. A record whose id is not a canonical UUID, or not its
folder's name, is set aside as a broken one is, and nothing is done on its word.

A job's command never outlives its runner unseen: on Linux the kernel sends it SIGTERM when the
runner ends (``server/runner.py``); on every POSIX system, once the server finds the runner gone
it ends what is left of the job's process group (:func:`_end_group`) and the job's log says so.

Each run (:data:`NUMBERED`) is given its number in its project when it is created
(``run_number``: one more than the highest that project has ever given, kept in
``<root>/projects.json`` so a number is never given twice, after a removal or a restart).
"""

from __future__ import annotations

import argparse
import asyncio
import functools
import importlib.util
import json
import logging
import os
import re
import shutil
import signal
import stat
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path, PureWindowsPath
from typing import Any

from actuator.data.rows import SUFFIXES
from actuator.errors import ActuatorRefusal
from actuator.recipes import named, train
from actuator.server.runner import is_cli_argv, is_cli_line, is_runner_argv, is_runner_line

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

#: Job kind -> CLI words before its source.
COMMANDS: dict[str, list[str]] = {
    "recipe": ["run"],
    "pipeline": ["run"],
    "search": ["search"],
    "train": ["train", "--data"],
    "generate": ["data", "generate"],
    "export": ["export"],
    "resume": ["resume"],
    "push": ["push"],
    "eval": ["eval"],
    "merge": ["merge"],
    "abliterate": ["abliterate"],
    "convert": ["convert"],
    "steer": ["steer"],
    "diff": ["diff"],
    "compress-rotate": ["compress", "rotate"],
    "compress-prune": ["compress", "prune"],
    "compress-recover": ["compress", "recover"],
    "compress-draft-head": ["compress", "draft-head"],
    "compress-search": ["compress", "search"],
    "data-validate": ["data", "validate"],
    "data-split": ["data", "split"],
    "data-filter": ["data", "filter"],
    "corpus-build": ["data", "build"],
    "corpus-pull": ["data", "pull"],
}

#: Flag that receives the server-chosen report directory (None when the command writes none).
REPORT_FLAGS: dict[str, str | None] = {kind: "--out" for kind in COMMANDS} | {
    "push": None,
    "data-validate": None,
}

FILTERED = "kept.jsonl"

SOURCE_KEYS: dict[str, str] = {
    "pipeline": "recipe",
    "export": "artifact",
    "push": "artifact",
    "eval": "artifact",
    "diff": "artifact",
    "abliterate": "model",
    "convert": "model",
    "steer": "model",
    "compress-rotate": "model",
    "compress-prune": "model",
    "compress-recover": "model",
    "compress-draft-head": "model",
    "compress-search": "model",
}

FOLDER_SOURCES = (
    "export",
    "push",
    "eval",
    "diff",
    "compress-rotate",
    "compress-prune",
    "compress-recover",
    "compress-draft-head",
    "compress-search",
)
ROWS_KINDS = ("train", "data-validate", "data-split", "data-filter")
FORMATS = ("gguf", "merged", "torchao", "vllm", "mlx", "adapter", "lora-gguf")
BY_JOB = ("export", "push", "eval", "diff")
RUNS = (
    "train",
    "recipe",
    "pipeline",
    "resume",
    "search",
    "merge",
    "abliterate",
    "convert",
    "steer",
    "compress-rotate",
    "compress-prune",
    "compress-recover",
    "compress-draft-head",
    "compress-search",
)
NUMBERED = tuple(
    kind
    for kind in COMMANDS
    if kind
    not in (
        "export",
        "push",
        "diff",
        "generate",
        "data-validate",
        "data-split",
        "data-filter",
        "corpus-build",
        "corpus-pull",
    )
)
"""The kinds a project lists as its runs (the app's ``isRun``: every attempt at a model, a judging
on another test among them), each given a ``run_number`` when it is created; the others are jobs
on a run, numbered ``null``."""
PROJECT_LIMIT = 80

SERVER_FLAGS = frozenset(
    {"--out", "--report", "--dry-run", "--json", "--overwrite", "--live", "--new-run-id"}
)
"""Flags the server sets itself, so no request sets them: the report folder (a new one for each
job, so nothing is ever overwritten), the preview's read-only dry run, and the terminal's own
display. ``--output`` is intentionally not here because ``abliterate`` uses ``--output`` to choose
``adapter`` vs ``merged`` rather than a filesystem path."""
OWNED: dict[str, frozenset[str]] = {
    "train": frozenset({"--data"}),
    "pipeline": frozenset(
        {
            "--eval",
            "--no-eval",
            "--verify-export",
            "--strict-gate",
            "--export",
            "--canary",
            "--safety-canary",
            "--preserve-safety",
            "--safety-data",
            "--judge",
            "--preserve-kl",
            "--replay-mix",
            "--adaptive-kl",
            "--adaptive-kl-ema",
            "--adaptive-kl-factor",
            "--agem",
            "--early-stop",
            "--no-cache",
            "--fsdp-offload",
            "--gpus",
        }
    ),
}
"""Per kind, a flag the request sets by another field: train's ``--data`` carries the source
(``source_path``, ``source_text``, ``source_hub``) and ``more_sources``."""
RESERVED = frozenset(
    {
        "kind", "project", "again_from", "source_path", "source_text", "source_name",
        "source_hub", "artifact", "job", "out",
    }
)
"""Request fields that are the server's own across every kind, never read as a command's option."""
RESERVED_BY_KIND: dict[str, frozenset[str]] = {
    "train": frozenset({"mode", "overrides", "more_sources"}),
    "export": frozenset({"format"}),
    "corpus-build": frozenset({"spec_yaml", "name"}),
    "corpus-pull": frozenset({"source", "source_path", "provider_project", "name", "tag", "feedback", "since", "until"}),
}
"""Per-kind request fields handled directly by the server (e.g. train's ``mode``/``overrides``/
``more_sources`` and export's ``format``), keeping colliding CLI flags such as ``abliterate``'s
``--mode`` exposed as normal options."""
SPEC_FIELDS = ("backend", "model", "endpoint", "max_new_tokens")
"""Documents to examples: the generation spec the server writes from these fields
(``recipes.data.GenerateSpec``), with ``documents`` and ``count`` passed as flags."""

TRAIN_SUFFIXES = tuple(s for s in SUFFIXES if s != ".parquet")

SUMMARY_KEYS = (
    "id",
    "kind",
    "status",
    "exit_code",
    "cancelled",
    "report",
    "source",
    "command",
    "created_at",
    "started_at",
    "finished_at",
    "request",
    "run_number",
)
LATER_KEYS: dict[str, Any] = {"request": None, "run_number": None}
OPTIONAL_KEYS: dict[str, Any] = {
    "lost": False,
    "stop_requested": False,
    "project": None,
    "again_from": None,
}

LOG_NAME = "stdout.log"
EVENTS_NAME = "events.jsonl"
REFUSAL_NAME = "refusal.json"
PROCESS_NAME = "process.json"
"""A running job's process, ``{"pid", "started", "tasks", "boot_id"}``: the runner's process id,
its start time as :func:`_started` reads it, the job's task folder and, on Linux, the boot it
started in (:func:`_boot_id`; absent elsewhere and in records written before it was kept), so the
next server can take the job up (:meth:`JobStore._take_up`). The desktop shell reads the
process id, the start time and the boot to stop a run on quitting, holds the process to the same
checks as :func:`_is_runner` and :func:`_running` before any signal, and computes the start time
exactly as :func:`_started` does (on macOS, ``ps`` run with :data:`_PS_ENV`)."""
EXIT_NAME = "exit_code"
"""The exit code of a job's command, written by ``server/runner.py`` when it ends."""
PROJECTS_NAME = "projects.json"
"""Each project's own record, ``{name: {"last_run_number": N}}``: the highest run number the
project has given (:meth:`JobStore._number`)."""
TASKS_PREFIX = "actuator-job-"
"""A job's task folder is ``<temp>/actuator-job-<job id>-<random>`` (``tempfile.mkdtemp``): the
only folder the server deletes by a path read from a job's files (:func:`_own_tasks`)."""
RUNNER = "actuator.server.runner"
WATCH_EVERY = 1.0
_UNENDED = (
    "Actuator could not end every process of this job: one still ran after it was sent the "
    "signal no process can refuse. Restart the computer to end it."
)
"""Seconds between looks at a taken-up job's process."""
LOCK_NAME = ".serve.lock"
REMOVING = ".removing-"
QUARANTINE_DIR = "corrupt"
EXIT_WAIT = 5.0
KILL_WAIT = 10.0
"""Seconds a process group is given to be gone after SIGKILL, which no process can refuse; one
still there after this is stuck in the system (a driver, a disk that does not answer)."""
KEEPS = ("train", "recipe", "resume")

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="microseconds")


def project_name(raw: Any, *, what: str = "project") -> str | None:
    """Normalize a project name: collapse whitespace, strip, bound to PROJECT_LIMIT."""
    if raw is None:
        return None
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{what} must be a string, not {type(raw).__name__}")
    cleaned = re.sub(r"\s+", " ", raw).strip()
    if not cleaned:
        return None
    if len(cleaned) > PROJECT_LIMIT:
        raise ActuatorRefusal(
            f"{what} is {len(cleaned)} characters long; the maximum is {PROJECT_LIMIT}"
        )
    return cleaned


def train_suffix(name: str | None) -> str:
    """Suffix under which pasted rows are saved, validated against text formats."""
    suffix = Path(name or "source.jsonl").suffix.lower()
    if suffix not in TRAIN_SUFFIXES:
        raise ActuatorRefusal(f"source_name {name!r} does not end in one of {list(TRAIN_SUFFIXES)}")
    return suffix


class RootInUse(ActuatorRefusal):
    """Another ``actuator serve`` holds this jobs root."""


class NotFinished(ActuatorRefusal):
    """A job is queued or running, so removal is refused (HTTP 409)."""


def columns_flag(columns: Any) -> str:
    """Build ``--columns=SRC=DST,...`` from a mapping of file columns to target fields."""
    if not isinstance(columns, dict) or not all(
        isinstance(key, str) and isinstance(value, str) and key and value
        for key, value in columns.items()
    ):
        raise ActuatorRefusal(
            'columns maps a column of your file to the field it fills, for example '
            '{"question": "prompt", "answer": "completion"}'
        )
    for name in (*columns, *columns.values()):
        if "," in name or "=" in name:
            raise ActuatorRefusal(
                f"the column {name!r} has a comma or an equals sign in its name, which the "
                "column mapping cannot pass on; rename that column in your file"
            )
    return "--columns=" + ",".join(f"{key}={value}" for key, value in columns.items())


def _train_options(body: dict[str, Any]) -> list[str]:
    options: list[str] = []
    more, weights = body.get("more_sources"), body.get("mix_weights")
    if more is not None:
        if not isinstance(more, list) or not all(isinstance(m, str) and m for m in more):
            raise ActuatorRefusal(
                "more_sources lists further datasets to mix in, each a file on this computer or "
                'a Hub dataset id, for example ["more.jsonl", "owner/name"]'
            )
        for source in more:
            options += ["--data", source]
    if isinstance(weights, list):
        if not all(isinstance(w, (int, float)) and not isinstance(w, bool) for w in weights):
            raise ActuatorRefusal(
                "mix_weights lists one number per dataset, in order, for example [0.7, 0.3]"
            )
        options.append("--mix-weights=" + ",".join(str(w) for w in weights))
    return options


class _Refused(Exception):
    """A parser's error, raised instead of argparse's exit."""


def _refuse(message: str) -> None:
    raise _Refused(message)


def _ensure_passthrough_options(parser: argparse.ArgumentParser) -> None:
    """Register modular harness/co-opt and adapter-composition flags on the cached CLI parser if
    the underlying CLI module has not registered them yet; when already present in
    ``build_parser()``, defer strictly to the CLI's own definitions."""
    subparsers = next(
        (a for a in parser._actions if isinstance(a, argparse._SubParsersAction)), None
    )
    if subparsers is None:
        return

    train_p = subparsers.choices.get("train")
    if train_p is not None:
        existing = {opt for a in train_p._actions for opt in a.option_strings}
        missing = [
            flag
            for flag in (
                "--harness",
                "--coopt",
                "--harness-opt",
                "--guard",
                "--efficiency-shaping",
                "--reflection-model",
            )
            if flag not in existing
        ]
        if missing:
            grp = next(
                (
                    group
                    for group in train_p._action_groups
                    if group.title and group.title.startswith("agent harness & co-optimization")
                ),
                None,
            ) or train_p.add_argument_group("agent harness & co-optimization")
            if "--harness" in missing:
                grp.add_argument(
                    "--harness",
                    default=None,
                    metavar="NAME",
                    help="external agent harness to train or optimize against (e.g. pi, opencode, hermes, codex)",
                )
            if "--coopt" in missing:
                grp.add_argument(
                    "--coopt",
                    choices=("off", "alternating"),
                    default="off",
                    help="co-optimization schedule: off (default) or alternating (interleave harness refinement and adapter training)",
                )
            if "--harness-opt" in missing:
                grp.add_argument(
                    "--harness-opt",
                    choices=("gepa", "skillopt"),
                    default=None,
                    help="harness prompt and skill optimizer engine (gepa or skillopt)",
                )
            if "--guard" in missing:
                grp.add_argument(
                    "--guard",
                    action="store_true",
                    default=False,
                    help="route harness tool calls through the local tool-call safety guard proxy",
                )
            if "--efficiency-shaping" in missing:
                grp.add_argument(
                    "--efficiency-shaping",
                    dest="efficiency_shaping",
                    action="store_true",
                    default=False,
                    help="enable success-gated tool-call efficiency shaping for GRPO harness runs",
                )
            if "--reflection-model" in missing:
                grp.add_argument(
                    "--reflection-model",
                    dest="reflection_model",
                    default=None,
                    metavar="MODEL",
                    help="model used by GEPA or SkillOpt to reflect on failed harness trajectories (defaults to --model)",
                )

    merge_p = subparsers.choices.get("merge")
    if merge_p is not None:
        existing = {opt for a in merge_p._actions for opt in a.option_strings}
        if "--lora-soup" not in existing or "--super-adapter" not in existing:
            for action in merge_p._actions:
                if not action.option_strings and action.dest == "config":
                    action.nargs = "?"
                    action.default = None
                    break
            grp = merge_p.add_argument_group("adapter composition")
            if "--lora-soup" not in existing:
                grp.add_argument(
                    "--lora-soup",
                    nargs="+",
                    default=None,
                    metavar="ADAPTER",
                    help="combine LoRA adapter directories via exact rank concatenation or SVD",
                )
            if "--super-adapter" not in existing:
                grp.add_argument(
                    "--super-adapter",
                    nargs="+",
                    default=None,
                    metavar="ADAPTER",
                    help="combine multi-harness LoRA adapter directories via rank concatenation",
                )
            if "--weights" not in existing:
                grp.add_argument(
                    "--weights",
                    type=float,
                    nargs="+",
                    default=None,
                    metavar="FLOAT",
                    help="with --lora-soup: one scalar weight per adapter (default: equal weights)",
                )
            if "--weight" not in existing:
                grp.add_argument(
                    "--weight",
                    type=float,
                    default=None,
                    metavar="FLOAT",
                    help="scaling weight for --super-adapter (default: 0.5)",
                )
            if "--method" not in existing:
                grp.add_argument(
                    "--method",
                    choices=("cat", "svd"),
                    default=None,
                    help="adapter soup composition method (cat or svd)",
                )

    data_p = subparsers.choices.get("data")
    if data_p is not None:
        data_sub = next(
            (a for a in data_p._actions if isinstance(a, argparse._SubParsersAction)), None
        )
        if data_sub is not None and "pull" not in data_sub.choices:
            pull_p = data_sub.add_parser(
                "pull",
                help="pull traces from SITREP or observability providers into a shaped corpus",
            )
            pull_p.add_argument(
                "--source",
                required=True,
                help="trace source (sitrep, langfuse, langsmith, braintrust, posthog, or local JSONL path)",
            )
            pull_p.add_argument(
                "--shape",
                choices=("sft", "decision", "router", "tasks"),
                default="sft",
                help="target corpus row shape (sft, decision, router, or tasks)",
            )
            pull_p.add_argument(
                "--out",
                required=True,
                metavar="DIR",
                help="output directory for pulled corpus splits and manifest",
            )
            pull_p.add_argument("--host", default=None, help="provider base URL")
            pull_p.add_argument("--project", default=None, help="provider project filter")
            pull_p.add_argument("--model", default=None, help="model name filter")
            pull_p.add_argument("--tag", action="append", default=None, help="tag filter (repeatable)")
            pull_p.add_argument("--feedback", default=None, help="feedback tag filter")
            pull_p.add_argument("--since", default=None, help="ISO-8601 start timestamp")
            pull_p.add_argument("--until", default=None, help="ISO-8601 end timestamp")
            pull_p.add_argument("--limit", type=int, default=None, help="maximum traces to pull")
            pull_p.add_argument(
                "--allow-insecure-http",
                action="store_true",
                default=False,
                help="allow plain HTTP for self-hosted non-loopback trace servers",
            )
            pull_p.add_argument(
                "--allow-private-lan",
                action="store_true",
                default=False,
                help="allow RFC1918/ULA private LAN addresses for trusted self-hosted trace servers",
            )
            pull_p.add_argument(
                "--json",
                dest="as_json",
                action="store_true",
                default=False,
                help="emit pull summary as JSON",
            )


@functools.cache
def _parser() -> argparse.ArgumentParser:
    """``actuator``'s own parser, built once, every parser in it raising its error instead of
    exiting (so a request is checked in this process, by the command line's own rules)."""
    from actuator.cli._main import build_parser

    parser = build_parser()
    _ensure_passthrough_options(parser)
    stack = [parser]
    while stack:
        each = stack.pop()
        each.error = _refuse  # type: ignore[method-assign]
        for action in each._actions:
            if isinstance(action, argparse._SubParsersAction):
                stack.extend(action.choices.values())
    return parser


def _command_parser(kind: str) -> argparse.ArgumentParser:
    parser = _parser()
    words = [w for w in COMMANDS[kind] if not w.startswith("-")]
    for word in words:
        found = next(a for a in parser._actions if isinstance(a, argparse._SubParsersAction))
        parser = found.choices[word]
    return parser


def parse_argv(argv: list[str]) -> argparse.Namespace:
    """``argv`` (the words after ``actuator``) as the command line reads it, refused where the
    command line would refuse it, with its own reason."""
    try:
        return _parser().parse_args(argv)
    except _Refused as exc:
        raise ActuatorRefusal(f"The command line does not take this request: {exc}") from None


def _kind_of(action: argparse.Action) -> tuple[str, list[Any] | None]:
    """An option's ``type`` (``number``, ``text``, ``choice``, ``switch``) and its choices; a
    recipe key's from its schema field."""
    if action.nargs == 0:
        return "switch", None
    if action.dest in named.KEYS:
        schema = named.KEYS[action.dest].json_schema()
        branches = [b for b in schema.get("anyOf", [schema]) if b.get("type") != "null"]
        if branches and all("enum" in b or "const" in b for b in branches):
            return "choice", [v for b in branches for v in b.get("enum", [b.get("const")])]
        types = {branch.get("type") for branch in branches}
        return ("number" if types and types <= {"integer", "number"} else "text"), None
    if action.choices:
        return "choice", list(action.choices)
    if action.type in (int, float):
        return "number", None
    return "text", None


def _plain_default(value: Any) -> Any:
    if value is argparse.SUPPRESS:
        return None
    if isinstance(value, tuple):
        value = list(value)
    try:
        json.dumps(value)
    except (TypeError, ValueError):
        return str(value)
    return value


_ES_GOAL_WORDS = "Evolution Strategies (ES)"
_ES_FALLBACK_OPTIONS: tuple[dict[str, Any], ...] = (
    {
        "name": "es_population",
        "flag": "--es-population",
        "type": "number",
        "choices": None,
        "default": 30,
        "help": "Population size (candidates evaluated per Evolution Strategies iteration).",
        "group": "evolution strategies",
    },
    {
        "name": "es_sigma",
        "flag": "--es-sigma",
        "type": "number",
        "choices": None,
        "default": 0.001,
        "help": "Gaussian perturbation noise scale (sigma) for Evolution Strategies.",
        "group": "evolution strategies",
    },
    {
        "name": "es_alpha",
        "flag": "--es-alpha",
        "type": "number",
        "choices": None,
        "default": None,
        "help": "Update step size (alpha) for Evolution Strategies (defaults to sigma / 2).",
        "group": "evolution strategies",
    },
    {
        "name": "es_antithetic",
        "flag": "--es-no-antithetic",
        "type": "switch",
        "choices": None,
        "default": True,
        "help": "Use antithetic mirrored perturbation pairs (enabled by default).",
        "group": "evolution strategies",
    },
    {
        "name": "es_lora",
        "flag": "--es-lora",
        "type": "switch",
        "choices": None,
        "default": False,
        "help": "Optimize a LoRA adapter instead of full model weights.",
        "group": "evolution strategies",
    },
    {
        "name": "es_backend",
        "flag": "--es-backend",
        "type": "choice",
        "choices": ["hf", "vllm"],
        "default": None,
        "help": "Rollout inference backend for Evolution Strategies.",
        "group": "evolution strategies",
    },
    {
        "name": "es_master_weights",
        "flag": "--es-master-weights",
        "type": "choice",
        "choices": ["fp32", "bf16"],
        "default": None,
        "help": "Master weight precision during Evolution Strategies updates.",
        "group": "evolution strategies",
    },
    {
        "name": "es_batch_size",
        "flag": "--es-batch-size",
        "type": "number",
        "choices": None,
        "default": None,
        "help": "Rollout prompt batch size for Evolution Strategies.",
        "group": "evolution strategies",
    },
    {
        "name": "es_reward_shaping",
        "flag": "--es-reward-shaping",
        "type": "choice",
        "choices": ["zscore", "centered_rank", "raw"],
        "default": None,
        "help": "Reward shaping transform across the Evolution Strategies population.",
        "group": "evolution strategies",
    },
    {
        "name": "es_max_tokens",
        "flag": "--es-max-tokens",
        "type": "number",
        "choices": None,
        "default": None,
        "help": "Maximum generated tokens per rollout in Evolution Strategies.",
        "group": "evolution strategies",
    },
)


_COMPRESS_FALLBACK_OPTIONS: dict[str, tuple[dict[str, Any], ...]] = {
    "compress-recover": (
        {
            "name": "against",
            "flag": "--against",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Path or Hugging Face Hub ID of the 16-bit reference model.",
            "group": "options",
        },
        {
            "name": "method",
            "flag": "--method",
            "type": "choice",
            "choices": ["eora"],
            "default": "eora",
            "help": "Training-free post-quantization recovery method (default: eora).",
            "group": "options",
        },
        {
            "name": "rank",
            "flag": "--rank",
            "type": "number",
            "choices": None,
            "default": 64,
            "help": "LoRA rank for the EoRA recovery adapter (default: 64).",
            "group": "options",
        },
        {
            "name": "tikhonov",
            "flag": "--tikhonov",
            "type": "number",
            "choices": None,
            "default": 1e-4,
            "help": "Tikhonov diagonal damping lambda for eigenspace stability (default: 1e-4).",
            "group": "options",
        },
        {
            "name": "calibration_data",
            "flag": "--calibration-data",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Calibration rows file (JSONL, JSON, or TXT) for input activation eigenspace estimation.",
            "group": "options",
        },
        {
            "name": "max_samples",
            "flag": "--max-samples",
            "type": "number",
            "choices": None,
            "default": 64,
            "help": "Maximum calibration samples to pass through the 16-bit reference (default: 64).",
            "group": "options",
        },
        {
            "name": "max_seq_len",
            "flag": "--max-seq-len",
            "type": "number",
            "choices": None,
            "default": 1024,
            "help": "Maximum sequence length per calibration sample (default: 1024).",
            "group": "options",
        },
        {
            "name": "export_anyway",
            "flag": "--export-anyway",
            "type": "switch",
            "choices": None,
            "default": False,
            "help": "Allow transforming a model whose run gate blocked export.",
            "group": "options",
        },
    ),
    "compress-draft-head": (
        {
            "name": "method",
            "flag": "--method",
            "type": "choice",
            "choices": ["eagle3", "mtp"],
            "default": "eagle3",
            "help": "Speculative decoding draft-head method: eagle3 (default) or mtp.",
            "group": "options",
        },
        {
            "name": "data",
            "flag": "--data",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Training dataset file (JSONL/JSON) for draft-head distillation.",
            "group": "options",
        },
        {
            "name": "steps",
            "flag": "--steps",
            "type": "number",
            "choices": None,
            "default": None,
            "help": "Optional maximum SpecForge training steps.",
            "group": "options",
        },
        {
            "name": "epochs",
            "flag": "--epochs",
            "type": "number",
            "choices": None,
            "default": None,
            "help": "Optional number of SpecForge training epochs.",
            "group": "options",
        },
        {
            "name": "gguf_out",
            "flag": "--gguf-out",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Optional directory or .gguf path for EAGLE-3 GGUF conversion (4 supported archs only).",
            "group": "options",
        },
        {
            "name": "draft_arch",
            "flag": "--draft-arch",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Optional expected draft architecture for upfront GGUF compatibility validation.",
            "group": "options",
        },
        {
            "name": "sglang_url",
            "flag": "--sglang-url",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "External SGLang capture server URL for SpecForge online mode (default: http://127.0.0.1:30000).",
            "group": "options",
        },
        {
            "name": "mooncake_url",
            "flag": "--mooncake-url",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "External Mooncake HTTP metadata URL for SpecForge online mode (default: http://127.0.0.1:35880/metadata).",
            "group": "options",
        },
        {
            "name": "mooncake_master",
            "flag": "--mooncake-master",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "External Mooncake master RPC address (host:port; default: <mooncake-host>:35551).",
            "group": "options",
        },
        {
            "name": "export_anyway",
            "flag": "--export-anyway",
            "type": "switch",
            "choices": None,
            "default": False,
            "help": "Allow transforming a model whose run gate blocked export.",
            "group": "options",
        },
    ),
    "compress-search": (
        {
            "name": "target_vram",
            "flag": "--target-vram",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Hard VRAM ceiling including weights, KV cache, and runtime reserve (e.g. 12GB).",
            "group": "options",
        },
        {
            "name": "context",
            "flag": "--context",
            "type": "number",
            "choices": None,
            "default": 32768,
            "help": "Target context length for KV cache budgeting and evaluation (default: 32768).",
            "group": "options",
        },
        {
            "name": "data",
            "flag": "--data",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Calibration dataset file (disjoint from --eval-data).",
            "group": "options",
        },
        {
            "name": "eval_data",
            "flag": "--eval-data",
            "type": "text",
            "choices": None,
            "default": None,
            "help": "Unseen evaluation dataset file for KLD and rollout verification.",
            "group": "options",
        },
        {
            "name": "trials",
            "flag": "--trials",
            "type": "number",
            "choices": None,
            "default": 8,
            "help": "Number of Optuna multi-objective search trials (default: 8).",
            "group": "options",
        },
        {
            "name": "max_kld",
            "flag": "--max-kld",
            "type": "number",
            "choices": None,
            "default": None,
            "help": "Optional maximum allowed mean KL divergence per token.",
            "group": "options",
        },
        {
            "name": "seed",
            "flag": "--seed",
            "type": "number",
            "choices": None,
            "default": 42,
            "help": "Random seed for the Optuna multi-objective sampler (default: 42).",
            "group": "options",
        },
        {
            "name": "export_anyway",
            "flag": "--export-anyway",
            "type": "switch",
            "choices": None,
            "default": False,
            "help": "Allow searching a model whose run gate blocked export.",
            "group": "options",
        },
    ),
}


@functools.cache
def _options(kind: str) -> dict[str, tuple[argparse.Action | None, dict[str, Any]]]:
    """``name`` -> (the action, its listing) for every option of ``kind``'s command a request
    sets: each flag the command takes, but help, the server's own (:data:`SERVER_FLAGS`,
    :data:`OWNED`) and hidden ones."""
    try:
        parser = _command_parser(kind)
    except KeyError:
        fallback_entries = _COMPRESS_FALLBACK_OPTIONS.get(kind)
        if fallback_entries is None:
            raise
        return {entry["name"]: (None, dict(entry)) for entry in fallback_entries}
    titles = {id(a): group.title for group in parser._action_groups for a in group._group_actions}
    formatter = parser._get_formatter()
    found: dict[str, tuple[argparse.Action | None, dict[str, Any]]] = {}
    for action in parser._actions:
        if (
            not action.option_strings
            or action.help is argparse.SUPPRESS
            or isinstance(action, argparse._HelpAction)
        ):
            continue
        longs = [
            o
            for o in action.option_strings
            if o.startswith("--")
            and not (isinstance(action, argparse.BooleanOptionalAction) and o.startswith("--no-"))
        ]
        flag = longs[0] if longs else action.option_strings[0]
        if flag in SERVER_FLAGS or flag in OWNED.get(kind, ()):
            continue
        name = flag.lstrip("-").replace("-", "_")
        kind_of, choices = _kind_of(action)
        found[name] = (
            action,
            {
                "name": name,
                "flag": flag,
                "type": kind_of,
                "choices": choices,
                "default": _plain_default(action.default),
                "help": " ".join(formatter._expand_help(action).split()) if action.help else None,
                "group": titles.get(id(action)),
            },
        )
    if kind == "train":
        if "goal" in found:
            choices = found["goal"][1].get("choices")
            if isinstance(choices, list) and "es" not in choices:
                found["goal"][1]["choices"] = [*choices, "es"]
            # Hide the redundant CLI alias `--method` from Studio's option list while keeping
            # `method` accepted as an alias in `option_argv("train", ...)`.
            found.pop("method", None)
        if "es_no_antithetic" in found and "es_antithetic" not in found:
            anti_action, anti_entry = found.pop("es_no_antithetic")
            found["es_antithetic"] = (
                anti_action,
                {
                    **anti_entry,
                    "name": "es_antithetic",
                    "flag": "--es-no-antithetic",
                    "type": "switch",
                    "choices": None,
                    "default": True,
                },
            )
        for fallback in _ES_FALLBACK_OPTIONS:
            if fallback["name"] not in found:
                found[fallback["name"]] = (None, dict(fallback))
    for name, (_action, entry) in found.items():
        said = _choice_words(kind, name)
        if said is None or not entry["choices"]:
            continue
        # Each choice in words; a choice the command takes that has none is another name for one
        # listed (a paper's name for a method), still taken in a request but not offered.
        matched = [c for c in entry["choices"] if str(c) in said]
        if matched:
            entry["choices"] = matched
            entry["choice_words"] = {str(c): said[str(c)] for c in matched}
    if kind == "convert" and "preset" in found:
        from actuator.doors.convert import PRESETS

        # Each preset's token budget, every stage's tokens added up, as the setup offers it.
        found["preset"][1]["choice_words"] = {
            name: _tokens_words(sum(v for k, v in preset.items() if k.endswith("_tokens")))
            for name, preset in PRESETS.items()
        }
    return found


_METHOD_WORDS = {
    "sft": "learning from examples",
    "dpo": "learning from preference pairs",
    "orpo": "learning from preference pairs, in one step",
    "simpo": "learning from preference pairs without a reference model",
    "kto": "learning from answers marked good or bad",
    "grpo": "learning by trying, with a score",
    "distill": "learning from a teacher model",
    "self_distill": "learning from hints in your examples",
    "reward": "learning to score answers (a reward model)",
    "es": _ES_GOAL_WORDS,
    "circuit_breaker": "hardening safety guardrails (circuit breaker)",
}

CHOICE_WORDS: dict[str, dict[str, str]] = {
    "recipe": {
        "balanced": "balanced (the default length)",
        "best": "thorough",
        "fast": "quick try",
        "low-memory": "low memory",
    },
    "method": _METHOD_WORDS,
    "export": {"adapter": "the adapter alone", "merged": "one whole model, the adapter merged in"},
    "quant": {
        "nf4": "4-bit, for NVIDIA graphics cards",
        "affine4": "4-bit, for Macs with Apple silicon",
    },
    "q_bits": {
        "2": "2 bits per weight",
        "3": "3 bits per weight",
        "4": "4 bits per weight",
        "5": "5 bits per weight",
        "6": "6 bits per weight",
        "8": "8 bits per weight",
    },
    "device": {
        "cpu": "the processor",
        "mps": "the Mac's graphics",
        "cuda": "an NVIDIA graphics card",
    },
    "dtype": {
        "float32": "32-bit (float32)",
        "float16": "16-bit (float16)",
        "bfloat16": "16-bit (bfloat16)",
        "fp32": "32-bit (fp32)",
        "fp16": "16-bit (fp16)",
        "bf16": "16-bit (bf16)",
    },
    "vllm_mode": {
        "colocate": "sharing the training graphics card",
        "server": "on another graphics card",
        "async": "on another graphics card, while training goes on",
    },
    "vllm_weight_sharing": {
        "none": "Off",
        "auto": "Automatic",
        "shared": "Zero-copy shared",
        "sleep": "Sleep between steps",
    },
    "actgra_remainder_bits": {
        "4": "4-bit compact",
        "8": "8-bit high precision",
    },
    "teacher_model_kind": {
        "base": "the starting model",
        "ema": "a slow-moving copy of the model",
        "live": "the model as it trains",
    },
    "rubric_mode": {"veto": "can only take points away", "score": "adds to the score"},
    "reward_normalization": {
        "group": "within each group of answers",
        "batch": "across the whole batch",
        "none": "as scored, not rescaled",
        "per_reward": "each reward balanced on its own",
    },
    "moe_router": {"freeze": "keep fixed", "train": "let it train"},
    "lora_merge_aware": {"bf16": "match the merged 16-bit model"},
}
"""Each choice of a choice option in plain words, as the app lists it (``GET /v0/train/options``,
``GET /v0/jobs/options``): by the option's name, the same words for the same name on every kind.
The training engine's choices are product names the app writes itself."""


def _choice_words(kind: str, name: str) -> dict[str, str] | None:
    if kind == "train" and name in ("goal", "method"):
        from actuator.recipes.train import GOAL_WORDS

        words = dict(GOAL_WORDS)
        words.setdefault("es", _ES_GOAL_WORDS)
        return words
    if name == "method" and kind.startswith("compress-"):
        return None
    return CHOICE_WORDS.get(name)


def _tokens_words(count: int) -> str:
    """``about 708 million tokens``: a token budget in words, to three figures at most."""
    for size, unit in ((1e9, "billion"), (1e6, "million"), (1e3, "thousand")):
        if count >= size:
            value = count / size
            figure = f"{value:.0f}" if value >= 10 else f"{value:.1f}".rstrip("0").rstrip(".")
            return f"about {figure} {unit} tokens"
    return f"{count} tokens"


def options(kind: str) -> list[dict[str, Any]]:
    """``GET /v0/train/options``' list for ``kind``: every flag of its command a request sets,
    named by the flag (dashes as underscores), in the command's own order."""
    if kind not in COMMANDS:
        raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(COMMANDS)}")
    return [dict(entry) for _, entry in _options(kind).values()]


def _option_argv(
    action: argparse.Action | None, entry: dict[str, Any], name: str, value: Any
) -> list[str]:
    flag = entry["flag"]
    if name == "es_antithetic" and flag == "--es-no-antithetic":
        if not isinstance(value, bool):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        return [] if value else ["--es-no-antithetic"]
    if action is None:
        if entry.get("type") == "switch":
            if not isinstance(value, bool):
                raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
            return [flag] if value else []
        if isinstance(value, bool):
            return [flag] if value else []
        if isinstance(value, list):
            raise ActuatorRefusal(f"{name} takes one value, not a list")
        text = json.dumps(value) if isinstance(value, dict) else str(value)
        return [f"{flag}={text}"]
    if action.nargs == 0:
        if not isinstance(value, bool):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        if isinstance(action, argparse.BooleanOptionalAction):
            return [flag if value else "--no-" + flag[2:]]
        return [flag] if value else []
    if action.nargs == "?" and isinstance(value, bool):
        return [flag] if value else []
    many = isinstance(action, argparse._AppendAction) or action.nargs in ("*", "+")
    if isinstance(value, list) and not many:
        raise ActuatorRefusal(f"{name} takes one value, not a list")
    texts = [
        json.dumps(item)
        if action.dest in named.KEYS or isinstance(item, (bool, dict, list))
        else str(item)
        for item in (value if isinstance(value, list) else [value])
    ]
    if action.nargs in ("*", "+"):
        return [flag, *texts]
    return [f"{flag}={text}" for text in texts]


def option_argv(kind: str, body: dict[str, Any]) -> list[str]:
    """The request's options as ``kind``'s flags: a field named as a listed option
    (:func:`options`) sets that flag; a switch is true or false (``false`` writes ``--no-X``
    where the command has it); a list repeats a flag that takes several. ``null`` leaves an
    option unset. Fields the server owns (:data:`RESERVED`, :data:`RESERVED_BY_KIND`, the kind's
    source field and, for documents to examples, :data:`SPEC_FIELDS`) are not options; any other
    field is refused by name, so a setting the request meant is never dropped in silence."""
    known = _options(kind)
    aliases: set[str] = set()
    if kind == "train":
        if "es_antithetic" in known:
            aliases.add("es_no_antithetic")
        if "goal" in known:
            aliases.add("method")
    own = (
        RESERVED
        | RESERVED_BY_KIND.get(kind, frozenset())
        | {SOURCE_KEYS.get(kind)}
        | (set(SPEC_FIELDS) if kind == "generate" else set())
    )
    unknown = sorted(
        name for name in body if name not in known and name not in aliases and name not in own
    )
    if unknown:
        article = "An" if kind[0] in "aeiou" else "A"
        named = " or ".join(map(repr, unknown))
        raise ActuatorRefusal(
            f"{article} {kind} job does not take the setting{'s' if len(unknown) > 1 else ''} "
            f"{named}, so nothing was started. The settings {article.lower()} {kind} job takes "
            f"are listed by GET /v0/jobs/options?kind={kind}.",
            code="setting_unknown",
            facts={"kind": kind, "settings": unknown},
        )
    if (
        kind == "train"
        and body.get("es_antithetic") is not None
        and body.get("es_no_antithetic") is not None
    ):
        anti, no_anti = body["es_antithetic"], body["es_no_antithetic"]
        if not isinstance(anti, bool):
            raise ActuatorRefusal(f"es_antithetic is true or false, not {anti!r}")
        if not isinstance(no_anti, bool):
            raise ActuatorRefusal(f"es_no_antithetic is true or false, not {no_anti!r}")
        if anti == no_anti:
            raise ActuatorRefusal("es_antithetic and es_no_antithetic contradict each other")
    argv: list[str] = []
    for name, value in body.items():
        if name in own or value is None:
            continue
        if name == "es_no_antithetic" and name in aliases:
            if not isinstance(value, bool):
                raise ActuatorRefusal(f"es_no_antithetic is true or false, not {value!r}")
            if body.get("es_antithetic") is None and value:
                anti_action, anti_entry = known["es_antithetic"]
                argv += _option_argv(anti_action, anti_entry, "es_antithetic", False)
            continue
        if name == "method" and name in aliases:
            if isinstance(value, (bool, dict, list)):
                raise ActuatorRefusal(f"method takes one value, not {value!r}")
            argv.append(f"--method={value}")
            continue
        action, entry = known[name]
        if name == "columns" and isinstance(value, dict):
            argv.append(columns_flag(value))
        elif kind == "train" and name == "mix_weights" and isinstance(value, list):
            continue  # _train_options
        elif kind == "merge" and name == "weights" and isinstance(value, list):
            if not value or not all(
                isinstance(w, (int, float)) and not isinstance(w, bool) for w in value
            ):
                raise ActuatorRefusal(
                    "weights lists one number per adapter, for example [0.6, 0.4]"
                )
            if action.nargs in ("*", "+"):
                argv += [entry["flag"], *(str(w) for w in value)]
            else:
                argv.append("--weights=" + ",".join(str(w) for w in value))
        elif (
            kind == "merge"
            and name == "weights"
            and isinstance(value, str)
            and action.nargs in ("*", "+")
            and "," in value
        ):
            parts = [part.strip() for part in value.split(",") if part.strip()]
            argv += [entry["flag"], *(parts or [value])]
        else:
            argv += _option_argv(action, entry, name, value)
    return argv


def _named_form(body: dict[str, Any]) -> str | None:
    """The export form the request names by its own option (``gguf: true``, ``lora_gguf: true``,
    ``vllm: "W4A16"``)."""
    return next(
        (
            form
            for form in FORMATS
            if body.get(form) not in (None, False)
            or body.get(form.replace("-", "_")) not in (None, False)
        ),
        None,
    )


def export_form(body: dict[str, Any]) -> str:
    """An export's form: the one its own option names, else ``format``, else ``gguf``."""
    form = _named_form(body) or body.get("format") or "gguf"
    if form not in FORMATS:
        raise ActuatorRefusal(f"format {form!r} is not one of {list(FORMATS)}")
    return form


def command_words(kind: str, body: dict[str, Any]) -> list[str]:
    """CLI words before the source argument for ``kind``: an export's form is ``format``
    (``gguf`` when no form is given at all) unless the request names the form's own option."""
    words = list(COMMANDS[kind])
    if kind == "export" and _named_form(body) is None:
        words.append(f"--{export_form(body)}")
    return words


def _generation_spec(body: dict[str, Any]) -> str:
    """Documents to examples from its fields alone: the generation spec, as YAML."""
    import yaml

    from actuator.data.generate import DOCUMENT_TOKENS
    from actuator.recipes.data import GenerateSpec

    spec = {key: body[key] for key in ("backend", "model", "endpoint") if body.get(key) is not None}
    spec["max_new_tokens"] = body.get("max_new_tokens") or DOCUMENT_TOKENS
    try:
        GenerateSpec(**spec)
    except ValueError as exc:  # pydantic's ValidationError
        problems = "; ".join(
            f"{'.'.join(str(p) for p in error['loc'])}: {error['msg']}"
            for error in getattr(exc, "errors", list)()
        ) or " ".join(str(exc).split())
        raise ActuatorRefusal(
            f"Writing examples from documents needs backend (ollama or transformers), model and, "
            f"for Ollama, an endpoint on this computer: {problems}"
        ) from None
    return yaml.safe_dump(spec, sort_keys=False)


def _validate_gguf_file_arg(raw: Any, *, field: str = "gguf_file") -> str:
    """Validate a GGUF filename (or relative shard path inside a Hub GGUF repository)."""
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{field} must be a .gguf filename or relative shard path")
    cleaned = raw.strip()
    if (
        not cleaned
        or "\x00" in cleaned
        or "\n" in cleaned
        or "\r" in cleaned
        or cleaned.startswith(("/", "\\", "~"))
        or Path(cleaned).is_absolute()
        or bool(PureWindowsPath(cleaned).drive)
        or ".." in cleaned.replace("\\", "/").split("/")
        or not cleaned.lower().endswith(".gguf")
    ):
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf filename")
    return cleaned


def _validate_local_gguf_file(raw: Any, *, field: str = "base_gguf") -> str:
    """Validate a local ``.gguf`` file path (refusing directories, Hub IDs, and symlinks to
    non-``.gguf`` targets)."""
    if not isinstance(raw, str):
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf file path")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"{field} {raw!r} is not a valid .gguf file path")
    candidate = Path(cleaned).expanduser()
    if not candidate.is_file():
        raise ActuatorRefusal(f"{field} {raw!r} is not a local .gguf file this server can read")
    resolved = candidate.resolve()
    if candidate.suffix.lower() != ".gguf" or resolved.suffix.lower() != ".gguf":
        raise ActuatorRefusal(f"{field} {raw!r} is not a local .gguf file this server can read")
    return str(resolved)


def _validate_model_source(
    kind: str, source_key: str, raw: str, *, gguf_file: str | None = None
) -> str:
    """Validate and resolve a model/artifact source for ``FOLDER_SOURCES``, ``train``, and ``export``.

    * ``eval`` and ``train`` accept local model directories, single ``.gguf`` files (verifying the
      resolved target also ends in ``.gguf`` to prevent symlink-extension spoofing), and Hugging
      Face Hub IDs (``quantize.is_hub_repo_id``, including Hub GGUF repos paired with
      ``gguf_file``).
    * ``export``, ``compress-rotate``, ``compress-prune``, ``compress-recover``,
      ``compress-draft-head``, and ``compress-search`` accept local directories and Hugging Face
      Hub IDs.
    * ``push`` accepts local directories only.
    """
    from actuator.actuators import quantize

    file_or_dir_hub_kinds = ("eval", "train")
    dir_or_hub_kinds = (
        "export",
        "compress-rotate",
        "compress-prune",
        "compress-recover",
        "compress-draft-head",
        "compress-search",
    )

    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"{source_key} {raw!r} is not a valid path or identifier")
    if gguf_file is not None:
        _validate_gguf_file_arg(gguf_file, field="gguf_file")
    candidate = Path(cleaned).expanduser()
    if candidate.is_dir():
        return str(candidate.resolve())
    if kind in file_or_dir_hub_kinds and candidate.is_file():
        resolved = candidate.resolve()
        if candidate.suffix.lower() == ".gguf" and resolved.suffix.lower() == ".gguf":
            return str(resolved)
        raise ActuatorRefusal(
            f"{source_key} {raw!r} is not a model directory, .gguf file, or Hugging Face Hub ID "
            "this server can read"
        )
    if (
        kind in (*file_or_dir_hub_kinds, *dir_or_hub_kinds)
        and ".." not in cleaned.split("/")
        and quantize.is_hub_repo_id(cleaned)
    ):
        return cleaned
    if kind in file_or_dir_hub_kinds:
        raise ActuatorRefusal(
            f"{source_key} {raw!r} is not a model directory, .gguf file, or Hugging Face Hub ID "
            "this server can read"
        )
    if kind in dir_or_hub_kinds:
        raise ActuatorRefusal(
            f"{source_key} {raw!r} is not a directory or Hugging Face Hub ID this server can read"
        )
    raise ActuatorRefusal(f"{source_key} {raw!r} is not a directory this server can read")


def _validate_pipeline_recipe_source(raw: Any) -> str:
    """Resolve a ``pipeline`` job's ``recipe`` field (a readable YAML file or catalog id)."""
    if not raw or not isinstance(raw, str):
        raise ActuatorRefusal("give recipe, a pipeline YAML path or catalog recipe id")
    cleaned = raw.strip()
    if not cleaned or "\x00" in cleaned or "\n" in cleaned or "\r" in cleaned:
        raise ActuatorRefusal(f"recipe {raw!r} is not a valid path or catalog recipe id")
    candidate = Path(cleaned).expanduser()
    if candidate.is_file():
        return str(candidate.resolve())
    if not cleaned.startswith(("/", "./", "../", "~", "\\")) and ".." not in cleaned.split("/"):
        from actuator.recipes.catalog import fetch_catalog

        try:
            return str(fetch_catalog(cleaned).resolve())
        except ActuatorRefusal:
            pass
    raise ActuatorRefusal(f"recipe {raw!r} is not a readable YAML file or catalog recipe id")


_EXAMPLE_KEYS = ("data", "eval_data", "calibration_data")
"""Rows files a ``pipeline`` or ``eval`` job reads that the app may name as a shipped example."""


def resolve_examples(body: dict[str, Any]) -> None:
    """A rows file named ``example:<name>`` in ``body`` (the built-in sample the app offers to
    check a model it did not train on) becomes the shipped file's path, as ``actuator train
    --data example:<name>`` reads it (``recipes.train._example``); ``actuator run`` and
    ``actuator eval`` read only files. An unknown name is refused, naming the shipped ones."""
    from actuator.recipes.train import EXAMPLE, _example

    for key in _EXAMPLE_KEYS:
        value = body.get(key)
        if isinstance(value, str) and value.startswith(EXAMPLE):
            body[key] = _example(value)


def job_request(
    kind: str, body: dict[str, Any], folder: Path
) -> tuple[str | None, str | None, list[str]]:
    """Validate and resolve ``(source, pasted_text, flags)`` for a job request."""
    source_key = SOURCE_KEYS.get(kind)
    is_folder = kind in FOLDER_SOURCES
    is_rows = kind in ROWS_KINDS

    if kind == "pipeline":
        recipe_val = body.get("recipe")
        path = body.get("source_path")
        text = body.get("source_text")
        if sum(given is not None for given in (recipe_val, path, text)) != 1:
            raise ActuatorRefusal("give exactly one of recipe, source_path and source_text")
        if recipe_val is not None:
            source: str | None = _validate_pipeline_recipe_source(recipe_val)
            text = None
        elif path is not None:
            if not isinstance(path, str) or not Path(path).expanduser().is_file():
                raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
            source = str(Path(path).expanduser().resolve())
            text = None
        else:
            source = str(folder / "source.yaml")
    elif source_key is not None:
        raw = body.get(source_key)
        if not raw or not isinstance(raw, str):
            raise ActuatorRefusal(f"give {source_key}, the model path or identifier for {kind}")
        if is_folder:
            source = _validate_model_source(kind, source_key, raw)
        else:
            candidate = Path(raw).expanduser()
            source = str(candidate.resolve()) if candidate.exists() else raw
        text = None
    elif (
        kind == "generate"
        and body.get("documents") is not None
        and body.get("source_path") is None
        and body.get("source_text") is None
    ):
        docs_path = Path(str(body["documents"])).expanduser()
        if not docs_path.exists():
            raise ActuatorRefusal(f"documents {body['documents']!r} is not a path this server can read")
        text = _generation_spec(body)
        source = str(folder / "source.yaml")
    elif kind == "corpus-build":
        from actuator.server.corpus import validate_concept_spec_yaml

        raw_spec = body.get("spec_yaml")
        raw_text = body.get("source_text")
        raw_path = body.get("source_path")
        if raw_spec is not None and raw_text is not None:
            raise ActuatorRefusal("give spec_yaml or source_text, not both")
        yaml_text = raw_spec if raw_spec is not None else raw_text
        if yaml_text is not None and raw_path is not None:
            raise ActuatorRefusal("give either spec_yaml/source_text or source_path, not both")
        if yaml_text is not None:
            _spec, canonical = validate_concept_spec_yaml(str(yaml_text))
            source = str(folder / "concept.yaml")
            text = canonical
        elif raw_path is not None:
            candidate = Path(str(raw_path)).expanduser()
            if not candidate.is_file():
                raise ActuatorRefusal(f"source_path {raw_path!r} is not a file this server can read")
            _spec, canonical = validate_concept_spec_yaml(candidate.read_text(encoding="utf-8"))
            source = str(folder / "concept.yaml")
            text = canonical
        else:
            raise ActuatorRefusal("corpus-build requires spec_yaml (or source_path)")
    elif kind == "corpus-pull":
        raw_src = str(body.get("source") or "").strip()
        if not raw_src:
            raise ActuatorRefusal("corpus-pull requires source")
        if raw_src.lower() == "jsonl":
            raw_path = body.get("source_path")
            if not raw_path:
                raise ActuatorRefusal("corpus-pull with source='jsonl' requires source_path")
            candidate = Path(str(raw_path)).expanduser()
            if not candidate.exists():
                raise ActuatorRefusal(f"source_path {raw_path!r} is not a path this server can read")
            source = str(candidate.resolve())
        else:
            source = raw_src
        text = None
    elif kind == "merge" and (
        body.get("lora_soup") is not None
        or body.get("super_adapter") is not None
        or body.get("mode") is not None
    ):
        merge_mode = body.get("mode")
        if merge_mode is not None and merge_mode not in ("lora_soup", "super_adapter"):
            raise ActuatorRefusal(
                f"merge mode {merge_mode!r} is not one of ['lora_soup', 'super_adapter']"
            )
        has_soup = body.get("lora_soup") is not None
        has_super = body.get("super_adapter") is not None
        if has_soup and has_super:
            raise ActuatorRefusal("choose either lora_soup or super_adapter, not both")
        if merge_mode == "lora_soup" and not has_soup:
            raise ActuatorRefusal("mode 'lora_soup' requires lora_soup adapter directory paths")
        if merge_mode == "super_adapter" and not has_super:
            raise ActuatorRefusal(
                "mode 'super_adapter' requires super_adapter adapter directory paths"
            )
        if body.get("source_path") is not None or body.get("source_text") is not None:
            raise ActuatorRefusal(
                "adapter composition (lora_soup / super_adapter) takes adapter directories directly, "
                "not source_path or source_text"
            )
        source, text = None, None
    else:
        path = body.get("source_path")
        text = body.get("source_text")
        hub = body.get("source_hub") if kind == "train" else None
        if sum(given is not None for given in (path, text, hub)) != 1:
            sources = (
                "source_path, source_text and source_hub"
                if kind == "train"
                else "source_path and source_text"
            )
            raise ActuatorRefusal(f"give exactly one of {sources}")
        is_local_harbor_dir = False
        if path is not None:
            candidate = Path(path).expanduser()
            if (
                kind == "train"
                and candidate.is_dir()
                and (
                    body.get("harness")
                    or body.get("harness_opt")
                    or body.get("coopt")
                    or (candidate / "tasks").is_dir()
                    or any(candidate.glob("*/task.toml"))
                )
            ):
                is_local_harbor_dir = True
            if not is_local_harbor_dir and not candidate.is_file():
                raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
        suffix = train_suffix(body.get("source_name")) if is_rows else ".yaml"
        pasted = folder / f"source{suffix}"
        source = (
            str(pasted)
            if text is not None
            else str(hub)
            if hub is not None
            else f"harbor:{Path(path).expanduser().resolve()}"
            if is_local_harbor_dir
            else str(Path(path).expanduser().resolve())
        )

    options: list[str] = []
    effective_body = body
    if kind == "train":
        mode = body.get("mode")
        if mode is not None and mode not in named.modes():
            raise ActuatorRefusal(f"mode {mode!r} is not one of {sorted(named.modes())}")
        named.compose([name for name in (mode, body.get("recipe")) if isinstance(name, str)])
        if mode is not None:
            options.append(f"--{mode}")
        raw_gguf_file = body.get("gguf_file")
        validated_gguf_file = (
            _validate_gguf_file_arg(raw_gguf_file, field="gguf_file")
            if raw_gguf_file is not None
            else None
        )
        raw_overrides = body.get("overrides")
        validated_override_gguf = None
        if isinstance(raw_overrides, dict) and raw_overrides.get("gguf_file") is not None:
            validated_override_gguf = _validate_gguf_file_arg(
                raw_overrides["gguf_file"], field="overrides.gguf_file"
            )
            if validated_override_gguf != raw_overrides["gguf_file"]:
                effective_body = {
                    **effective_body,
                    "overrides": {**raw_overrides, "gguf_file": validated_override_gguf},
                }
        raw_model = body.get("model")
        if raw_model is not None:
            if not isinstance(raw_model, str):
                raise ActuatorRefusal(f"model {raw_model!r} is not a valid path or identifier")
            resolved_model = _validate_model_source(
                "train",
                "model",
                raw_model,
                gguf_file=validated_gguf_file or validated_override_gguf,
            )
            if resolved_model != raw_model or validated_gguf_file != raw_gguf_file:
                effective_body = {**effective_body, "model": resolved_model}
                if validated_gguf_file is not None:
                    effective_body["gguf_file"] = validated_gguf_file
        elif validated_gguf_file is not None and validated_gguf_file != raw_gguf_file:
            effective_body = {**effective_body, "gguf_file": validated_gguf_file}
        options += named.override_argv(effective_body.get("overrides") or {})
        options += _train_options(effective_body)
    elif kind in ("recipe", "pipeline") and body.get("gguf_file") is not None:
        validated_gguf_file = _validate_gguf_file_arg(body["gguf_file"], field="gguf_file")
        if validated_gguf_file != body["gguf_file"]:
            effective_body = {**effective_body, "gguf_file": validated_gguf_file}
    elif kind == "export" and body.get("base_gguf") is not None:
        resolved_base = _validate_local_gguf_file(body["base_gguf"], field="base_gguf")
        if resolved_base != body["base_gguf"]:
            effective_body = {**effective_body, "base_gguf": resolved_base}
    elif kind == "corpus-pull":
        provider_project = effective_body.get("provider_project")
        if isinstance(provider_project, str) and provider_project.strip():
            options.append(f"--project={provider_project.strip()}")
        raw_tags = effective_body.get("tag")
        if isinstance(raw_tags, list):
            for t in raw_tags:
                if isinstance(t, str) and t.strip():
                    options.append(f"--tag={t.strip()}")
        elif isinstance(raw_tags, str) and raw_tags.strip():
            options.append(f"--tag={raw_tags.strip()}")
        for body_key, cli_flag in (
            ("feedback", "--fb"),
            ("since", "--from"),
            ("until", "--to"),
        ):
            val = effective_body.get(body_key)
            if isinstance(val, str) and val.strip():
                options.append(f"{cli_flag}={val.strip()}")
    options += option_argv(kind, effective_body)
    if kind in ("corpus-build", "corpus-pull") and "--json" not in options:
        options.append("--json")
    return source, text, options


def is_frozen_harness_opt(body: dict[str, Any]) -> bool:
    """Whether a train request runs frozen-weight harness optimization (GEPA or SkillOpt without
    weight co-optimization), which needs no local PyTorch/TRL/MLX engine."""
    return body.get("harness_opt") in ("gepa", "skillopt") and body.get("coopt") in (None, "off")


def _steps_recipe_engine(body: dict[str, Any], text: str | None) -> tuple[bool, str | None] | None:
    """For a ``steps:`` pipeline recipe, inspect per-step engines and frozen CPU-only blocks.

    Returns ``None`` for single-stage / non-``steps:`` documents so the caller falls back to its
    default engine rule; ``(False, None)`` when all enabled steps are frozen CPU-only blocks
    (``readiness.frozen_pipeline``); ``(True, "mlx")`` when every active step targets MLX (including
    local Apple Silicon MLX ``harness_adapter`` steps); ``(True, "unsloth")`` or ``(True, "trl")``
    when an active step explicitly requests those engines; else ``(True, None)``."""
    raw_text = text
    if raw_text is None and body.get("source_path"):
        with suppress(OSError, UnicodeDecodeError):
            raw_text = Path(str(body["source_path"])).expanduser().read_text(encoding="utf-8")
    if not raw_text:
        return None
    import yaml

    from actuator.recipes.stages import is_local_mlx_harness_step
    from actuator.server.readiness import _FROZEN_STEPS, frozen_pipeline

    try:
        doc = yaml.safe_load(raw_text)
    except yaml.YAMLError:
        return None
    if not isinstance(doc, Mapping) or not isinstance(doc.get("steps"), list):
        return None
    if frozen_pipeline(doc):
        return False, None

    top_harness = doc.get("harness")
    engines: list[str | None] = []
    for step in doc["steps"]:
        if not isinstance(step, Mapping) or step.get("enabled") is False:
            continue
        step_kind = str(step.get("kind") or "").strip().lower()
        cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
        inputs = step.get("inputs") if isinstance(step.get("inputs"), Mapping) else {}
        is_frozen_step = (
            step_kind in _FROZEN_STEPS
            and not (step_kind == "harness_refine" and cfg.get("weights_frozen") is False)
            and "adapter" not in inputs
        )
        if is_frozen_step:
            continue
        if is_local_mlx_harness_step(step, top_harness=top_harness):
            engines.append("mlx")
            continue
        step_recipe = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
        training = (
            step_recipe.get("training")
            if isinstance(step_recipe.get("training"), Mapping)
            else {}
        )
        export_sec = (
            step_recipe.get("export")
            if isinstance(step_recipe.get("export"), Mapping)
            else {}
        )
        raw_eng = str(training.get("engine") or cfg.get("engine") or "").strip().lower()
        if not raw_eng and step_kind == "export":
            fmt = str(cfg.get("format") or export_sec.get("format") or "").strip().lower()
            if fmt == "mlx":
                raw_eng = "mlx"
        if raw_eng == "mlx":
            engines.append("mlx")
        elif raw_eng == "unsloth":
            engines.append("unsloth")
        elif raw_eng in ("trl", "actuator"):
            engines.append("trl")
        else:
            engines.append(None)

    if not engines:
        return False, None
    if all(e == "mlx" for e in engines):
        return True, "mlx"
    if "unsloth" in engines:
        return True, "unsloth"
    if "trl" in engines:
        return True, "trl"
    return True, None


def engine_needed(kind: str, body: dict[str, Any], text: str | None) -> tuple[bool, str | None]:
    """Whether a ``kind`` job needs the training engine, and which (``None``: the one the run's
    recipe or ``actuator train`` chooses): every run, and every command that loads a model with
    torch (eval, merge and refusal removal judge against the original; a conversion trains and
    checks the model it rebuilds; a filter and a
    transformers generation answer with the model; a validation with a model reads its
    tokenizer; an export converts, quantizes or merges it, ``merged`` included, which the app
    offers only for a LoRA adapter kept alone). Frozen-weight harness optimization (``harness_opt``
    without weight co-optimization, or a recipe file whose ``steps:`` change no weights), judging
    in an agent harness (an eval with ``harness``), an adapter's copy, a GGUF export of a whole
    model with a converter of the person's own (``converter``), a push, a split, an Ollama
    generation, and isolated ``llm-compressor`` / SpecForge transforms (``compress-rotate``,
    ``compress-prune``, ``compress-recover``, ``compress-draft-head``) do not require the base
    training engine."""
    if kind == "train":
        if is_frozen_harness_opt(body):
            return False, None
        typed = (body.get("overrides") or {}).get("training.engine")
        return True, body.get("engine") or (typed if isinstance(typed, str) else None)
    if kind == "recipe":
        steps_engine = _steps_recipe_engine(body, text)
        if steps_engine is not None:
            return steps_engine
    if kind in ("recipe", "pipeline", "resume", "search", "compress-search"):
        return True, None
    if kind == "eval" and str(body.get("harness") or "").strip():
        # Judging in an agent harness scores both models through a model server and task
        # containers (eval/cli._eval_harness): no model is loaded with torch here.
        return False, None
    if kind == "eval" and _judges_mlx(body):
        return True, "mlx"
    if kind in ("eval", "merge", "abliterate", "convert", "steer", "diff", "data-filter"):
        return True, "trl"
    if kind == "export":
        form = export_form(body)
        if form in ("adapter", "lora-gguf"):
            return False, None
        if form == "gguf" and body.get("converter") and not body.get("imatrix"):
            # A converter given runs as given, on a whole model: only an adapter kept alone,
            # merged first, and the importance matrix, read with the model's tokenizer, need it.
            from actuator.actuators.quantize import is_adapter

            return bool(body.get("artifact")) and is_adapter(str(body["artifact"])), "trl"
        return True, "mlx" if form == "mlx" else "trl"
    if kind == "data-validate":
        return body.get("model") is not None, "trl"
    if kind == "generate":
        backend = body.get("backend")
        if backend is None and text is None and body.get("source_path"):
            with suppress(OSError):
                text = Path(str(body["source_path"])).read_text(encoding="utf-8")
        if backend is None and text is not None:
            import yaml

            with suppress(yaml.YAMLError):
                spec = yaml.safe_load(text)
                backend = spec.get("backend") if isinstance(spec, dict) else None
        return backend == "transformers", "trl"
    return False, None


def _judges_mlx(body: dict[str, Any]) -> bool:
    """Whether an ``eval`` job is only a quantized verdict on an MLX model on an Apple Silicon
    Mac: mlx-lm runs both of its passes (``adapters/mlx/eval.judge_quantized_mlx``), so it needs
    the Mac engine and never torch. Any other judging in the same job loads the model with
    torch."""
    from actuator import engine

    named = body.get("eval")
    if (named if isinstance(named, list) else [named]) != ["quantized"]:
        return False
    if engine.machine() != "mps":
        return False
    runtime = body.get("runtime")
    if runtime not in (None, "auto"):
        return runtime == "mlx"
    artifact = body.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        return False
    from actuator.eval.quantized import detect_runtime

    try:
        return detect_runtime(artifact) == "mlx"
    except ActuatorRefusal:
        return False


def _refuse_agent_tasks_here(kind: str, body: dict[str, Any], text: str | None) -> None:
    """Refuse a job that runs agent tasks where Actuator cannot run their containers."""
    if kind == "eval":
        runs = bool(str(body.get("harness") or "").strip())
    elif kind == "train":
        from actuator.server.readiness import request_needs

        runs = request_needs(body) is not None
    elif kind == "recipe":
        raw_text = text
        if not raw_text and body.get("source_path"):
            with suppress(OSError, UnicodeDecodeError):
                raw_text = Path(str(body["source_path"])).expanduser().read_text(encoding="utf-8")
        if not raw_text:
            runs = False
        else:
            import yaml

            from actuator.recipes.stages import runs_agent_tasks

            try:
                doc = yaml.safe_load(raw_text)
            except yaml.YAMLError:
                return  # the run's own parse says what is wrong with it
            runs = isinstance(doc, dict) and runs_agent_tasks(doc)
    else:
        runs = False
    if not runs:
        return
    from actuator.harness.contracts import (
        DOCKER_UNAVAILABLE_CODE,
        container_runs_refusal,
        container_runtime_refusal,
    )
    from actuator.recipes.stages import AGENT_TASKS_PLATFORM_CODE

    platform_reason = container_runs_refusal()
    if platform_reason is not None:
        raise ActuatorRefusal(
            f"{platform_reason} Nothing was started.", code=AGENT_TASKS_PLATFORM_CODE
        )
    runtime_reason = container_runtime_refusal()
    if runtime_reason is not None:
        raise ActuatorRefusal(
            f"{runtime_reason} Nothing was started.", code=DOCKER_UNAVAILABLE_CODE
        )


def refuse_unequipped(kind: str, body: dict[str, Any], text: str | None) -> None:
    """Refuse, before any process starts, a job this computer cannot run for want of the
    training engine (``engine.refusal``), naming that add-on as the remedy; ``compress-rotate``,
    ``compress-prune``, ``compress-recover`` and ``vllm`` exports for want of the isolated
    ``vllm-export`` (``llm-compressor``) add-on; ``compress-draft-head`` for want of the isolated
    ``speculative`` add-on; a GGUF export for want of llama.cpp's tools where the export cannot
    fetch them itself because offline mode is on (``_gguf_tools.offline``; online, the export
    downloads them the first time, ``_gguf_tools.ensure_tools``), by ``quantize.tools_refusal``;
    adding a model to Ollama where Ollama is not installed (``quantize.refuse_without_ollama``),
    or under a name Ollama already has without ``ollama_replace: true``
    (``quantize.refuse_taken_ollama``); an MLX export of a model mlx-lm cannot load, a converted
    one among them (``quantize.mlx_ready``); and agent tasks (a harness train request, a recipe
    that runs them, judging in a harness) on a computer where Actuator does not run their
    containers (``harness.contracts.container_runs_refusal``), the refusal the command itself
    would make before any download."""
    from actuator import engine

    _refuse_agent_tasks_here(kind, body, text)
    if kind in ("compress-rotate", "compress-prune", "compress-recover"):
        what = (
            "Offline weight rotation"
            if kind == "compress-rotate"
            else (
                "MoE expert pruning"
                if kind == "compress-prune"
                else "EoRA quality recovery"
            )
        )
        refuse_missing_llmcompressor(what)
    elif kind == "compress-draft-head":
        refuse_missing_speculative("Speculative draft-head training")
    elif kind == "export" and export_form(body) == "vllm":
        refuse_missing_llmcompressor("vLLM quantization export")
    needed, which = engine_needed(kind, body, text)
    if needed:
        refused = engine.unavailable(which)
        if refused is not None:
            raise refused
    if kind == "abliterate" and str(body.get("engine") or "actuator").strip().lower() == "heretic":
        from actuator.doors import heretic
        from actuator.errors import installer_command

        program = heretic.program()
        if not program.is_file():
            raise ActuatorRefusal(
                f"actuator abliterate --engine heretic runs heretic, which is not installed "
                f"beside this Actuator (looked for {program}). Install Refusal Removal from "
                f"the app, or make an Actuator environment that has it with Actuator's installer "
                f"({installer_command('--with-heretic')}). Nothing was started.",
                code="addon_missing",
                facts={"addon": "heretic", "tool": "heretic", "path": str(program)},
                remedies=(
                    {"addon": "heretic"},
                    {"command": installer_command("--with-heretic")},
                ),
            )
    gguf = kind == "export" and export_form(body) == "gguf"
    dynamic_gguf = gguf and (
        body.get("target_vram") is not None or body.get("max_kld") is not None
    )
    if dynamic_gguf and body.get("quant"):
        flags = [
            flag
            for flag, key in (("--target-vram", "target_vram"), ("--max-kld", "max_kld"))
            if body.get(key) is not None
        ]
        raise ActuatorRefusal(
            f"quant cannot be combined with {' and '.join(flags)}: dynamic GGUF sizing chooses "
            f"the quantization profile automatically. Leave out quant, or leave out "
            f"{' and '.join(flags)}. Nothing was started.",
            code="compat_conflict",
            facts={"flags": ["--quant", *flags]},
        )
    if gguf and body.get("max_kld") is not None and body.get("no_judge") is True:
        raise ActuatorRefusal(
            "max_kld selects the smallest GGUF profile meeting a KLD threshold, which requires "
            "KLD judging and cannot be combined with no_judge. Leave out no_judge, or use "
            "target_vram / quant instead. Nothing was started.",
            code="compat_conflict",
            facts={"flags": ["--max-kld", "--no-judge"]},
        )
    if gguf and body.get("ollama"):
        from actuator.actuators.quantize import (
            GGUF_DEFAULT,
            ollama_names,
            refuse_taken_ollama,
            refuse_without_ollama,
        )

        refuse_without_ollama()
        # A name Ollama already has is replaced only when the request says so (ollama_replace);
        # the export asks again before it adds the model.
        if dynamic_gguf:
            types = [GGUF_DEFAULT]
        else:
            asked = body.get("quant") if isinstance(body.get("quant"), str) else GGUF_DEFAULT
            types = list(dict.fromkeys(t.strip().lower() for t in asked.split(",") if t.strip()))
            if not types:
                types = [GGUF_DEFAULT]
        refuse_taken_ollama(
            ollama_names(str(body["ollama"]), types),
            replace=body.get("ollama_replace") is True,
        )
    if gguf and not body.get("converter") and engine.tools_missing():
        from actuator.actuators import _gguf_tools
        from actuator.actuators.quantize import tools_refusal

        if _gguf_tools.offline():
            raise tools_refusal(
                f"Exporting a GGUF file (and adding it to Ollama) needs llama.cpp's converter "
                f"and llama-quantize, which are not on this computer (looked in "
                f"{engine.tools_dir()})."
            )
    if dynamic_gguf and body.get("converter"):
        from actuator.actuators import _gguf_tools
        from actuator.actuators.quantize import GGUF_DEFAULT, gguf_tools

        if _gguf_tools.offline():
            gguf_tools([GGUF_DEFAULT], converter=str(body["converter"]), verbose=False)
    if kind == "export" and export_form(body) == "mlx" and isinstance(body.get("artifact"), str):
        # An MLX export's own checks, which need none of the weights (`quantize.mlx_ready`, the
        # first thing `actuator export --mlx` does), here before any process starts: a model mlx-lm
        # cannot load is refused with the command line's own reason, a converted one among them
        # (`actuator convert` makes a kind mlx-lm has no model for).
        from actuator.actuators.quantize import mlx_ready

        mlx_ready(body["artifact"], export_anyway=bool(body.get("export_anyway")))


_CONVERT_CHECK_WORDS = {
    "chat": "the chat check",
    "long_context": "the long-text check",
    "verdict": "the comparison with the original",
}


def _convert_folder_for(artifact: Path) -> Path | None:
    """The conversion folder holding ``artifact`` (``DIR/model`` or ``DIR`` itself), where either
    ``convert_manifest.json`` or ``gates.json`` sits beside or in it; ``None`` otherwise."""
    resolved = artifact.expanduser().resolve(strict=False)
    for candidate in (resolved.parent, resolved):
        if (candidate / "convert_manifest.json").is_file() or (candidate / "gates.json").is_file():
            return candidate
    return None


def _convert_export_refusal(
    kind: str,
    outcome: str | None,
    blocked_by: list[str] | None,
    *,
    job_id: str | None = None,
) -> ActuatorRefusal:
    """Unconditional refusal for exporting or pushing a conversion whose checks did not all pass
    or whose verdict record does not verify."""
    verb = (
        "exported"
        if kind == "export"
        else ("uploaded" if kind == "push" else "compressed or exported")
    )
    subject = f"Conversion job {job_id}" if job_id else "This conversion"
    if outcome == "unverified":
        return ActuatorRefusal(
            f"{subject}'s record does not verify: files it rests on changed after the run wrote "
            f"them, so its model cannot be {verb}. Nothing was started."
        )
    if outcome == "blocked" and blocked_by:
        which = [_CONVERT_CHECK_WORDS.get(name, name) for name in blocked_by]
        named = (
            ", ".join(which[:-1]) + " and " + which[-1] if len(which) > 2 else " and ".join(which)
        )
        return ActuatorRefusal(
            f"{subject} was held back by {named}, so its model cannot be {verb}. "
            "Nothing was started."
        )
    return ActuatorRefusal(
        f"{subject}'s checks have not all passed, so its model cannot be {verb}. "
        "Nothing was started."
    )


@dataclass
class Job:
    id: str
    kind: str
    report: str
    source: str
    command: list[str]
    created_at: str
    status: str = "queued"
    exit_code: int | None = None
    cancelled: bool = False
    started_at: str | None = None
    finished_at: str | None = None
    lost: bool = False
    stop_requested: bool = False
    project: str | None = None
    again_from: str | None = None
    request: dict[str, Any] | None = None
    run_number: int | None = None
    process: subprocess.Popen | None = field(default=None, repr=False)
    future: Future | None = field(default=None, repr=False)
    stopping: bool = field(default=False, repr=False)
    pid: int | None = field(default=None, repr=False)
    started: str | None = field(default=None, repr=False)
    tasks: str | None = field(default=None, repr=False)
    exit_file: str | None = field(default=None, repr=False)
    boot: str | None = field(default=None, repr=False)
    unended: bool = field(default=False, repr=False)
    """A process of the job still ran after this server ended its process group."""
    late_stop_noted: bool = field(default=False, repr=False)
    """Stop and Keep after training ended was already recorded in this job's log."""
    ephemeral_credentials: dict[str, Any] | None = field(default=None, repr=False)
    """In-memory one-shot credentials for ``corpus-pull``; never persisted to ``job.json`` or SSE."""

    def summary(self) -> dict[str, Any]:
        summary = {key: getattr(self, key) for key in SUMMARY_KEYS}
        for key, unset in OPTIONAL_KEYS.items():
            value = getattr(self, key)
            if value != unset:
                summary[key] = value
        if self.stopping and self.status != "finished":  # a cancel accepted, its process ending
            summary["cancel_requested"] = True
        if self.status == "running" and self.kind in KEEPS:
            with suppress(Exception):
                from actuator.cli.launch import trains_to_end

                if trains_to_end(self.report):
                    summary["trains_to_end"] = True
        return summary


SAMPLE_PROJECT = "Sample"
"""The project a run from a built-in example is filed under when none is named."""
_EXPORT_FOLDERS = frozenset({"export-native", "export-adapter"})


def _eval_project(req: dict[str, Any]) -> str | None:
    """Derive a readable project name for an ``eval`` job from its test data, pack, or eval name
    instead of falling through to the model's export folder name (``export-native``)."""
    data = req.get("data")
    if isinstance(data, str) and data.strip():
        given = data.strip()
        if given.startswith(train.EXAMPLE):
            return SAMPLE_PROJECT
        stem = Path(given.split("@")[0]).stem
        if stem and stem != "source":
            return stem[:PROJECT_LIMIT]
    for key in ("pack", "eval"):
        raw = req.get(key)
        items = raw if isinstance(raw, list) else [raw] if isinstance(raw, str) else []
        names = [str(item).strip() for item in items if isinstance(item, str) and item.strip()]
        if names:
            return ", ".join(names)[:PROJECT_LIMIT]
    return None


def _derive_project(job: Job) -> str:
    """Stable project name for a job when no explicit project was set."""
    if job.project:
        return job.project
    req = job.request or {}
    if isinstance(req.get("project"), str) and req["project"].strip():
        return re.sub(r"\s+", " ", req["project"]).strip()[:PROJECT_LIMIT]
    if job.kind == "eval":
        tested = _eval_project(req)
        if tested:
            return tested
    if job.kind == "convert" and isinstance(job.source, str) and job.source.strip():
        # The model's own name (Qwen/Qwen3-0.6B is Qwen3-0.6B): a stem would cut its size off.
        return (
            Path(job.source.split("@")[0].rstrip("/\\")).name[:PROJECT_LIMIT] or "Default Project"
        )
    name = req.get("source_name") or req.get("source_hub") or req.get("source_path")
    for given in (name, job.source):
        if not isinstance(given, str) or not given.strip():
            continue
        if given.startswith(train.EXAMPLE):  # a built-in example, which carries no title
            return SAMPLE_PROJECT
        stem = Path(given.split("@")[0]).stem
        if stem and stem != "source" and not (job.kind == "eval" and stem in _EXPORT_FOLDERS):
            return stem[:PROJECT_LIMIT]
    return "Default Project"


_PS_ENV = {"LC_ALL": "C", "TZ": "UTC"}
"""``ps``'s environment beside this process's: its times in UTC and its words in the C locale, so
what it prints of a process never changes with the time zone or language it runs under."""


def _ps(*arguments: str) -> str | None:
    """``ps``'s output for ``arguments`` (:data:`_PS_ENV`), or ``None`` where it failed."""
    try:
        done = subprocess.run(
            ["ps", *arguments],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
            env={**os.environ, **_PS_ENV},
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return done.stdout if done.returncode == 0 else None


def _boot_id() -> str:
    """Linux: this boot's id (``/proc/sys/kernel/random/boot_id``, ``random(4)``), new at every
    boot; empty elsewhere and where it cannot be read."""
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _started(pid: int) -> str | None:
    """When process ``pid`` started, as this system records it, or ``None`` where no such process
    is running (a zombie, waiting to be reaped, is not running): with the id, the process's
    identity, since an id is reused once its process has gone. Linux: the start time in clock
    ticks after boot (``/proc/<pid>/stat``, field 22, ``proc(5)``), which start again at every
    boot, so the boot is recorded beside it (:func:`_boot_id`); Windows: the creation time
    (``GetProcessTimes``), while ``GetExitCodeProcess`` says it is still active; elsewhere (macOS)
    the words after ``ps -o stat=,lstart= -p PID``'s state, joined by single spaces, ``ps`` run
    with ``LC_ALL=C`` and ``TZ=UTC`` (:data:`_PS_ENV`), so the value never changes with the time
    zone or language the server runs under."""
    if pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        try:
            line = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        fields = line.rpartition(")")[2].split()  # the name, in parentheses, may hold spaces
        if len(fields) < 20 or fields[0] in ("Z", "X"):
            return None
        return fields[19]
    if os.name == "nt":
        return _started_windows(pid)
    words = (_ps("-o", "stat=,lstart=", "-p", str(pid)) or "").split()
    if len(words) < 2 or words[0].startswith("Z"):
        return None
    return " ".join(words[1:])


def _command_argv(pid: int) -> list[str] | None:
    """Process ``pid``'s exact argument vector on Linux (``/proc/<pid>/cmdline``), or ``None``
    elsewhere or when unreadable."""
    if pid <= 0 or not sys.platform.startswith("linux"):
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    parts = [os.fsdecode(part) for part in raw.split(b"\0") if part]
    return parts or None


def _command_line(pid: int) -> str | None:
    """Process ``pid``'s command line, its arguments joined by spaces, or ``None`` where it cannot
    be read. Linux: ``/proc/<pid>/cmdline``; Windows: ``Win32_Process.CommandLine``; elsewhere
    (macOS) ``ps -ww -o command=`` (:data:`_PS_ENV`)."""
    if pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        argv = _command_argv(pid)
        return " ".join(argv) if argv else None
    if os.name == "nt":
        try:
            done = subprocess.run(
                [
                    "powershell",
                    "-NoProfile",
                    "-NonInteractive",
                    "-Command",
                    (
                        "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false); "
                        f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}').CommandLine"
                    ),
                ],
                capture_output=True,
                text=True,
                encoding="utf-8",
                errors="replace",
                timeout=60,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        except (OSError, subprocess.SubprocessError):
            return None
        return (done.stdout.strip() or None) if done.returncode == 0 else None
    found = _ps("-ww", "-o", "command=", "-p", str(pid))
    return (found.strip() or None) if found is not None else None


def _runner_line(line: str, job_id: str, exit_file: str | Path | None = None) -> bool:
    """Whether command line ``line`` is the runner of job ``job_id`` (``JobStore._run``): exact
    ``<python> -m actuator.server.runner <exit_file> [...]``, matching ``<job_id>/exit_code``
    (or ``<job_id>\\exit_code``) and, when given, the exact ``exit_file`` path (including macOS
    ``ps`` C-locale escaped forms for non-ASCII folders)."""
    return is_runner_line(line, job_id, exit_file)


def _is_runner(pid: int, job_id: str, exit_file: str | Path | None = None) -> bool:
    """Whether process ``pid`` is the runner of job ``job_id`` (:func:`is_runner_argv` on Linux,
    :func:`_runner_line` elsewhere)."""
    argv = _command_argv(pid)
    if argv is not None:
        return is_runner_argv(argv, job_id, exit_file)
    line = _command_line(pid)
    return line is not None and _runner_line(line, job_id, exit_file)


def _command_of(line: str, job_id: str) -> bool:
    """Whether command line ``line`` runs job ``job_id``'s own command (``JobStore.create``):
    exact ``<python> -m actuator.cli ...`` carrying the job's id at a path boundary."""
    return is_cli_line(line, job_id)


def _left_group(pgid: int, job_id: str) -> bool:
    """Whether job ``job_id``'s runner, which led process group ``pgid``, has gone while the job's
    command still runs in that group (POSIX): no process holds the id ``pgid`` (an id is never
    given again while a process group it names lives, so one that holds it means the group has
    ended), and a process of the group runs the job's command (:func:`_command_of`)."""
    if os.name != "posix" or _started(pgid) is not None:
        return False
    if sys.platform.startswith("linux"):
        return any(is_cli_argv(argv, job_id) for argv in _group_argvs(pgid))
    return any(_command_of(line, job_id) for line in _group_commands(pgid))


def _started_windows(pid: int) -> str | None:
    import ctypes
    from ctypes import wintypes

    kernel = ctypes.WinDLL("kernel32", use_last_error=True)  # type: ignore[attr-defined]
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
            return None  # 259: STILL_ACTIVE
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _started_as_before(pid: int) -> str | None:
    """macOS: ``pid``'s start time as servers before :data:`_PS_ENV` recorded it (``ps``'s
    ``lstart`` in the server's own time zone and language), so a run recorded by one and still
    running when the server is updated is still known; ``None`` elsewhere, where the recorded
    value did not change."""
    if sys.platform.startswith("linux") or os.name == "nt" or pid <= 0:
        return None
    try:
        done = subprocess.run(
            ["ps", "-o", "stat=,lstart=", "-p", str(pid)],
            capture_output=True,
            text=True,
            errors="replace",
            timeout=30,
            check=False,
        )
    except (OSError, subprocess.SubprocessError):
        return None
    words = done.stdout.split()
    if done.returncode != 0 or len(words) < 2 or words[0].startswith("Z"):
        return None
    return " ".join(words[1:])


def _running(job: Job) -> bool:
    """Whether ``job``'s recorded process is running: the same id, started at the same time (as
    :func:`_started` reads it, or as a server before it did, :func:`_started_as_before`) and, where
    the boot was recorded (Linux), in this boot."""
    if job.pid is None or job.started is None or (job.boot and job.boot != _boot_id()):
        return False
    now = _started(job.pid)
    return now is not None and (now == job.started or _started_as_before(job.pid) == job.started)


def _ours(job: Job) -> bool:
    """Whether ``job``'s recorded process is running and is this job's runner
    (:func:`_running`, :func:`_is_runner`): the only process the server takes up as a job, or
    signals, that it did not start itself."""
    return _running(job) and job.pid is not None and _is_runner(job.pid, job.id, job.exit_file)


def _grace() -> float:
    try:
        from actuator.cli.launch import STOP_GRACE
    except Exception:  # noqa: BLE001
        return 10.0
    return float(STOP_GRACE)


def _group_alive(pgid: int) -> bool:
    """Whether process group ``pgid`` still has a process this server may signal (POSIX)."""
    if os.name != "posix" or pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _group_argvs(pgid: int) -> list[list[str]]:
    """Linux: exact argument vectors of non-zombie processes in group ``pgid``."""
    if not sys.platform.startswith("linux"):
        return []
    found: list[list[str]] = []
    for entry in Path("/proc").iterdir():
        if not entry.name.isdigit():
            continue
        try:
            fields = (entry / "stat").read_text(errors="replace").rpartition(")")[2].split()
        except OSError:
            continue
        if len(fields) > 2 and fields[0] not in ("Z", "X") and fields[2] == str(pgid):
            argv = _command_argv(int(entry.name))
            if argv is not None:
                found.append(argv)
    return found


def _group_commands(pgid: int) -> list[str]:
    """The command lines of the processes in group ``pgid`` (POSIX; zombies left out). Linux:
    ``/proc/<pid>/stat``'s group (field 5) and ``cmdline``; elsewhere ``ps -A -ww -o
    pgid=,command=`` (:data:`_PS_ENV`)."""
    if os.name != "posix":
        return []
    if sys.platform.startswith("linux"):
        return [" ".join(argv) for argv in _group_argvs(pgid)]
    listed = _ps("-A", "-ww", "-o", "pgid=,command=") or ""
    rows = (line.strip().partition(" ") for line in listed.splitlines())
    return [rest.strip() for group, _, rest in rows if group == str(pgid)]


def _end_group(pgid: int, *, terminate: bool = True) -> bool:
    """End what is left of process group ``pgid`` (POSIX): SIGTERM (``terminate``; ``False``
    where the kernel has already sent the command SIGTERM, ``server/runner.py``, so it is not
    stopped twice while it stops what it started), a grace (``launch.STOP_GRACE``) for it to end,
    then SIGKILL. ``True`` where anything was left; ``False`` at once where nothing was."""
    if not _group_alive(pgid):
        return False
    if terminate:
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + _grace()
    while time.monotonic() < deadline and _group_alive(pgid):
        time.sleep(0.05)
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    return True


def _gone_after_kill(pgid: int) -> bool:
    """Whether process group ``pgid`` has no process left (POSIX), waiting up to
    :data:`KILL_WAIT` for it once it has been sent SIGKILL (:func:`_end_group`)."""
    deadline = time.monotonic() + KILL_WAIT
    while _group_alive(pgid):
        if time.monotonic() > deadline:
            return False
        time.sleep(0.05)
    return True


def _signal_name(number: int) -> str:
    try:
        return signal.Signals(number).name
    except ValueError:
        return f"signal {number}"


_YAML_SPEC_KINDS = ("merge", "recipe", "pipeline", "generate", "search", "corpus-build")
_YAML_SCAN_MAX_BYTES = 10 * 1024 * 1024
_NON_PATH_REQUEST_KEYS = frozenset(
    {"again_from", "project", "provider_project", "kind", "source_name", "source_text", "spec_yaml"}
)


def _collect_strings(value: Any, out: list[str]) -> None:
    """Recursively collect every non-empty string inside nested dicts, lists, and tuples."""
    if isinstance(value, str):
        if value:
            out.append(value)
    elif isinstance(value, dict):
        for item in value.values():
            _collect_strings(item, out)
    elif isinstance(value, (list, tuple)):
        for item in value:
            _collect_strings(item, out)


def _candidate_paths(raw: str, *, base: Path | None = None) -> list[Path]:
    """Resolve candidate local filesystem paths represented by ``raw`` (handling ``~``, ``..``,
    symlinks, comma-separated path lists such as ``a.gguf,b.gguf``, ``path:weight`` and
    ``path@rev`` annotations, and optional YAML-relative ``base``)."""
    if not raw or "\x00" in raw or "\n" in raw or "\r" in raw or len(raw) > 4096:
        return []
    tokens = [raw]
    if "," in raw:
        for part in raw.split(","):
            stripped = part.strip()
            if stripped and stripped not in tokens:
                tokens.append(stripped)
    variants: list[str] = []
    for tok in tokens:
        if tok not in variants:
            variants.append(tok)
        if ":" in tok:
            stem, _, _tail = tok.rpartition(":")
            if len(stem) > 1 and stem not in variants:
                variants.append(stem)
        if "@" in tok:
            stem = tok.split("@", 1)[0]
            if stem and stem not in variants:
                variants.append(stem)
    resolved: list[Path] = []
    for item in variants:
        try:
            expanded = Path(item).expanduser()
            if expanded.is_absolute():
                path = expanded.resolve(strict=False)
            elif base is not None:
                path = (base / expanded).resolve(strict=False)
            else:
                continue
        except (OSError, ValueError, RuntimeError):
            continue
        if path not in resolved:
            resolved.append(path)
    return resolved


def _path_in_dirs(raw: str, going_dirs: list[Path], *, base: Path | None = None) -> bool:
    """Whether ``raw`` resolves inside any resolved directory in ``going_dirs``."""
    return any(
        candidate.is_relative_to(folder)
        for candidate in _candidate_paths(raw, base=base)
        for folder in going_dirs
    )


def _is_trim_vocab_enabled(value: Any) -> bool:
    """Whether a ``trim_vocab`` field requests vocabulary trimming."""
    if value is None or value is False:
        return False
    if isinstance(value, str):
        return bool(value.strip())
    return True


def _parse_recipe_doc(raw: str, *, suffix: str = "") -> Any:
    """Parse a YAML or TOML recipe/search document without raising on syntax errors."""
    import tomllib

    import yaml

    if suffix.lower() == ".toml":
        with suppress(tomllib.TOMLDecodeError):
            return tomllib.loads(raw)
        return None
    with suppress(yaml.YAMLError):
        return yaml.safe_load(raw)
    with suppress(tomllib.TOMLDecodeError):
        return tomllib.loads(raw)
    return None


def _doc_requests_vocab_trim(doc: Any) -> bool:
    """Whether a parsed recipe, pipeline (``stages:`` or ``steps:``), or receipt mapping sets
    ``trim_vocab``."""
    if not isinstance(doc, Mapping):
        return False
    export_section = doc.get("export")
    if isinstance(export_section, Mapping) and _is_trim_vocab_enabled(
        export_section.get("trim_vocab")
    ):
        return True
    stages = doc.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, Mapping):
                continue
            if _is_trim_vocab_enabled(stage.get("trim_vocab")):
                return True
            for nested_key in ("config", "params"):
                nested = stage.get(nested_key)
                if isinstance(nested, Mapping) and _is_trim_vocab_enabled(nested.get("trim_vocab")):
                    return True
    steps = doc.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, Mapping) or step.get("enabled") is False:
                continue
            if _is_trim_vocab_enabled(step.get("trim_vocab")):
                return True
            for nested_key in ("config", "params"):
                nested = step.get(nested_key)
                if isinstance(nested, Mapping) and _is_trim_vocab_enabled(nested.get("trim_vocab")):
                    return True
            step_recipe = step.get("recipe")
            if isinstance(step_recipe, Mapping) and _doc_requests_vocab_trim(step_recipe):
                return True
    return False


def _yaml_file_requests_vocab_trim(path: Path) -> bool:
    """Whether a YAML or TOML recipe file on disk sets ``export.trim_vocab``."""
    with suppress(OSError, UnicodeDecodeError):
        raw = path.read_text(encoding="utf-8")
        return _doc_requests_vocab_trim(_parse_recipe_doc(raw, suffix=path.suffix))
    return False


def _enforce_vocab_trim_allowed() -> None:
    """Raise ``vocab_trim_locked`` when Studio vocabulary trimming is locked."""
    from actuator.server import settings

    if not settings.vocab_trim_allowed():
        raise ActuatorRefusal(
            settings.VOCAB_TRIM_LOCKED_REASON,
            code="vocab_trim_locked",
        )


def _scan_yaml_strings(yaml_path: Path) -> list[str] | None:
    """Read and extract all strings from YAML file ``yaml_path``, returning ``None`` if the file
    is missing, non-regular, oversized, unreadable, or unparseable."""
    import yaml

    try:
        st = yaml_path.stat()
        if not stat.S_ISREG(st.st_mode) or st.st_size > _YAML_SCAN_MAX_BYTES:
            return None
        docs = list(yaml.safe_load_all(yaml_path.read_text(encoding="utf-8")))
    except (OSError, UnicodeDecodeError, yaml.YAMLError):
        return None
    found: list[str] = []
    for doc in docs:
        if doc is not None:
            _collect_strings(doc, found)
    return found


def _recipe_doc(source: str | None, text: str | None) -> dict[str, Any] | None:
    """A pipeline's or recipe's file as a mapping (``text``, else the file at ``source``: TOML by
    its suffix, else YAML); ``None`` where it cannot be read or is not a mapping."""
    raw_text = text
    if raw_text is None and source is not None:
        with suppress(OSError, UnicodeDecodeError):
            raw_text = Path(source).read_text(encoding="utf-8")
    if not raw_text:
        return None
    doc: Any = None
    if text is None and source is not None and Path(source).suffix.lower() == ".toml":
        import tomllib

        try:
            doc = tomllib.loads(raw_text)
        except tomllib.TOMLDecodeError:
            return None
    else:
        import yaml

        try:
            doc = yaml.safe_load(raw_text)
        except yaml.YAMLError:
            return None
    return doc if isinstance(doc, dict) else None


def _pipeline_needs_llmcompressor(source: str | None, text: str | None) -> bool:
    """Whether a pipeline runs a stage that needs llm-compressor (the ``vllm-export`` add-on):
    ``rotate``, ``prune``, ``recover``, or an ``export`` stage targeting ``vllm``."""
    doc = _recipe_doc(source, text)
    stages = doc.get("stages") if doc is not None else None
    if not isinstance(stages, list):
        return False
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_kind = str(stage.get("kind") or "").strip().lower()
        if stage_kind in ("rotate", "prune", "recover"):
            return True
        if stage_kind == "export" and str(stage.get("runtime") or "").strip().lower() == "vllm":
            return True
    return False


def _pipeline_needs_speculative(source: str | None, text: str | None) -> bool:
    """Whether a pipeline runs a ``draft_head`` stage requiring the isolated ``speculative``
    (SpecForge) add-on."""
    doc = _recipe_doc(source, text)
    stages = doc.get("stages") if doc is not None else None
    if not isinstance(stages, list):
        return False
    return any(
        isinstance(stage, dict) and str(stage.get("kind") or "").strip().lower() == "draft_head"
        for stage in stages
    )


def refuse_missing_speculative(what: str) -> None:
    """Refuse, before any process starts, a job that runs SpecForge in its own isolated Linux CUDA
    environment beside Actuator (the ``speculative`` add-on) when that environment is unavailable
    or not installed."""
    from actuator.server.addons import ADDONS_BY_NAME, ready_beside, speculative_python

    spec = ADDONS_BY_NAME["speculative"]
    if spec.unavailable is not None:
        reason = spec.unavailable()
        if reason is not None:
            raise ActuatorRefusal(
                f"{what} runs SpecForge, which is unavailable here: {reason} Nothing was started.",
                code="addon_unavailable",
                facts={"addon": "speculative", "tool": "specforge"},
            )
    python = speculative_python()
    if ready_beside(spec):
        return
    raise ActuatorRefusal(
        f"{what} runs SpecForge in its own isolated environment beside Actuator, which is not "
        f"installed (looked for {python}). Install Speculative Draft Head (SpecForge) from the "
        f"app before starting. Nothing was started.",
        code="addon_missing",
        facts={"addon": "speculative", "tool": "specforge", "path": str(python)},
        remedies=({"addon": "speculative"},),
    )


def refuse_missing_llmcompressor(what: str) -> None:
    """Refuse, before any process starts, a job that runs llm-compressor in its own environment
    beside Actuator (the ``vllm-export`` add-on) when that environment is not ready."""
    from actuator.adapters import llmcompressor
    from actuator.errors import installer_command
    from actuator.server.addons import ADDONS_BY_NAME, ready_beside

    python = llmcompressor.python()
    if ready_beside(ADDONS_BY_NAME["vllm-export"]):
        return
    raise ActuatorRefusal(
        f"{what} runs llm-compressor in its own environment beside Actuator, which is not "
        f"installed (looked for {python}). Install vLLM Quantization from the app, or "
        f"make an Actuator environment that has it with Actuator's installer "
        f"({installer_command('--with-llmcompressor')}). Nothing was started.",
        code="addon_missing",
        facts={"addon": "vllm-export", "tool": "llm-compressor", "path": str(python)},
        remedies=(
            {"addon": "vllm-export"},
            {"command": installer_command("--with-llmcompressor")},
        ),
    )


def _pipeline_checks_vllm(source: str | None, text: str | None) -> bool:
    """Whether a pipeline compares a copy made for vLLM with its full model: an ``eval`` stage
    whose runtime, its own or (``auto``) the one the last ``export`` before it made, is ``vllm``.
    Post-export ``recover`` and ``draft_head`` stages preserve that runtime; any other stage makes
    a full-size model again, which an ``eval`` after it judges as such."""
    doc = _recipe_doc(source, text)
    stages = doc.get("stages") if doc is not None else None
    if not isinstance(stages, list):
        return False
    made: str | None = None
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_kind = str(stage.get("kind") or "").strip().lower()
        runtime = str(stage.get("runtime") or "auto").strip().lower()
        if stage_kind == "export":
            made = runtime
        elif stage_kind in ("recover", "draft_head"):
            continue
        elif stage_kind == "eval":
            if (made if runtime == "auto" else runtime) == "vllm":
                return True
        else:
            made = None
    return False


def _pipeline_vllm_needs_fp8_kv(source: str | None, text: str | None) -> bool:
    """Whether a pipeline's vLLM ``eval`` stage checks FP8 KV cache, which needs vLLM itself
    (not only ``compressed_tensors``)."""
    doc = _recipe_doc(source, text)
    stages = doc.get("stages") if doc is not None else None
    if not isinstance(stages, list):
        return False
    made: str | None = None
    made_kv: str | None = None
    for stage in stages:
        if not isinstance(stage, dict):
            continue
        stage_kind = str(stage.get("kind") or "").strip().lower()
        runtime = str(stage.get("runtime") or "auto").strip().lower()
        kv = str(stage.get("kv_quant") or "").strip().lower() or None
        if stage_kind == "export":
            made = runtime
            made_kv = kv
        elif stage_kind in ("recover", "draft_head"):
            continue
        elif stage_kind == "eval":
            if (made if runtime == "auto" else runtime) == "vllm":
                effective_kv = kv if kv is not None else made_kv
                if effective_kv == "fp8":
                    return True
        else:
            made = None
            made_kv = None
    return False


def _eval_checks_vllm(body: dict[str, Any]) -> bool:
    """Whether an ``eval`` job compares a copy made for vLLM with its full model: a
    ``quantized``, ``long-context``, or ``agent-env`` comparison whose runtime, named or read from
    the copy, is ``vllm``."""
    named = body.get("eval")
    raw_items = named if isinstance(named, (list, tuple)) else ([named] if named is not None else [])
    specs = {
        part.strip().lower()
        for item in raw_items
        if isinstance(item, str)
        for part in item.split(",")
        if part.strip()
    }
    if not (specs & {"quantized", "long-context", "agent-env"}):
        return False
    runtime = body.get("runtime")
    if runtime not in (None, "auto"):
        return runtime == "vllm"
    artifact = body.get("artifact")
    if not isinstance(artifact, str) or not artifact:
        return False
    from actuator.eval.quantized import detect_runtime

    try:
        return detect_runtime(artifact) == "vllm"
    except ActuatorRefusal:
        return False


def refuse_unchecked_vllm(*, require_vllm: bool = False) -> None:
    """Refuse, before any process starts, a job that compares a copy made for vLLM with its full
    model where neither vLLM nor the compressed-tensors package it brings is installed (or, when
    ``require_vllm`` is True for ``kv_quant == "fp8"``, where vLLM itself is not installed): the
    comparison (``eval/quantized``) needs it, and would otherwise fail only after the copy is
    made. The remedy is the ``vllm`` add-on, which installs Actuator's ``vllm`` extra."""
    import platform

    from actuator.errors import install_command

    needed = ("vllm",) if require_vllm else ("vllm", "compressed_tensors")
    if any(importlib.util.find_spec(name) is not None for name in needed):
        return
    remedies: tuple[dict[str, str], ...] = ({"command": install_command("vllm")},)
    if platform.system() == "Linux":
        remedies = ({"addon": "vllm"}, *remedies)
    raise ActuatorRefusal(
        "Checking a copy made for a vLLM server runs it in vLLM, which is not installed here: "
        f"install vLLM from the app's Add-ons, or {install_command('vllm')}. Nothing was "
        "started.",
        code="addon_missing",
        facts={"addon": "vllm", "missing": ["vllm"]},
        remedies=remedies,
    )


def _abliterate_requires_expert_unlock(body: dict[str, Any]) -> bool:
    """Return True when an ``abliterate`` job requires Settings -> For Experts unlock.

    ``mode="refusal"``, ``mode="topic"``, and ``engine="heretic"`` require ``allow_abliteration``;
    ``mode="overrefusal"`` ("De-Preachify") with ``engine="actuator"`` is allowed by default.
    """
    engine = str(body.get("engine") or "actuator").strip().lower()
    mode = str(body.get("mode") or "refusal").strip().lower()
    if engine == "heretic":
        return True
    return mode != "overrefusal"


def _pipeline_uses_abliteration(source: str | None, text: str | None) -> bool:
    """Return True if a pipeline (``stages:`` or ``steps:``) or recipe declares locked refusal/topic
    surgery or ``abliterate``.

    Over-refusal calibration (``surgery(method=actuator, mode=overrefusal)``) is allowed by default
    without requiring Settings -> For Experts.
    """
    doc = _recipe_doc(source, text)
    if doc is None:
        return False
    stages = doc.get("stages")
    if isinstance(stages, list):
        for stage in stages:
            if not isinstance(stage, dict):
                continue
            stage_kind = str(stage.get("kind") or "").strip().lower()
            if stage_kind == "surgery":
                s_method = str(stage.get("method") or "actuator").strip().lower()
                s_params = stage.get("params") if isinstance(stage.get("params"), dict) else {}
                s_mode = str(stage.get("mode") or s_params.get("mode") or "refusal").strip().lower()
                if s_method == "heretic" or s_mode != "overrefusal":
                    return True
            if stage_kind == "train" and str(stage.get("method") or "").strip().lower() == "abliterate":
                return True
    steps = doc.get("steps")
    if isinstance(steps, list):
        for step in steps:
            if not isinstance(step, Mapping) or step.get("enabled") is False:
                continue
            step_kind = str(step.get("kind") or "").strip().lower()
            if step_kind == "abliterate":
                return True
            step_cfg = step.get("config") if isinstance(step.get("config"), Mapping) else {}
            if str(step_cfg.get("method") or "").strip().lower() == "abliterate":
                return True
            step_recipe = step.get("recipe") if isinstance(step.get("recipe"), Mapping) else {}
            step_transform = (
                step_recipe.get("transform")
                if isinstance(step_recipe.get("transform"), Mapping)
                else {}
            )
            if (
                str(step_transform.get("kind") or "").strip().lower() == "abliterate"
                or str(step_transform.get("method") or "").strip().lower() == "abliterate"
            ):
                return True
    transform = doc.get("transform")
    return isinstance(transform, dict) and (
        str(transform.get("method") or "").strip().lower() == "abliterate"
        or str(transform.get("kind") or "").strip().lower() == "abliterate"
    )


def _pipeline_kept_model(report: Path) -> tuple[Path, bool] | None:
    """The model a completed ``pipeline`` job kept (``summary.pipeline_model``, the one rule)."""
    from actuator.server.summary import pipeline_model

    return pipeline_model(report)


def _origin(job: Job, jobs: dict[str, Job], reports: list[tuple[str, Path]]) -> str | None:
    """The id of the job that ``job``, an export, a push or a judging (:data:`BY_JOB`), was made
    from: the one its request named by ``job``, else the one whose report folder holds the model
    it took (its ``source``; the app's exports name the model itself, not the job), the innermost
    where report folders nest (``reports``: each job's absolute report folder). ``None`` for any
    other job, and where no listed job is its origin."""
    if job.kind not in BY_JOB:
        return None
    named = (job.request or {}).get("job")
    if isinstance(named, str) and named in jobs:
        return named
    if not isinstance(job.source, str) or not Path(job.source).is_absolute():
        return None
    source = Path(job.source)
    held = [
        (len(report.parts), ident)
        for ident, report in reports
        if ident != job.id and source.is_relative_to(report)
    ]
    return max(held)[1] if held else None


def _stop(job: Job) -> None:
    """End a job's whole process tree. On POSIX its process group (the runner leads it, and the
    command and everything it starts share it): SIGTERM, a grace (``launch.STOP_GRACE``) for the
    command to stop what it started, then SIGKILL (:func:`_end_group`). On Windows, which has no
    such signal for a tree, ``taskkill /T /F`` ends the runner and every process under it at once.
    A job taken up from the server that started it is signalled only while its recorded process
    is still the one running and is this job's runner (:func:`_ours`), or, where that runner has
    gone, while its process group still runs the job's command (:func:`_left_group`, POSIX)."""
    if job.process is not None:
        pid = job.process.pid
    elif _ours(job):
        assert job.pid is not None
        pid = job.pid
    elif (
        job.pid is not None
        and (not job.boot or job.boot == _boot_id())
        and _left_group(job.pid, job.id)
    ):
        pid = job.pid
    else:
        return
    if os.name == "posix":
        _end_group(pid)
    else:
        with suppress(OSError, subprocess.SubprocessError):
            subprocess.run(
                ["taskkill", "/PID", str(pid), "/T", "/F"],
                capture_output=True,
                timeout=60,
                check=False,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )
        if job.process is not None:
            with suppress(subprocess.TimeoutExpired):
                job.process.wait(timeout=_grace())
            with suppress(OSError):
                job.process.kill()
    if job.future is not None and not job.future.cancelled():  # a cancelled one never runs
        wait([job.future], timeout=EXIT_WAIT)


def _canonical_id(job_id: Any) -> bool:
    """Whether ``job_id`` is an id this server gives a job: a UUID in its canonical form
    (``str(uuid.uuid4())``, ``JobStore.create``)."""
    try:
        return isinstance(job_id, str) and str(uuid.UUID(job_id)) == job_id
    except ValueError:
        return False


def _own_tasks(tasks: str | None, job_id: str) -> Path | None:
    """``tasks`` (read from the job's ``process.json``) where it is the task folder this server
    made for job ``job_id`` (``JobStore._run``: ``tempfile.mkdtemp`` in this computer's temporary
    folder), as that folder resolved: ``job_id`` a canonical UUID (:func:`_canonical_id`);
    ``tasks`` already in its normal form (no ``.``, ``..`` or doubled separator), its parent
    exactly the temporary folder (as ``tempfile`` names it, or that resolved), its name
    ``actuator-job-<job_id>-`` and ``mkdtemp``'s random letters (:data:`TASKS_PREFIX`); and there
    a folder, not a link, owned on POSIX by this user. Else ``None``, with the path left alone
    and said in the server's log."""
    if not tasks:
        return None
    temp = tempfile.gettempdir()
    path = Path(tasks)
    named = (
        _canonical_id(job_id)
        and path.is_absolute()
        and os.path.normpath(tasks) == tasks
        and str(path.parent) in (temp, os.path.realpath(temp))
        and re.fullmatch(rf"{re.escape(TASKS_PREFIX + job_id)}-[a-z0-9_]+", path.name) is not None
    )
    resolved = Path(os.path.realpath(temp)) / path.name
    try:
        found = os.lstat(resolved) if named else None
    except (OSError, ValueError):
        return None  # nothing there
    ours = (
        found is not None
        and stat.S_ISDIR(found.st_mode)
        and (os.name != "posix" or found.st_uid == os.getuid())
    )
    if ours:
        return resolved
    logger.warning(
        "job %s names %s as its task folder, which is not one this server made for it, so it is "
        "left alone",
        job_id,
        tasks,
    )
    return None


def _remove_tasks(tasks: str | None, job_id: str) -> None:
    """Delete job ``job_id``'s task folder, and the task containers a run left in it, only where it
    is the folder this server made for that job (:func:`_own_tasks`)."""
    folder = _own_tasks(tasks, job_id)
    if folder is None:
        return
    try:
        if any(folder.iterdir()):
            with suppress(Exception):
                from actuator.cli.launch import remove_task_containers

                remove_task_containers(folder)
        shutil.rmtree(folder)
    except OSError as exc:
        logger.warning("could not remove the job's task folder %s: %s", folder, exc)


def parse_surgery_event(obj: Any) -> dict[str, Any] | None:
    """Normalize a ``surgery.trial`` telemetry row from ``events.jsonl`` or structured stdout."""
    if not isinstance(obj, dict):
        return None
    is_surgery = obj.get("event") == "surgery.trial" or (
        isinstance(obj.get("trial"), int)
        and not isinstance(obj.get("trial"), bool)
        and "behavior_rate" in obj
    )
    if not is_surgery:
        return None
    payload: dict[str, Any] = {
        "event": "surgery.trial",
        "trial": obj.get("trial"),
        "total_trials": obj.get("total_trials"),
        "behavior_rate": obj.get("behavior_rate"),
        "harmless_kl": obj.get("harmless_kl"),
        "pareto_front": obj.get("pareto_front") if isinstance(obj.get("pareto_front"), list) else [],
    }
    for extra in ("canary_penalty", "unscored_fraction", "params"):
        if extra in obj:
            payload[extra] = obj[extra]
    return payload


def tail_file(path: Path, offset: int) -> tuple[bytes, int]:
    """Read only bytes newly appended to ``path`` after ``offset`` (O(delta))."""
    if not path.is_file():
        return b"", offset
    try:
        size = path.stat().st_size
        if size < offset:
            offset = 0
        if size == offset:
            return b"", offset
        with open(path, "rb") as handle:
            handle.seek(offset)
            chunk = handle.read(size - offset)
        return chunk, offset + len(chunk)
    except OSError:
        return b"", offset


class EventBus:
    """Thread-safe pub-sub bridge from sync worker threads to async SSE streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = set()

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        loop = asyncio.get_running_loop()
        queue: asyncio.Queue[dict[str, Any]] = asyncio.Queue(maxsize=256)
        sub = (loop, queue)
        with self._lock:
            self._subscribers.add(sub)
        return sub

    def unsubscribe(
        self, sub: tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]
    ) -> None:
        with self._lock:
            self._subscribers.discard(sub)

    def publish(self, event_type: str, payload: dict[str, Any]) -> None:
        message = {"type": event_type, "at": _now(), **payload}
        with self._lock:
            targets = list(self._subscribers)
        for loop, queue in targets:
            if loop.is_closed():
                continue

            def _put(q: asyncio.Queue[dict[str, Any]] = queue, msg: dict[str, Any] = message) -> None:
                if q.full():
                    with suppress(asyncio.QueueEmpty):
                        q.get_nowait()
                with suppress(asyncio.QueueFull):
                    q.put_nowait(msg)

            with suppress(RuntimeError):
                loop.call_soon_threadsafe(_put)


class Stopping(Exception):
    """The server is stopping, so a live stream ends now."""


class ShutdownSignal:
    """Set once, from any thread, when the server begins to stop. A live stream waits through
    :meth:`wait`, so it ends at once instead of holding the server's shutdown open."""

    def __init__(self) -> None:
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    @property
    def flag(self) -> threading.Event:
        """Threading event set when :meth:`trigger` runs."""
        return self._flag

    def trigger(self) -> None:
        self._flag.set()
        with self._lock:
            waiters = list(self._waiters)
        for loop, event in waiters:
            if not loop.is_closed():
                with suppress(RuntimeError):
                    loop.call_soon_threadsafe(event.set)

    async def wait(self, work: Any = None, timeout: float | None = None) -> Any:
        """``work``'s result (an awaitable; with none, ``None`` once ``timeout`` has passed).
        Raises ``TimeoutError`` when ``work`` takes longer than ``timeout``, and
        :class:`Stopping` when the server stops first."""
        loop = asyncio.get_running_loop()
        event = asyncio.Event()
        entry = (loop, event)
        with self._lock:
            self._waiters.append(entry)
        if self._flag.is_set():
            event.set()
        task = asyncio.ensure_future(work if work is not None else asyncio.sleep(timeout or 0))
        halt = asyncio.ensure_future(event.wait())
        try:
            done, _ = await asyncio.wait(
                (task, halt), timeout=timeout, return_when=asyncio.FIRST_COMPLETED
            )
        finally:
            for pending in (task, halt):
                if not pending.done():
                    pending.cancel()
            with self._lock, suppress(ValueError):
                self._waiters.remove(entry)
        if halt in done:
            raise Stopping
        if task in done:
            return task.result()
        if work is None:
            return None
        raise TimeoutError


class JobStore:
    """In-memory job registry mirrored atomically to disk, resilient to corrupt records."""

    def __init__(self, root: str | Path, *, max_jobs: int = 1) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._root_lock = open(self.root / LOCK_NAME, "a+")  # noqa: SIM115 - held until close()
        in_use = RootInUse(
            f"{self.root} is in use by another `actuator serve`; stop that server, or "
            "pass another --root"
        )
        if fcntl is not None:
            try:
                fcntl.flock(self._root_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._root_lock.close()
                raise in_use from None
        else:
            # Windows: the system's own lock on the file's first byte, freed when the process ends.
            import msvcrt

            try:
                self._root_lock.seek(0)
                msvcrt.locking(self._root_lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                self._root_lock.close()
                raise in_use from None
        with suppress(OSError):  # which process holds it, for a person who looks
            self._root_lock.seek(0)
            self._root_lock.truncate()
            self._root_lock.write(f"{os.getpid()}\n")
            self._root_lock.flush()

        self.admission_lock = threading.RLock()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self.quarantined: list[dict[str, str]] = []
        self.events = EventBus()

        for leftover in self.root.glob(f"{REMOVING}*"):
            try:
                # A link moved aside: only the link goes, never what it points to.
                if leftover.is_symlink():
                    leftover.unlink()
                else:
                    shutil.rmtree(leftover)
            except OSError as exc:
                logger.warning("could not delete %s left by removal (%s)", leftover, exc)

        # Before the records are read: a job taken up holds a worker, as it held one before.
        self._executor = ThreadPoolExecutor(max_workers=max_jobs)
        self._load_recorded()
        self.before_start: Callable[[], str | None] | None = None
        self.before_remove: Callable[[list[Path]], None] | None = None
        """Given the folders a removal deletes, before it moves them (the admission lock held)."""

    def _quarantine(self, job_dir: Path, reason: str) -> None:
        """Move a corrupt job directory into ``<root>/corrupt/`` instead of crashing boot."""
        quarantine_root = self.root / QUARANTINE_DIR
        quarantine_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%SZ")
        dest = quarantine_root / f"{job_dir.name}-{stamp}"
        counter = 1
        while dest.exists():
            dest = quarantine_root / f"{job_dir.name}-{stamp}-{counter}"
            counter += 1
        try:
            shutil.move(str(job_dir), str(dest))
        except OSError as exc:
            logger.warning("could not quarantine corrupt job %s: %s", job_dir, exc)
            dest = job_dir
        logger.warning("Quarantined corrupt job record %s -> %s (%s)", job_dir.name, dest, reason)
        self.quarantined.append(
            {"id": job_dir.name, "quarantined_to": str(dest), "reason": reason}
        )

    def _load_recorded(self) -> None:
        for path in sorted(self.root.glob("*/job.json")):
            parent = path.parent
            if parent.name.startswith(REMOVING) or parent.name in (QUARANTINE_DIR, ".uploads"):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise TypeError("job.json root is not a JSON object")
                job = Job(
                    **{key: raw[key] for key in SUMMARY_KEYS if key not in LATER_KEYS},
                    **{key: raw.get(key, unset) for key, unset in LATER_KEYS.items()},
                    **{key: raw.get(key, unset) for key, unset in OPTIONAL_KEYS.items()},
                )
                # Every id this server gives is a canonical UUID, and its record is in the folder
                # of that name: any other is not its record, and nothing is done on its word.
                if not _canonical_id(job.id) or job.id != parent.name:
                    raise ValueError(
                        f"its id {job.id!r} is not one this server gives to the job in "
                        f"{parent.name}"
                    )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._quarantine(parent, f"{type(exc).__name__}: {exc}")
                continue
            number = job.run_number
            if not isinstance(number, int) or isinstance(number, bool) or number < 1:
                job.run_number = None
            job.exit_file = str(self.root / job.id / EXIT_NAME)
            if job.status == "running" and self._take_up(job):
                job.future = self._executor.submit(self._watch, job)
            elif job.status != "finished":
                job.status, job.exit_code, job.lost = "finished", None, True
                if job.started_at is None:
                    self._note(job, "the server stopped while it was queued")
                self._mirror(job)
            self._jobs[job.id] = job
        with self._lock:
            self._numbers = self._read_projects()
            # Runs recorded before run numbers were kept are numbered once, in creation order.
            for job in sorted(self._jobs.values(), key=lambda j: j.created_at):
                if job.kind in NUMBERED and job.run_number is None:
                    self._number(job)
                    self._mirror(job)
                elif job.run_number is not None:
                    project = _derive_project(job)
                    self._numbers[project] = max(self._numbers.get(project, 0), job.run_number)
            self._write_projects()

    def _read_projects(self) -> dict[str, int]:
        """Each project's highest run number given (:data:`PROJECTS_NAME`); a file that cannot
        be read is said in the log, and numbers then go on from the runs listed."""
        path = self.root / PROJECTS_NAME
        try:
            raw = json.loads(path.read_text(encoding="utf-8"))
        except FileNotFoundError:
            return {}
        except (OSError, ValueError) as exc:
            logger.warning(
                "could not read %s (%s); run numbers go on from the runs listed", path, exc
            )
            return {}
        if not isinstance(raw, dict):
            logger.warning("%s holds no object; run numbers go on from the runs listed", path)
            return {}
        return {
            name: entry["last_run_number"]
            for name, entry in raw.items()
            if isinstance(entry, dict)
            and isinstance(entry.get("last_run_number"), int)
            and not isinstance(entry["last_run_number"], bool)
        }

    def _write_projects(self) -> None:
        """Write each project's record (:data:`PROJECTS_NAME`) whole. Caller holds ``_lock``."""
        target = self.root / PROJECTS_NAME
        temporary = target.with_suffix(".json.tmp")
        listed = {name: {"last_run_number": n} for name, n in sorted(self._numbers.items())}
        try:
            temporary.write_text(json.dumps(listed, indent=2) + "\n", encoding="utf-8")
            os.replace(temporary, target)
        except OSError as exc:
            logger.warning("could not record the projects' run numbers in %s: %s", target, exc)

    def _number(self, job: Job) -> None:
        """Give run ``job`` (:data:`NUMBERED`) its number: one more than the highest its project
        has given, or than any of its listed runs holds. Caller holds ``_lock``."""
        if job.kind not in NUMBERED or job.run_number is not None:
            return
        project = _derive_project(job)
        held = [
            other.run_number
            for other in self._jobs.values()
            if other.run_number is not None and _derive_project(other) == project
        ]
        job.run_number = max([self._numbers.get(project, 0), *held]) + 1
        self._numbers[project] = job.run_number

    def _take_up(self, job: Job) -> bool:
        """For a job the server that started it recorded running: whether this server watches it
        (:meth:`_watch`): its recorded process (:data:`PROCESS_NAME`) is still running and is this
        job's runner (:func:`_running`, :func:`_is_runner`), or its runner has gone and its
        command is still running (:meth:`_left_running`), which the watch ends. A recorded process
        that runs but is not this job's runner is never watched or signalled. Where the job
        ended with its exit code written (:data:`EXIT_NAME`), its record is finished here with
        that code, at the time the code was written. Otherwise ``False``: it is lost."""
        try:
            recorded = json.loads((self.root / job.id / PROCESS_NAME).read_text(encoding="utf-8"))
            job.pid, job.started = int(recorded["pid"]), str(recorded["started"])
            tasks, boot = recorded.get("tasks"), recorded.get("boot_id")
            job.tasks = tasks if isinstance(tasks, str) else None
            job.boot = boot if isinstance(boot, str) and boot else None
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if _running(job):
            exit_file = job.exit_file or (self.root / job.id / EXIT_NAME)
            if job.pid is not None and _is_runner(job.pid, job.id, exit_file):
                logger.info("job %s is still running (process %s); watching it", job.id, job.pid)
                return True
            logger.warning(
                "job %s: process %s is running but is not this job's runner, so it is neither "
                "taken up nor signalled",
                job.id,
                job.pid,
            )
            job.pid = job.started = None
        elif self._left_running(job):
            logger.info("job %s: its runner has gone and its command still runs; ending it", job.id)
            return True
        code = self._exit_code(job)
        if code is None:
            return False
        job.status, job.exit_code, job.finished_at = "finished", code, self._ended_at(job)
        self._note(job, "it ended while no server was watching it")
        self._mirror(job)
        _remove_tasks(job.tasks, job.id)
        return False

    def _left_running(self, job: Job) -> bool:
        """Whether ``job``'s runner has gone while its command still runs (:func:`_left_group`:
        no process holds the runner's id, and a process of the group it led holds
        ``actuator.cli`` and the job's id), in the boot recorded where one was (Linux)."""
        if job.pid is None or (job.boot and job.boot != _boot_id()):
            return False
        return _left_group(job.pid, job.id)

    def _exit_code(self, job: Job) -> int | None:
        try:
            return int((self.root / job.id / EXIT_NAME).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _ended_at(self, job: Job) -> str:
        """When ``job``'s command ended: the time its runner wrote its exit code
        (:data:`EXIT_NAME`), else now."""
        try:
            written = (self.root / job.id / EXIT_NAME).stat().st_mtime
        except OSError:
            return _now()
        return datetime.fromtimestamp(written, UTC).isoformat(timespec="microseconds")

    def _runner_gone(self, job: Job, *, recorded: int | None, waited: int | None) -> None:
        """Once ``job``'s runner has gone, unless this server is cancelling it (whose stop ends
        the group itself): end what is left of its process group (:func:`_end_group`; on Linux,
        where the runner ended without writing the code, the kernel has already sent the
        command SIGTERM, so it is not sent again), and say in the job's log what its own output
        cannot: that it was ended from outside by a signal, and that what it left was ended.
        ``recorded`` is the code the runner wrote, ``waited`` how the runner itself ended
        (``None`` for a job taken up, whose runner this server did not start). Where this server
        is cancelling it, its stop (:func:`_stop`) ends the group: this only waits until nothing
        of it runs (``job.unended`` where something still does), so the record says cancelled
        only then."""
        group = job.process.pid if job.process is not None else job.pid
        if job.stopping:
            if group is not None and os.name == "posix":
                _end_group(group, terminate=False)
                job.unended = not _gone_after_kill(group)
            return
        linux = sys.platform.startswith("linux")
        left = group is not None and _end_group(group, terminate=not (linux and recorded is None))
        ended_too = "; what it had started was ended with it" if left else ""
        # A conversion this server paused (`JobStore._pause`) ends by that SIGTERM: while it
        # trains it saves its place and exits 143 itself; in a check it has no signal handler
        # left (`radlads._Run.install_signals` is undone after training), so it ends by the signal.
        term = getattr(signal, "SIGTERM", None)
        paused = (
            job.kind == "convert"
            and job.stop_requested
            and term is not None
            and recorded in (-int(term), 128 + int(term))
        )
        if recorded is None and waited is not None and waited < 0:
            self._note(
                job,
                f"The job's process was ended from outside Actuator by the signal "
                f"{_signal_name(-waited)} before its command finished{ended_too}.",
            )
        elif recorded is None and waited is None:
            self._note(
                job,
                f"The job's process ended without writing down how its command ended: it was "
                f"ended from outside Actuator{ended_too}.",
            )
        elif paused and recorded is not None and recorded < 0:
            if (Path(job.report) / "convert_manifest.json").is_file():
                self._note(
                    job,
                    "Paused in a check: Actuator asked it to stop (Pause) and it ended at once. "
                    "Nothing was lost: the model is saved and every check that reported is kept, "
                    "so Resume runs each check that has no report.",
                )
            else:
                self._note(
                    job,
                    "Paused while starting or resuming before the next step: Actuator asked it to "
                    "stop (Pause) and it ended at once. Any checkpoint saved earlier is kept.",
                )
            if left:
                self._note(job, "What it had started was ended with it.")
        elif recorded is not None and recorded < 0:
            name = _signal_name(-recorded)
            why = (
                ": the system sends it when this computer runs out of memory, and a person or "
                "another program can send it too"
                if -recorded == signal.SIGKILL
                else ", from outside Actuator"
            )
            self._note(job, f"Its command was ended by the signal {name} before it finished{why}.")
            if left:
                self._note(job, "What it had started was ended with it.")
        elif left:
            self._note(job, "Actuator ended the processes it had left running.")

    def _watch(self, job: Job) -> None:
        """Watch a job taken up from the server that started it (:meth:`_take_up`) until its process
        ends, then end what is left of it (:meth:`_runner_gone`) and finish its record with the
        code its runner wrote, at the time it wrote it: cancelled where this server cancelled it,
        and lost where it ended with no code written that this server did not end."""
        while _running(job):
            time.sleep(WATCH_EVERY)
        self._runner_gone(job, recorded=self._exit_code(job), waited=None)
        self._finish_taken_up(job)

    def _finish_taken_up(self, job: Job) -> None:
        """Finish the record of a job taken up (:meth:`_watch`, or a cancel that came before its
        watch began, :meth:`cancel`) with the code its runner wrote, at the time it wrote it:
        cancelled where this server cancelled it and nothing of it runs; lost where it ended with
        no code written that this server did not end, or where a process of it still runs."""
        code = self._exit_code(job)
        if job.unended:
            self._note(job, _UNENDED)
        with self._lock:
            job.status, job.exit_code, job.finished_at = "finished", code, self._ended_at(job)
            job.cancelled = job.stopping and code != 0 and not job.unended
            job.lost = (code is None and not job.stopping) or job.unended
            self._mirror(job)
            shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        _remove_tasks(job.tasks, job.id)

    def log_path(self, job_id: str) -> Path:
        return self.root / job_id / LOG_NAME

    def events_path(self, job_id: str) -> Path:
        return self.root / job_id / EVENTS_NAME

    def refusal_path(self, job_id: str) -> Path:
        return self.root / job_id / REFUSAL_NAME

    def jobs(self, project: str | None = None) -> list[dict[str, Any]]:
        """Every job summary, newest first, optionally filtered by project."""
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            summaries = [self._shown(job) for job in ordered]
        if project is not None:
            return [item for item in summaries if item.get("project") == project]
        return summaries

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else self._shown(job)

    def _shown(self, job: Job) -> dict[str, Any]:
        summary = job.summary()
        summary["project"] = _derive_project(job)
        return summary

    def origin(self, job_id: str) -> dict[str, Any] | None:
        """The job that ``job_id``, an export, a push or a judging, was made from, by the rule a
        removal goes by (:func:`_origin`); ``None`` where it was made from nothing listed."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            reports = [
                (each.id, Path(each.report))
                for each in self._jobs.values()
                if isinstance(each.report, str) and Path(each.report).is_absolute()
            ]
            found = _origin(job, self._jobs, reports)
            return None if found is None else self._shown(self._jobs[found])

    def projects(self) -> list[dict[str, Any]]:
        """Group jobs into projects, newest active project first."""
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            groups: dict[str, list[Job]] = {}
            for job in ordered:
                groups.setdefault(_derive_project(job), []).append(job)
            result = []
            for name, members in groups.items():
                runs = [j for j in members if j.kind in RUNS]
                latest_finished = next(
                    (j.id for j in runs if j.status == "finished"),
                    None,
                )
                active = any(j.status != "finished" for j in members)
                examples: list[dict[str, Any]] = []
                seen_sources: set[str] = set()
                for j in members:
                    src = j.source
                    if src and src not in seen_sources and j.kind in ("train", "generate", "data-split", "data-filter"):
                        seen_sources.add(src)
                        examples.append(
                            {
                                "path": src,
                                "name": (j.request or {}).get("source_name") or Path(src.split("@")[0]).name,
                                "job_id": j.id,
                                "kind": j.kind,
                            }
                        )
                    elif j.kind in ("corpus-build", "corpus-pull") and j.status == "finished" and j.exit_code == 0:
                        report_dir = Path(j.report)
                        req_meta = j.request or {}
                        base_label = str(
                            req_meta.get("name") or req_meta.get("source") or j.kind
                        ).strip()
                        if "/" in base_label or "\\" in base_label:
                            base_label = Path(base_label).stem
                        for split_file, split_tag in (
                            ("train.jsonl", "train"),
                            ("heldout.jsonl", "heldout"),
                            ("corpus.jsonl", "corpus"),
                        ):
                            cand = report_dir / split_file
                            if cand.is_file() and not cand.is_symlink():
                                cand_str = str(cand.resolve())
                                if cand_str not in seen_sources:
                                    seen_sources.add(cand_str)
                                    examples.append(
                                        {
                                            "path": cand_str,
                                            "name": f"{base_label}-{split_file}" if base_label else split_file,
                                            "job_id": j.id,
                                            "kind": j.kind,
                                            "split": split_tag,
                                        }
                                    )
                result.append(
                    {
                        "name": name,
                        "job_ids": [j.id for j in members],
                        "run_count": len(runs),
                        "job_count": len(members),
                        "active": active,
                        "latest_job_id": members[0].id,
                        "latest_finished": latest_finished,
                        "updated_at": members[0].created_at,
                        "examples": examples,
                    }
                )
            return result

    def rename_project(self, name: Any, to: Any) -> dict[str, Any] | None:
        """Atomically rename project ``name`` to ``to`` across its job records."""
        if not isinstance(name, str):
            raise ActuatorRefusal("give name, the project to rename")
        new = project_name(to, what="to")
        if new is None:
            raise ActuatorRefusal("give to, the project's new name")
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            names = {job.id: _derive_project(job) for job in ordered}
            members = [job for job in ordered if names[job.id] == name]
            if not members:
                return None
            if new != name and new in names.values():
                raise ActuatorRefusal(
                    f"A project named {new!r} already exists; projects are renamed, never merged."
                )
            # If the target name previously held runs that were removed, bump any moved run whose
            # number would reuse one of those removed numbers, keeping relative order and never
            # shrinking a number; both project names retain their high-water marks.
            prior_new = self._numbers.get(new, 0) if new != name else 0
            next_num = prior_new
            new_numbers: dict[str, int | None] = {}
            for job in sorted(members, key=lambda j: (j.run_number or 0, j.created_at)):
                if job.kind in NUMBERED and job.run_number is not None:
                    if prior_new > 0 and job.run_number <= next_num:
                        next_num += 1
                        new_numbers[job.id] = next_num
                    else:
                        next_num = max(next_num, job.run_number)
                        new_numbers[job.id] = job.run_number
                else:
                    new_numbers[job.id] = job.run_number

            staged: list[tuple[Job, Path, Path]] = []
            try:
                for job in members:
                    prev_project, prev_number = job.project, job.run_number
                    job.project, job.run_number = new, new_numbers[job.id]
                    target = self.root / job.id / "job.json"
                    tmp = target.with_suffix(".json.rename.tmp")
                    tmp.write_text(
                        json.dumps(job.summary(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    job.project, job.run_number = prev_project, prev_number
                    staged.append((job, tmp, target))
            except OSError as exc:
                for _, tmp, _ in staged:
                    tmp.unlink(missing_ok=True)
                raise ActuatorRefusal(f"Could not rename project {name!r}: {exc}") from None
            for job, tmp, target in staged:
                os.replace(tmp, target)
                job.project, job.run_number = new, new_numbers[job.id]
            self._numbers[new] = max(
                self._numbers.get(new, 0),
                next_num,
                self._numbers.get(name, 0) if prior_new == 0 else 0,
            )
            self._write_projects()
        self.events.publish("project.renamed", {"from": name, "to": new})
        return {"name": new, "previous": name, "count": len(members)}

    def run_model(self, job_id: str) -> tuple[Path, bool]:
        """The model a finished job kept, ``(folder, held)`` (``summary.kept``): the one rule
        chat, export, the export's options and judging find it by. Refused ``no_model`` where
        there is none."""
        from actuator.server.summary import kept

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ActuatorRefusal(
                    f"no job {job_id}", code="no_model", facts={"why": "unknown_job"}
                )
            if job.status != "finished":
                raise ActuatorRefusal(
                    f"job {job_id} is {job.status}, not finished",
                    code="no_model",
                    facts={"why": "unfinished"},
                )
            summary = job.summary()
        if job.kind == "compress-draft-head":
            raise ActuatorRefusal(
                "A speculative draft head is not a standalone model; serve it alongside its "
                "target model using the launch commands in draft_head_receipt.json.",
                code="no_model",
                facts={"why": "draft_head_not_standalone"},
            )
        found = kept(summary)
        if found is None and job.kind in (
            "compress-rotate",
            "compress-prune",
            "compress-recover",
            "compress-search",
        ):
            report = Path(summary["report"])
            if (report / "config.json").is_file() or (report / "adapter_config.json").is_file():
                found = (report, False)
        if found is None and job.kind in ("pipeline", "resume"):
            found = _pipeline_kept_model(Path(summary["report"]))
        if found is None:
            raise ActuatorRefusal(
                "This search chose no try whose model was saved, so there is no model to use."
                if job.kind == "search"
                else "This job kept no model to use.",
                code="no_model",
                facts={"why": "search_none"} if job.kind == "search" else {},
            )
        return found

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(j.status != "finished" for j in self._jobs.values())

    def _refuse_blocked_conversion_path(
        self, kind: str, raw_path: Any, *, fallback_id: str | None = None
    ) -> None:
        if not isinstance(raw_path, str) or not raw_path.strip():
            return
        convert_dir = _convert_folder_for(Path(raw_path))
        if convert_dir is None:
            return
        from actuator.server.summary import convert_outcome

        matched_summary: dict[str, Any] | None = None
        matched_id: str | None = fallback_id
        with self._lock:
            for existing in self._jobs.values():
                if existing.kind == "convert":
                    with suppress(OSError):
                        if Path(existing.report).resolve(strict=False) == convert_dir:
                            matched_summary = existing.summary()
                            matched_id = existing.id
                            break
        outcome, blocked_by, _ = convert_outcome(convert_dir, job=matched_summary)
        if outcome != "passed":
            raise _convert_export_refusal(kind, outcome, blocked_by, job_id=matched_id)

    def create(
        self,
        body: dict[str, Any],
        *,
        credentials: Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        from actuator.server.corpus import (
            collect_secret_values,
            sanitize_secret_text,
            strip_pull_credentials,
        )

        # Strip credential keys strictly for corpus-pull BEFORE validation, Job construction,
        # CLI argv assembly, or job.json persistence so other job kinds keep all their fields.
        if isinstance(body, Mapping) and body.get("kind") == "corpus-pull":
            sanitized_body, inline_creds = strip_pull_credentials(body)
            merged_creds: dict[str, Any] = dict(inline_creds)
            if isinstance(credentials, Mapping):
                for ckey, cval in credentials.items():
                    if cval is not None and cval != "":
                        merged_creds[str(ckey)] = cval
            secret_values = collect_secret_values(merged_creds)
            ephemeral_creds: dict[str, Any] | None = merged_creds or None
        else:
            sanitized_body = body
            secret_values = []
            ephemeral_creds = None

        try:
            return self._create_sanitized(
                sanitized_body,
                ephemeral_credentials=ephemeral_creds,
            )
        except ActuatorRefusal as exc:
            if secret_values:
                raise ActuatorRefusal(
                    sanitize_secret_text(str(exc), secret_values),
                    code=exc.code,
                    facts=exc.facts,
                    remedies=exc.remedies,
                ) from None
            raise

    def _create_sanitized(
        self,
        body: dict[str, Any],
        *,
        ephemeral_credentials: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        kind = body.get("kind")
        if kind not in COMMANDS:
            raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(COMMANDS)}")
        if kind == "abliterate" and _abliterate_requires_expert_unlock(body):
            from actuator.server import settings

            if not settings.abliteration_allowed():
                raise ActuatorRefusal(
                    settings.ABLITERATION_LOCKED_REASON,
                    code="abliteration_locked",
                )
        if kind in (
            "export",
            "compress",
            "compress-rotate",
            "compress-prune",
            "compress-recover",
            "compress-draft-head",
            "compress-search",
        ) and _is_trim_vocab_enabled(body.get("trim_vocab")):
            _enforce_vocab_trim_allowed()
        if kind == "train" and self._requests_vocab_trim("train", body, None, None):
            _enforce_vocab_trim_allowed()
        proj = project_name(body.get("project"))
        again_from = body.get("again_from")
        if again_from is not None and not isinstance(again_from, str):
            raise ActuatorRefusal("again_from must be a job id string")
        job_id = str(uuid.uuid4())
        directory = self.root / job_id

        # A finished job named by id is its saved model, for export, push and eval; an eval judges
        # it against the model its run started from (Compare Chat's original) unless told another.
        resolved_body = dict(body)
        by_job_id: str | None = None
        if kind in BY_JOB and not resolved_body.get("artifact") and resolved_body.get("job"):
            by_job_id = str(resolved_body["job"])
            model, held = self.run_model(by_job_id)
            resolved_body["artifact"] = str(model)
            with self._lock:
                ref_job = self._jobs.get(by_job_id)
                ref_summary = ref_job.summary() if ref_job is not None else None
            if kind in ("export", "push") and ref_summary is not None and ref_summary.get("kind") == "convert":
                from actuator.server.summary import convert_outcome

                outcome, blocked_by, _ = convert_outcome(
                    Path(ref_summary["report"]), job=ref_summary
                )
                if outcome != "passed":
                    raise _convert_export_refusal(kind, outcome, blocked_by, job_id=by_job_id)
            # A model its run's gate held back leaves only by the person's choice, as `actuator
            # export` and `actuator push` refuse it otherwise: refused here, before any process.
            elif kind in ("export", "push") and held and not resolved_body.get("export_anyway"):
                raise ActuatorRefusal(
                    f"The gate of job {resolved_body['job']} held its model back, so it is "
                    f"{'exported' if kind == 'export' else 'uploaded'} only when you choose to "
                    f"({'Export' if kind == 'export' else 'Push'} Anyway: export_anyway in the "
                    "request). Nothing was started."
                )
            if kind == "eval" and not resolved_body.get("against"):
                from actuator.server.chat import _resolve_base_model

                original = _resolve_base_model(Path(resolved_body["artifact"]))
                if original is None:
                    raise ActuatorRefusal(
                        f"Could not tell which model job {resolved_body['job']} started from, so "
                        "there is nothing to judge it against: give against, the original model "
                        "(a model folder or owner/name). Nothing was started.",
                        code="no_original_model",
                    )
                resolved_body["against"] = original

        # A conversion model passed directly by ``artifact`` path (e.g. ``DIR/model``) is also
        # refused unconditionally when its conversion's checks did not all pass or verify.
        if kind in ("export", "push"):
            self._refuse_blocked_conversion_path(
                kind, resolved_body.get("artifact"), fallback_id=by_job_id
            )

        if kind in ("pipeline", "recipe", "eval"):
            resolve_examples(resolved_body)
        if kind == "resume":
            source, text, options = None, None, option_argv(kind, resolved_body)
        else:
            source, text, options = job_request(kind, resolved_body, directory)
        if kind == "recipe":
            from actuator.recipes import sequence

            if sequence.is_pipeline_document(_recipe_doc(source, text)):
                kind = "pipeline"
                resolved_body["kind"] = "pipeline"
                options = option_argv("pipeline", resolved_body)
        if kind in (
            "pipeline",
            "compress-rotate",
            "compress-prune",
            "compress-recover",
            "compress-draft-head",
            "compress-search",
        ):
            self._refuse_blocked_conversion_path(kind, resolved_body.get("model"))
            if kind == "compress-recover":
                self._refuse_blocked_conversion_path(kind, resolved_body.get("against"))
            if kind == "pipeline":
                doc = _recipe_doc(source, text)
                if isinstance(doc, dict):
                    self._refuse_blocked_conversion_path(kind, doc.get("model"))
        if kind in ("pipeline", "recipe") and _pipeline_uses_abliteration(source, text):
            from actuator.server import settings

            if not settings.abliteration_allowed():
                raise ActuatorRefusal(
                    settings.ABLITERATION_LOCKED_REASON,
                    code="abliteration_locked",
                )
        if self._requests_vocab_trim(kind, resolved_body, source, text):
            _enforce_vocab_trim_allowed()
        refuse_unequipped(kind, resolved_body, text)
        if kind == "pipeline" and _pipeline_needs_llmcompressor(source, text):
            refuse_missing_llmcompressor("This pipeline")
        if kind == "pipeline" and _pipeline_needs_speculative(source, text):
            refuse_missing_speculative("This pipeline")
        if kind == "pipeline" and _pipeline_checks_vllm(source, text):
            refuse_unchecked_vllm(require_vllm=_pipeline_vllm_needs_fp8_kv(source, text))
        elif kind == "eval" and _eval_checks_vllm(resolved_body):
            refuse_unchecked_vllm(
                require_vllm=str(resolved_body.get("kv_quant") or "").strip().lower() == "fp8"
            )

        out = resolved_body.get("out")
        if out is not None:
            folder = Path(out).resolve()
            if any(
                os.path.exists(p) and os.path.samefile(p, self.root)
                for p in (folder, *folder.parents)
            ):
                raise ActuatorRefusal(
                    f"The report folder (out) {out} is inside {self.root}, the folder this "
                    "server keeps its jobs in; choose a folder outside it, or none, and the "
                    "report is kept with the job."
                )
            report = folder / job_id
        else:
            report = directory / ("corpus" if kind in ("corpus-build", "corpus-pull") else "report")

        # Record local paths that exist now (from the request and any YAML spec) so they are
        # re-verified under admission_lock against a concurrent DELETE before the job is admitted.
        referenced_existing: list[Path] = []
        seen_ref: set[Path] = set()

        def _remember_existing(raw_strings: list[str], *, base: Path | None = None) -> None:
            for item in raw_strings:
                for candidate in _candidate_paths(item, base=base):
                    if candidate in seen_ref:
                        continue
                    with suppress(OSError):
                        if candidate.exists():
                            seen_ref.add(candidate)
                            referenced_existing.append(candidate)

        req_strings: list[str] = []
        if source is not None and text is None:
            req_strings.append(source)
        for key, value in resolved_body.items():
            if key in _NON_PATH_REQUEST_KEYS or key == "out":
                continue
            _collect_strings(value, req_strings)
        _remember_existing(req_strings)
        if kind in _YAML_SPEC_KINDS:
            if text is not None:
                import yaml

                with suppress(yaml.YAMLError):
                    yaml_strings: list[str] = []
                    for doc in yaml.safe_load_all(text):
                        if doc is not None:
                            _collect_strings(doc, yaml_strings)
                    _remember_existing(yaml_strings, base=directory)
            elif source is not None:
                src_path = Path(source).expanduser().resolve(strict=False)
                yaml_strings_file = _scan_yaml_strings(src_path)
                if yaml_strings_file:
                    _remember_existing(yaml_strings_file, base=src_path.parent)

        request = {
            key: value
            for key, value in resolved_body.items()
            if key not in ("source_text", "spec_yaml")
        }
        made = False
        try:
            directory.mkdir()
            made = True
            if text is not None and source is not None:
                Path(source).write_text(text, encoding="utf-8")
            with self.admission_lock:
                # Re-verify referenced job and local paths under admission_lock so a concurrent
                # DELETE cannot race between validation and job admission.
                if by_job_id is not None:
                    current_model, _ = self.run_model(by_job_id)
                    current_path = Path(current_model)
                    valid_by_job = current_path.is_dir() or (
                        kind == "eval"
                        and current_path.is_file()
                        and current_path.suffix.lower() == ".gguf"
                    )
                    if not valid_by_job:
                        raise ActuatorRefusal(
                            f"artifact {str(current_model)!r} is not a directory this server can read",
                            code="no_model",
                        )
                source_key = SOURCE_KEYS.get(kind)
                if source_key is not None and kind in FOLDER_SOURCES and source is not None:
                    _validate_model_source(kind, source_key, source)
                elif kind == "pipeline" and text is None and source is not None:
                    if not Path(source).is_file():
                        raise ActuatorRefusal(
                            f"recipe {resolved_body.get('recipe') or resolved_body.get('source_path')!r} "
                            "is not a file this server can read"
                        )
                elif kind == "generate" and resolved_body.get("documents") is not None:
                    if not Path(str(resolved_body["documents"])).expanduser().exists():
                        raise ActuatorRefusal(
                            f"documents {resolved_body['documents']!r} is not a path this server "
                            "can read"
                        )
                elif resolved_body.get("source_path") is not None and source is not None:
                    if source.startswith("harbor:"):
                        harbor_dir = Path(source.removeprefix("harbor:"))
                        if not harbor_dir.is_dir():
                            raise ActuatorRefusal(
                                f"source_path {resolved_body['source_path']!r} is not a folder "
                                "this server can read"
                            )
                    elif not Path(source).is_file():
                        raise ActuatorRefusal(
                            f"source_path {resolved_body['source_path']!r} is not a file this "
                            "server can read"
                        )
                for ref_path in referenced_existing:
                    if not ref_path.exists():
                        raise ActuatorRefusal(
                            f"Referenced path {ref_path} was removed before this job could start; "
                            "nothing was started."
                        )
                with self._lock:
                    if kind == "resume":
                        source = self._resumed(resolved_body.get("job"))
                    words = command_words(kind, resolved_body)
                    command = [sys.executable, "-m", "actuator.cli", *words]
                    if source is not None:
                        command.append(source)
                    command.extend(options)
                    report_flag = REPORT_FLAGS[kind]
                    if report_flag is not None:
                        target = report / FILTERED if kind == "data-filter" else report
                        command += [report_flag, str(target)]
                    parse_argv(command[3:])
                    job = Job(
                        job_id,
                        kind,
                        str(report),
                        source
                        or str(
                            resolved_body.get("documents")
                            or resolved_body.get("source")
                            or ""
                        ),
                        command,
                        _now(),
                        project=proj,
                        again_from=again_from,
                        request=request,
                        ephemeral_credentials=ephemeral_credentials,
                    )
                    job.exit_file = str(directory / EXIT_NAME)
                    if kind in NUMBERED:
                        self._number(job)
                        self._write_projects()
                    job.future = self._executor.submit(self._run, job)
                    self._jobs[job_id] = job
                    self._mirror(job)
                    shown = self._shown(job)
        except BaseException:
            if made and job_id not in self._jobs:  # only the folder this request made
                shutil.rmtree(directory, ignore_errors=True)
            raise
        self.events.publish("job.created", {"job": shown})
        return shown

    def _requests_vocab_trim(
        self,
        kind: str,
        resolved_body: Mapping[str, Any],
        source: str | None,
        text: str | None,
    ) -> bool:
        """Whether this job request (directly or via recipe/pipeline/resume/search YAML or TOML)
        enables ``trim_vocab``."""
        if kind in (
            "export",
            "compress",
            "compress-rotate",
            "compress-prune",
            "compress-recover",
            "compress-draft-head",
            "compress-search",
        ):
            return _is_trim_vocab_enabled(resolved_body.get("trim_vocab"))
        if kind == "train":
            overrides = resolved_body.get("overrides")
            if isinstance(overrides, Mapping):
                if _is_trim_vocab_enabled(overrides.get("export.trim_vocab")):
                    return True
                if _doc_requests_vocab_trim(overrides):
                    return True
            raw_set = resolved_body.get("set")
            entries = [raw_set] if isinstance(raw_set, str) else list(raw_set or ())
            for item in entries:
                if isinstance(item, str) and "=" in item:
                    k, v = item.split("=", 1)
                    if k.strip() == "export.trim_vocab" and v.strip().lower() not in (
                        "",
                        "false",
                        "null",
                        "none",
                        "~",
                    ):
                        return True
            return False
        if kind in ("recipe", "pipeline"):
            if text is not None:
                suffix = Path(source).suffix if source is not None else ""
                return _doc_requests_vocab_trim(_parse_recipe_doc(text, suffix=suffix))
            if source is not None:
                cand = Path(source).expanduser()
                if cand.is_file():
                    return _yaml_file_requests_vocab_trim(cand)
            return False
        if kind == "resume":
            earlier = resolved_body.get("job")
            with self._lock:
                job = self._jobs.get(earlier) if isinstance(earlier, str) else None
            if job is None:
                return False
            report_dir = Path(job.report)
            for name in ("recipe.yaml", "recipe.toml", "pipeline.yaml"):
                cand_file = report_dir / name
                if cand_file.is_file() and _yaml_file_requests_vocab_trim(cand_file):
                    return True
            receipt_file = report_dir / "receipt.json"
            if receipt_file.is_file():
                with suppress(OSError, UnicodeDecodeError, ValueError):
                    receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
                    if isinstance(receipt, Mapping):
                        if _doc_requests_vocab_trim(receipt.get("recipe")):
                            return True
                        run_block = receipt.get("run")
                        run_source = (
                            run_block.get("source") if isinstance(run_block, Mapping) else None
                        )
                        if isinstance(run_source, str) and run_source.strip():
                            src_path = Path(run_source).expanduser()
                            if src_path.is_file() and _yaml_file_requests_vocab_trim(src_path):
                                return True
            if job.kind in ("recipe", "pipeline") and job.source:
                job_src = Path(job.source).expanduser()
                if job_src.is_file() and _yaml_file_requests_vocab_trim(job_src):
                    return True
            return False
        if kind == "search":
            doc: Any = None
            if text is not None:
                suffix = Path(source).suffix if source is not None else ""
                doc = _parse_recipe_doc(text, suffix=suffix)
            elif source is not None:
                cand = Path(source).expanduser()
                if cand.is_file():
                    with suppress(OSError, UnicodeDecodeError):
                        doc = _parse_recipe_doc(
                            cand.read_text(encoding="utf-8"), suffix=cand.suffix
                        )
            if not isinstance(doc, Mapping):
                return False
            if _doc_requests_vocab_trim(doc):
                return True
            space = doc.get("space")
            if isinstance(space, Mapping) and "export.trim_vocab" in space:
                dim = space["export.trim_vocab"]
                if isinstance(dim, Mapping):
                    choices = dim.get("choices")
                    if isinstance(choices, list):
                        if any(_is_trim_vocab_enabled(c) for c in choices):
                            return True
                    else:
                        return True
                elif _is_trim_vocab_enabled(dim):
                    return True
            for key in ("base", "base_recipe"):
                ref = doc.get(key)
                if not isinstance(ref, str) or not ref.strip():
                    continue
                ref_path = Path(ref).expanduser()
                candidates = [ref_path]
                if source is not None and not ref_path.is_absolute():
                    candidates.append(Path(source).expanduser().parent / ref)
                for cand in candidates:
                    if cand.is_file() and _yaml_file_requests_vocab_trim(cand):
                        return True
            return False
        return False

    def _resumed(self, earlier: Any) -> str:
        job = self._jobs.get(earlier) if isinstance(earlier, str) else None
        if job is None:
            raise ActuatorRefusal(
                f"give job, the id of the stopped job whose run to resume; {earlier!r} is not "
                "a job on this server"
            )
        if job.status != "finished":
            raise ActuatorRefusal(
                f"job {earlier} is {job.status}, so its run is not resumed; a run resumes "
                "once its job has ended (cancel it first)"
            )
        from actuator.cli._main import _is_pipeline_run_dir, pipeline_resume_point, resume_point

        report = Path(job.report)
        if job.kind == "pipeline" or _is_pipeline_run_dir(report):
            pipeline_file = pipeline_resume_point(report)
            if _pipeline_uses_abliteration(str(pipeline_file), None):
                from actuator.server import settings

                if not settings.abliteration_allowed():
                    raise ActuatorRefusal(
                        settings.ABLITERATION_LOCKED_REASON,
                        code="abliteration_locked",
                    )
            if _pipeline_needs_llmcompressor(str(pipeline_file), None):
                refuse_missing_llmcompressor("Resuming this pipeline")
            if _pipeline_needs_speculative(str(pipeline_file), None):
                refuse_missing_speculative("Resuming this pipeline")
            if _pipeline_checks_vllm(str(pipeline_file), None):
                refuse_unchecked_vllm(
                    require_vllm=_pipeline_vllm_needs_fp8_kv(str(pipeline_file), None)
                )
        else:
            # The resume command's own rule and sentence, before any process starts.
            resume_point(report)
            ablit_candidates: list[Path] = [report / "recipe.yaml", report / "recipe.toml"]
            if job.source:
                ablit_candidates.append(Path(job.source).expanduser())
            if any(
                cand.is_file() and _pipeline_uses_abliteration(str(cand), None)
                for cand in ablit_candidates
            ):
                from actuator.server import settings

                if not settings.abliteration_allowed():
                    raise ActuatorRefusal(
                        settings.ABLITERATION_LOCKED_REASON,
                        code="abliteration_locked",
                    )
        return job.report

    def stop(self, job_id: str) -> dict[str, Any] | None:
        """Stop and Keep: ask the running run to stop at the end of its step and keep its model
        (``launch.request_stop``). For multi-step pipeline jobs, stops cleanly at the active step
        boundary while preserving already-completed step receipts under ``steps/``. Refused until
        the run has logged its first training step (the summary's ``progress.step``) or sealed at
        least one earlier pipeline step, since before that there is nothing worth keeping. Once its
        training has ended (it is judging or saving its model) a stop changes nothing: nothing is
        asked of the run, ``stop_requested`` stays false, and the job's log says so."""
        from actuator.cli.launch import request_stop
        from actuator.server.summary import (
            PIPELINE_STEPS_FILE,
            completed_pipeline_steps,
            progress,
            training_ended,
        )

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind == "convert":  # a conversion pauses: it saves its place and ends
                asked = self._pause(job)
                shown = self._shown(job)
        if job.kind == "convert":
            if asked:
                self.events.publish("job.updated", {"job": shown})
            return shown
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind not in KEEPS:
                raise ActuatorRefusal(
                    f"A {job.kind} job trains no single model to keep, so it cannot be stopped "
                    "and kept; cancel it to end it."
                )
            if job.status != "running":
                raise ActuatorRefusal(
                    "Only a running job can be stopped and kept: this one is "
                    f"{job.status}. To drop a waiting job, cancel it."
                )
            report = Path(job.report)
            has_step = report.is_dir() and progress(report)["step"] is not None
            sealed_steps = completed_pipeline_steps(report) if report.is_dir() else []
            if not report.is_dir() or (not has_step and not sealed_steps):
                raise ActuatorRefusal(
                    "This run has not finished its first training steps yet, so there is nothing "
                    "to keep: cancel it to end it now, or stop and keep it once its progress shows."
                )
            if training_ended(report):
                note = (
                    "Stop and Keep came after training had ended, so it changed nothing: the "
                    "run finishes checking and saving its model as planned."
                )
                if not job.stop_requested and not job.late_stop_noted:
                    job.late_stop_noted = True
                    log_path = self.log_path(job.id)
                    already = False
                    if log_path.is_file():
                        with suppress(OSError):
                            already = note in log_path.read_text(encoding="utf-8", errors="replace")
                    if not already:
                        self._note(job, note)
                return self._shown(job)
            request_stop(job.report)
            is_multi = (report / "steps").is_dir() or (report / PIPELINE_STEPS_FILE).is_file()
            if is_multi:
                steps_dir = report / "steps"
                if steps_dir.is_dir():
                    for step_dir in sorted(steps_dir.iterdir()):
                        if (
                            step_dir.is_dir()
                            and not step_dir.name.startswith(".")
                            and not (step_dir / "receipt.json").is_file()
                        ):
                            with suppress(OSError):
                                request_stop(step_dir)
                if not job.stop_requested:
                    self._note(
                        job,
                        "Stop and Keep requested at step boundary: finishing the active step "
                        "cleanly and preserving completed step receipts.",
                    )
            job.stop_requested = True
            self._mirror(job)
            shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        return shown

    def _pause(self, job: Job) -> bool:
        """Pause a conversion (``actuator convert``'s own stop, ``POST /v0/jobs/{id}/stop``): its
        process group is sent SIGTERM once, and nothing after it, so the command finishes the step
        it is on, saves its place (its checkpoint) and ends, however long saving takes; a second
        SIGTERM would end it without saving (``convert/radlads._Run.install_signals``), so a pause
        asked again sends nothing. Refused before its first logged step (``progress.jsonl``), when
        it has no place to save, and where a process group cannot be sent a signal (Windows). The
        job ends ``paused`` (``summary.ended``) and :meth:`resume` carries it on in place. ``False``
        where it was already asked. Caller holds ``_lock``."""
        if job.status != "running" or job.stopping:
            raise ActuatorRefusal(
                "Only a running conversion can be paused: this one is "
                f"{'being cancelled' if job.stopping else job.status}."
            )
        if job.stop_requested:
            return False
        from actuator.server.summary import convert_place

        report = Path(job.report)
        # Its place is a checkpoint in any of the three folders a save leaves one in
        # (`summary.convert_place`): a save cut between its two renames is still a place.
        if not (report / "progress.jsonl").is_file() and convert_place(report) is None:
            raise ActuatorRefusal(
                "This conversion has not started training yet, so it has no place to save: cancel "
                "it to end it now, or pause it once its progress shows."
            )
        if os.name != "posix":
            raise ActuatorRefusal(
                "Pausing a conversion is not available on Windows yet. Cancel it instead: Resume "
                "carries on from the last place it saved, which it does every 30 minutes."
            )
        if job.process is not None:
            pid: int | None = job.process.pid
        elif _ours(job):
            pid = job.pid
        else:
            pid = None
        if pid is None:
            raise ActuatorRefusal(
                "Actuator cannot reach this conversion's process to pause it; cancel it instead."
            )
        try:
            os.killpg(pid, signal.SIGTERM)
        except ProcessLookupError:
            raise ActuatorRefusal("This conversion has already ended.") from None
        job.stop_requested = True
        self._mirror(job)
        return True

    def resume(self, job_id: str) -> dict[str, Any] | None:
        """Carry on a conversion that ended before its checks were done (paused, cancelled,
        failed, or ended with its computer or Actuator), in place: the same job, its number, its
        report folder and its command, run again, which continues from the last place it saved
        (``actuator convert``: the same command on the same ``--out`` continues). Its log goes on
        in the same file. Refused for any other kind (a training run resumes as a new run: a job
        of kind ``resume``), while it is queued or running, and where nothing was saved to carry
        on from (``summary.convert_resumable``)."""
        from actuator.server.summary import convert_resumable

        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind != "convert":
                raise ActuatorRefusal(
                    f"A {job.kind} job is not carried on in place; a training run resumes as a "
                    "new run (a job of kind resume naming it)."
                )
            if job.status != "finished":
                raise ActuatorRefusal(
                    f"This conversion is {job.status}; it carries on once it has ended."
                )
            if not convert_resumable(job.summary()):
                raise ActuatorRefusal(
                    "This conversion saved nothing to carry on from, or it has already "
                    "finished its checks. Start a new conversion instead."
                )
            refuse_unequipped(job.kind, dict(job.request or {}), None)
            folder = self.root / job.id
            for stale in (EXIT_NAME, REFUSAL_NAME, PROCESS_NAME):
                with suppress(FileNotFoundError):
                    (folder / stale).unlink()
            job.status, job.exit_code, job.cancelled, job.lost = "queued", None, False, False
            job.started_at = job.finished_at = None
            job.stop_requested = job.stopping = job.unended = job.late_stop_noted = False
            job.process = None
            job.pid = job.started = job.tasks = job.boot = None
            self._note(
                job, "Resumed: the same command again, carrying on from its last saved place."
            )
            job.future = self._executor.submit(self._run, job)
            self._mirror(job)
            shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        return shown

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        stop = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                if job.future is not None:
                    job.future.cancel()
                job.ephemeral_credentials = None
                job.cancelled = True
                self._not_started(job, "it was cancelled while queued")
            elif job.status == "running" and not job.stopping:
                job.stopping, stop = True, True
        if stop:
            # Said at once (cancel_requested), since the process can take a while to end.
            accepted = self.get(job_id)
            if accepted is not None:
                self.events.publish("job.updated", {"job": accepted})
            # A job taken up whose watch has not begun (every worker busy with another job) is
            # finished here, once its stop has ended its process group and nothing of it runs.
            unwatched = job.process is None and job.future is not None and job.future.cancel()
            _stop(job)
            if unwatched:
                if job.pid is not None and os.name == "posix":
                    job.unended = not _gone_after_kill(job.pid)
                self._finish_taken_up(job)
        if job.future is not None and not job.future.cancelled():
            wait([job.future], timeout=EXIT_WAIT)
        shown = self.get(job_id)
        if shown is not None:
            self.events.publish("job.updated", {"job": shown})
        return shown

    def _made_from(self, job: Job) -> list[Job]:
        """``job`` and every job made from it (:func:`_origin`), then every job made from those,
        which go with it: its exports, pushes and judgings. A run made from it (Train Again,
        Resume, a merge) is a run of its own and never among them. Caller holds ``_lock``."""
        reports = [
            (each.id, Path(each.report))
            for each in self._jobs.values()
            if isinstance(each.report, str) and Path(each.report).is_absolute()
        ]
        origins = {each.id: _origin(each, self._jobs, reports) for each in self._jobs.values()}
        going, ids = [job], {job.id}
        grew = True
        while grew:
            grew = False
            for other in self._jobs.values():
                if other.id not in ids and origins[other.id] in ids:
                    going.append(other)
                    ids.add(other.id)
                    grew = True
        return going

    def _active_dependent(self, other: Job, going_ids: set[str], going_dirs: list[Path]) -> bool:
        """Whether active job ``other`` (not itself in ``going_ids``) actively depends on any job
        or directory being removed: via ``request.job``, any resolved path in its source, nested
        request values (including ``overrides`` dicts), command, or (for ``merge``/``recipe``/
        ``generate``/``search``) its saved YAML file."""
        req = other.request or {}
        if isinstance(req.get("job"), str) and req["job"] in going_ids:
            return True
        candidates: list[str] = []
        if isinstance(other.source, str) and other.source:
            candidates.append(other.source)
        for key, value in req.items():
            if key in _NON_PATH_REQUEST_KEYS:
                continue
            _collect_strings(value, candidates)
        for token in other.command:
            if not isinstance(token, str):
                continue
            cleaned = token.split("=", 1)[1] if token.startswith("-") and "=" in token else token
            if cleaned and not cleaned.startswith("-"):
                candidates.append(cleaned)
                if "=" in cleaned:
                    rhs = cleaned.split("=", 1)[1]
                    if rhs:
                        candidates.append(rhs)
        if any(_path_in_dirs(raw, going_dirs) for raw in candidates):
            return True
        if other.kind in _YAML_SPEC_KINDS:
            yaml_paths: list[Path] = []
            for raw_yaml in (other.source, req.get("source_path")):
                if isinstance(raw_yaml, str) and raw_yaml:
                    yaml_paths.append(Path(raw_yaml).expanduser())
            saved_yaml = self.root / other.id / "source.yaml"
            if saved_yaml.exists() and saved_yaml not in yaml_paths:
                yaml_paths.append(saved_yaml)
            if not yaml_paths:
                return True
            seen_yaml: set[Path] = set()
            for yaml_path in yaml_paths:
                try:
                    resolved_yaml = yaml_path.resolve(strict=False)
                except (OSError, ValueError, RuntimeError):
                    return True
                if resolved_yaml in seen_yaml:
                    continue
                seen_yaml.add(resolved_yaml)
                yaml_strings = _scan_yaml_strings(resolved_yaml)
                if yaml_strings is None:
                    return True
                if any(
                    _path_in_dirs(raw, going_dirs, base=resolved_yaml.parent)
                    for raw in yaml_strings
                ):
                    return True
        return False

    def _keeps_inside(self, going_ids: set[str], going_dirs: list[Path]) -> Job | None:
        """A finished pipeline or resume, not itself going, whose kept model or smaller copy is
        inside a folder being removed: a resumed pipeline names the stages its first run
        finished where that run wrote them (``recipes/pipeline``), so its result lives in the
        first run's folder. Caller holds ``_lock``."""
        from actuator.server import summary

        for other in self._jobs.values():
            if (
                other.id in going_ids
                or other.kind not in ("pipeline", "resume")
                or other.status != "finished"
                or not isinstance(other.report, str)
            ):
                continue
            report = Path(other.report)
            made = summary.pipeline_artifact(report)
            kept = summary.pipeline_model(report)
            paths = ([made["path"]] if made else []) + ([str(kept[0])] if kept else [])
            if any(_path_in_dirs(raw, going_dirs) for raw in paths):
                return other
        return None

    def remove(self, job_id: str) -> bool:
        """Remove ``job_id`` and every job made from it (:meth:`_made_from`), each with its folder
        in the root: all of them, or none where one folder cannot be moved aside. An event for
        each removed. Refused (409) while the job itself, any job made from it, or another active
        job reading its files is queued or running; refused (400) for a record this server did
        not write, and for a job whose folder in the root is a link (only the person can say what
        the folder it points to holds). A report folder outside the root (a request's ``out``) is
        not the job's folder and stays, with every file in it."""
        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            going = self._made_from(job)
            going_ids = {each.id for each in going}
            if any(each.status != "finished" for each in going):
                raise NotFinished(
                    "This run cannot be removed while it, or an export or check made from it, is "
                    "queued or running: let it finish, or cancel it first."
                )
            going_dirs: list[Path] = []
            for each in going:
                going_dirs.append((self.root / each.id).resolve(strict=False))
                if isinstance(each.report, str):
                    expanded_report = Path(each.report).expanduser()
                    if expanded_report.is_absolute():
                        going_dirs.append(expanded_report.resolve(strict=False))
            for other in self._jobs.values():
                if (
                    other.id not in going_ids
                    and other.status != "finished"
                    and self._active_dependent(other, going_ids, going_dirs)
                ):
                    raise NotFinished(
                        "This run cannot be removed while another queued or running job is using "
                        "its files: let that job finish, or cancel it first."
                    )
            keeper = self._keeps_inside(going_ids, going_dirs)
            if keeper is not None:
                named_run = (
                    f"Run {keeper.run_number}"
                    if keeper.run_number is not None
                    else "the run that resumed it"
                )
                raise ActuatorRefusal(
                    f"Nothing was removed: {named_run} resumed this run, and what {named_run} "
                    "made is kept in this run's folder, so removing this run would remove it "
                    f"too. Remove {named_run} first if you no longer need it.",
                    code="in_use",
                    facts={"job": keeper.id},
                )
            for each in going:
                try:
                    named_here = str(uuid.UUID(each.id)) == each.id
                except ValueError:
                    named_here = False
                if not named_here:
                    made = "" if each is job else f", made from {job_id},"
                    raise ActuatorRefusal(
                        f"{self.root / each.id}{made} holds a job record this server did not write "
                        f"(its id {each.id!r} is not one the server makes), so nothing is removed; "
                        "delete the folder yourself if you do not need it."
                    )
                link = self.root / each.id
                if link.is_symlink():
                    raise ActuatorRefusal(
                        f"Nothing was removed: {link} is a link to {os.readlink(link)}, not a "
                        "folder this server made, so delete the link yourself if you no longer "
                        "need this run, and the folder it points to stays as it is."
                    )
            if self.before_remove is not None:
                self.before_remove([self.root / each.id for each in going])
            moved: list[tuple[Path, Path]] = []
            for each in going:
                directory = self.root / each.id
                aside = self.root / f"{REMOVING}{each.id}"
                try:
                    os.rename(directory, aside)
                except FileNotFoundError:
                    continue
                except OSError as exc:
                    stuck = []
                    for back, held in reversed(moved):
                        try:
                            os.rename(held, back)
                        except OSError as again:
                            stuck.append(f"{held} ({again.strerror or 'the system refused'})")
                    listed = (
                        "the job is" if len(going) == 1 else "the job and the jobs made from it are"
                    )
                    left = (
                        f" {', '.join(stuck)} could not be put back, so the server deletes "
                        f"{'it' if len(stuck) == 1 else 'them'} when it next starts."
                        if stuck
                        else ""
                    )
                    raise ActuatorRefusal(
                        f"{directory} could not be moved aside to be deleted "
                        f"({exc.strerror or 'the system refused'}), so nothing is "
                        f"removed and {listed} still listed. Free it, then remove the job again."
                        f"{left}"
                    ) from None
                moved.append((directory, aside))
            for each in going:
                del self._jobs[each.id]
        unfinished = []
        for _, aside in moved:
            try:
                shutil.rmtree(aside)
            except OSError as exc:
                logger.warning(
                    "%s was not wholly deleted (%s); the server deletes it when it next starts",
                    aside,
                    exc,
                )
                inside = exc.filename and str(exc.filename) != str(aside)
                where = f" at {exc.filename}" if inside else ""
                unfinished.append(f"{aside} ({exc.strerror or 'it could not be deleted'}{where})")
        for each in going:
            self.events.publish("job.removed", {"id": each.id})
        if unfinished:
            raise ActuatorRefusal(
                f"The {'job is' if len(going) == 1 else 'job and the jobs made from it are'} "
                f"removed from the list, but {'; '.join(unfinished)} could not be fully deleted; "
                "the server tries again when it next starts."
            )
        return True

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        for summary in self.jobs():
            if summary["status"] != "finished":
                self.cancel(summary["id"])
        self._executor.shutdown()
        if fcntl is None:  # Windows: unlock the byte locked at the file's start, then close
            import msvcrt

            with suppress(OSError):
                self._root_lock.seek(0)
                msvcrt.locking(self._root_lock.fileno(), msvcrt.LK_UNLCK, 1)
        self._root_lock.close()

    def _run(self, job: Job) -> None:
        from actuator.server.corpus import (
            cleanup_ephemeral_credentials,
            collect_secret_values,
            sanitize_secret_text,
            write_ephemeral_credentials_file,
        )

        try:
            from actuator.cli.launch import TASKS_PARENT_ENV
        except Exception:  # noqa: BLE001
            TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"

        note = self.before_start() if self.before_start is not None else None
        cred_dir: Path | None = None
        cred_file: Path | None = None
        secret_values: list[str] = []
        tasks: Path | None = None
        try:
            with self._lock:
                if job.status != "queued":
                    job.ephemeral_credentials = None
                    return
                job.status, job.started_at = "running", _now()
                self._mirror(job)
                shown_started = self._shown(job)
                extra_env: dict[str, str] = {}
                try:
                    if job.ephemeral_credentials:
                        secret_values = collect_secret_values(job.ephemeral_credentials)
                        cred_dir, cred_file = write_ephemeral_credentials_file(
                            job.ephemeral_credentials
                        )
                        job.ephemeral_credentials = None
                        extra_env["ACTUATOR_CREDENTIAL_FILE"] = str(cred_file)
                        extra_env["ACTUATOR_CREDENTIAL_EPHEMERAL"] = "1"
                    tasks = Path(tempfile.mkdtemp(prefix=f"{TASKS_PREFIX}{job.id}-"))
                    # Appended to by every writer (O_APPEND), so a line the server adds while the job
                    # runs (_note) is never written over by the job's own output.
                    with open(self.log_path(job.id), "ab") as log:
                        if note:
                            log.write(f"{note}\n".encode())
                            log.flush()
                        # The runner runs the command and writes down how it ended, so a server
                        # started after this one can finish the job's record (server/runner.py).
                        job.exit_file = str(self.root / job.id / EXIT_NAME)
                        job.process = subprocess.Popen(
                            [sys.executable, "-m", RUNNER, job.exit_file, *job.command],
                            stdin=subprocess.DEVNULL,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            start_new_session=(os.name == "posix"),
                            env={
                                **os.environ,
                                "PYTHONUNBUFFERED": "1",
                                "ACTUATOR_REFUSAL_FILE": str(self.refusal_path(job.id)),
                                TASKS_PARENT_ENV: str(tasks),
                                **extra_env,
                            },
                        )
                    job.pid, job.tasks = job.process.pid, str(tasks)
                    job.started, job.boot = _started(job.pid), _boot_id() or None
                    self._record_process(job)
                except OSError as exc:
                    job.ephemeral_credentials = None
                    if tasks is not None:
                        _remove_tasks(str(tasks), job.id)
                    job.started_at = None
                    safe_err = sanitize_secret_text(
                        f"its process could not be started: {type(exc).__name__}: {exc}",
                        secret_values,
                    )
                    self._not_started(job, safe_err)
                    self.events.publish("job.updated", {"job": self._shown(job)})
                    return
            self.events.publish("job.updated", {"job": shown_started})
            code = job.process.wait()
            self._runner_gone(job, recorded=self._exit_code(job), waited=code)
            if job.unended:
                self._note(job, _UNENDED)
            with self._lock:
                job.status, job.exit_code, job.finished_at = "finished", code, _now()
                # Cancelled because this server cancelled it, however the process then ended: a
                # signal's death on POSIX, taskkill's code 1 on Windows; a command that had already
                # finished (0) is not.
                job.cancelled = job.stopping and code != 0 and not job.unended
                job.lost = job.unended
                self._mirror(job)
                shown_finished = self._shown(job)
            self.events.publish("job.updated", {"job": shown_finished})
            if tasks is not None:
                _remove_tasks(str(tasks), job.id)
        finally:
            cleanup_ephemeral_credentials(cred_dir, cred_file)

    def _record_process(self, job: Job) -> None:
        target = self.root / job.id / PROCESS_NAME
        temporary = target.with_suffix(".json.tmp")
        record: dict[str, Any] = {"pid": job.pid, "started": job.started, "tasks": job.tasks}
        if job.boot:
            record["boot_id"] = job.boot
        try:
            temporary.write_text(json.dumps(record) + "\n", encoding="utf-8")
            os.replace(temporary, target)
        except OSError as exc:
            logger.warning("could not record job %s's process in %s: %s", job.id, target, exc)

    def _not_started(self, job: Job, reason: str) -> None:
        job.status, job.finished_at = "finished", _now()
        self._note(job, reason)
        self._mirror(job)

    def _note(self, job: Job, reason: str) -> None:
        try:
            with open(self.log_path(job.id), "a", encoding="utf-8") as log:
                log.write(" ".join(reason.split()) + "\n")
        except OSError:
            pass

    def _mirror(self, job: Job) -> None:
        target = self.root / job.id / "job.json"
        temporary = target.with_suffix(".json.tmp")
        try:
            temporary.write_text(
                json.dumps(job.summary(), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
            os.replace(temporary, target)
        except OSError as exc:
            logger.warning("could not record job %s in %s: %s", job.id, target, exc)
