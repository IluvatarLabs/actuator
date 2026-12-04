"""Isolated GPU job management, projects, resilient persistence, and live event pub-sub.

GPU-heavy work (training, export, strict evaluation, merge, refusal removal, search,
synthetic data generation) runs in isolated CLI subprocesses so GPU memory is freed
cleanly when a job ends and worker faults cannot take down the server.

Each job's state is mirrored atomically to ``<root>/<id>/job.json``. On startup, any
corrupt ``job.json`` is quarantined into ``<root>/corrupt/`` with a warning instead of
preventing the server from booting.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import suppress
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from actuator.data.rows import SUFFIXES
from actuator.errors import ActuatorRefusal
from actuator.recipes import named

try:
    import fcntl
except ImportError:  # Windows
    fcntl = None  # type: ignore[assignment]

#: Job kind -> CLI tokens before its source.
COMMANDS: dict[str, list[str]] = {
    "recipe": ["run"],
    "workflow": ["run-workflow"],
    "search": ["search"],
    "train": ["train", "--data"],
    "generate": ["data", "generate"],
    "export": ["export"],
    "resume": ["resume"],
    "push": ["push"],
    "eval": ["eval"],
    "merge": ["merge"],
    "abliterate": ["abliterate"],
    "data-validate": ["data", "validate"],
    "data-split": ["data", "split"],
    "data-filter": ["data", "filter"],
    "import-native-run": ["import-native-run"],
}

#: Flag that receives the server-chosen report directory (None when the command writes none).
REPORT_FLAGS: dict[str, str | None] = {kind: "--out" for kind in COMMANDS} | {
    "workflow": "--report",
    "import-native-run": "--output",
    "push": None,
    "data-validate": None,
}

FILTERED = "kept.jsonl"

SOURCE_KEYS: dict[str, str] = {
    "export": "artifact",
    "push": "artifact",
    "eval": "artifact",
    "abliterate": "model",
    "import-native-run": "artifact",
}

FOLDER_SOURCES = ("export", "push", "eval")
ROWS_KINDS = ("train", "data-validate", "data-split", "data-filter")
FORMATS = ("gguf", "torchao", "vllm", "mlx", "adapter")
AGAIN_KINDS = ("train", "recipe")
DOORS = ("merge", "abliterate")
BY_JOB = ("export", "push")
RUNS = (
    "train",
    "recipe",
    "resume",
    "search",
    "workflow",
    "merge",
    "abliterate",
    "import-native-run",
)
PROJECT_LIMIT = 80

OPTIONS: dict[str, dict[str, Any]] = {
    "train": {
        "model": "--model",
        "goal": "--goal",
        "mode": {name: f"--{name}" for name in named.modes()},
        "recipe": {name: f"--recipe={name}" for name in named.available()},
        "reward": "--reward",
        "teacher": "--teacher",
        "eval": "--eval",
        "gpus": "--gpus",
        "dev": "--dev",
        "unseen": "--unseen",
        "engine": "--engine",
        "export": "--export",
        "preserve_kl": "--preserve-kl",
        "adaptive_kl": "--adaptive-kl",
        "adaptive_entropy": "--adaptive-entropy",
        "replay_mix": "--replay-mix",
        "judge": "--judge",
    },
    "export": {
        "converter": "--converter",
        "ollama": "--ollama",
        "quant": "--quant",
        "bits": "--bits",
        "group_size": "--group-size",
        "method": "--method",
        "base": "--base",
        "dtype": "--dtype",
    },
    "generate": {
        "documents": "--documents",
        "best_of": "--best-of",
        "reward": "--reward",
    },
    "push": {
        "repo": "--repo",
        "commit_message": "--commit-message",
    },
    "eval": {
        "data": "--data",
        "against": "--against",
        "tokenizer": "--tokenizer",
        "device": "--device",
        "dtype": "--dtype",
        "max_new_tokens": "--max-new-tokens",
        "batch_size": "--batch-size",
    },
    "merge": {"data": "--data"},
    "abliterate": {"data": "--data"},
    "data-validate": {"method": "--method", "model": "--model"},
    "data-split": {
        "method": "--method",
        "seed": "--seed",
        "dev": "--dev",
        "unseen": "--unseen",
        "near_duplicates": "--near-duplicates",
    },
    "data-filter": {"model": "--model", "reward": "--reward", "samples": "--samples"},
    "import-native-run": {
        "host": "--host",
        "input_model": "--input-model",
        "input_tokenizer": "--input-tokenizer",
        "artifact_kind": "--artifact-kind",
        "tokenizer": "--tokenizer",
        "reason": "--reason",
        "budget_seconds": "--budget-seconds",
    },
}

LISTS: dict[str, dict[str, str]] = {
    "eval": {"task": "--task"},
}

SWITCHES: dict[str, dict[str, str]] = {
    "train": {
        "fsdp_offload": "--fsdp-offload",
        "verbose": "--verbose",
        "full_finetuning": "--full-finetuning",
        "no_eval": "--no-eval",
        "verify_export": "--verify-export",
        "strict_gate": "--strict-gate",
        "early_stop": "--early-stop",
        "canary": "--canary",
    },
    "generate": {
        "pairs": "--pairs",
    },
    "export": {
        "imatrix": "--imatrix",
        "export_anyway": "--export-anyway",
        "no_judge": "--no-judge",
    },
    "push": {
        "private": "--private",
        "export_anyway": "--export-anyway",
    },
    "eval": {
        "no_thinking": "--no-thinking",
    },
}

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
)
LATER_KEYS: dict[str, Any] = {"request": None}
OPTIONAL_KEYS: dict[str, Any] = {
    "lost": False,
    "stop_requested": False,
    "project": None,
    "again_from": None,
}

LOG_NAME = "stdout.log"
REFUSAL_NAME = "refusal.json"
LOCK_NAME = ".serve.lock"
REMOVING = ".removing-"
QUARANTINE_DIR = "corrupt"
EXIT_WAIT = 5.0
KEEPS = ("train", "recipe", "resume")

logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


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


_CONTROL_KEYS = frozenset(
    {"preserve_kl", "adaptive_kl", "adaptive_entropy", "replay_mix", "early_stop", "safety"}
)
_GENERATE_BODY_KEYS = frozenset(
    {
        "kind",
        "project",
        "again_from",
        "out",
        "documents",
        "source_path",
        "source_text",
        "source_name",
        "backend",
        "model",
        "endpoint",
        "max_new_tokens",
        "count",
        "max_examples",
        "samples",
        "seed",
        "best_of",
        "reward",
        "pairs",
    }
)
_GENERATE_SPEC_KEYS = frozenset(
    {"backend", "model", "endpoint", "prompts", "samples", "seed", "max_new_tokens"}
)
_GENERATE_COUNT_ALIASES = frozenset({"count", "max_examples"})
DEFAULT_GENERATE_MAX_NEW_TOKENS = 512


def _validate_positive_int(name: str, value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int) or value < 1:
        raise ActuatorRefusal(f"{name} must be a positive integer, not {value!r}")
    return value


def _train_control_options(body: dict[str, Any]) -> list[str]:
    """Translate an optional nested ``control`` mapping into ``actuator train`` CLI flags."""
    raw = body.get("control")
    if raw is None:
        return []
    if not isinstance(raw, dict):
        raise ActuatorRefusal("control must be a JSON object of control settings")
    unknown = sorted(set(raw) - _CONTROL_KEYS)
    if unknown:
        raise ActuatorRefusal(
            f"Unknown control key(s) {unknown}; accepted keys are {sorted(_CONTROL_KEYS)}"
        )

    flags: list[str] = []

    def _num(key: str, val: Any, nested_keys: tuple[str, ...]) -> float | None:
        if val is None or val is False:
            return None
        if isinstance(val, dict):
            for nk in nested_keys:
                if nk in val and val[nk] is not None:
                    val = val[nk]
                    break
            else:
                raise ActuatorRefusal(f"control.{key} needs a numeric value")
        if isinstance(val, bool) or not isinstance(val, (int, float)):
            raise ActuatorRefusal(f"control.{key} must be a number, not {val!r}")
        return float(val)

    if body.get("preserve_kl") is None and "preserve_kl" in raw:
        val = _num("preserve_kl", raw["preserve_kl"], ("kl_coef", "beta"))
        if val is not None:
            flags += ["--preserve-kl", str(val)]

    if body.get("adaptive_kl") is None and "adaptive_kl" in raw:
        val = _num("adaptive_kl", raw["adaptive_kl"], ("target",))
        if val is not None:
            flags += ["--adaptive-kl", str(val)]

    if body.get("adaptive_entropy") is None and "adaptive_entropy" in raw:
        val = _num("adaptive_entropy", raw["adaptive_entropy"], ("target", "floor"))
        if val is not None:
            flags += ["--adaptive-entropy", str(val)]

    if body.get("replay_mix") is None and raw.get("replay_mix") is not None:
        rm = raw["replay_mix"]
        if isinstance(rm, dict):
            ds = rm.get("dataset") or rm.get("replay_dataset") or rm.get("path")
            ratio = rm.get("ratio") or rm.get("replay_ratio")
            if not isinstance(ds, str) or not ds.strip() or ratio is None:
                raise ActuatorRefusal(
                    "control.replay_mix needs 'PATH:RATIO' (e.g. 'general.jsonl:0.1')"
                )
            rm = f"{ds.strip()}:{ratio}"
        if not isinstance(rm, str) or not rm.strip():
            raise ActuatorRefusal(
                "control.replay_mix must be a 'PATH:RATIO' string (e.g. 'general.jsonl:0.1')"
            )
        flags += ["--replay-mix", rm.strip()]

    if not body.get("early_stop") and "early_stop" in raw:
        es = raw["early_stop"]
        if isinstance(es, dict):
            flags.append("--early-stop")
        elif isinstance(es, bool):
            if es:
                flags.append("--early-stop")
        elif es is not None:
            raise ActuatorRefusal(f"control.early_stop must be true or false, not {es!r}")

    if "safety" in raw and raw["safety"] is not None:
        safety = raw["safety"]
        if not isinstance(safety, (bool, dict)):
            raise ActuatorRefusal(f"control.safety must be true, false, or an object, not {safety!r}")

    return flags


def _normalize_generate_request(
    body: dict[str, Any], folder: Path
) -> tuple[str, str | None]:
    """Validate and normalize a ``generate`` job into ``(spec_path, spec_yaml_text)``."""
    import yaml

    from actuator.recipes.data import GenerateSpec
    from actuator.recipes.schema import _problems

    unknown_body = sorted(set(body) - _GENERATE_BODY_KEYS)
    if unknown_body:
        raise ActuatorRefusal(
            f"Unknown generate field(s) {unknown_body}; accepted fields are "
            f"{sorted(_GENERATE_BODY_KEYS - {'kind'})}"
        )

    docs_val = body.get("documents")
    if docs_val is not None:
        docs_path = Path(str(docs_val)).expanduser()
        if not docs_path.exists():
            raise ActuatorRefusal(f"documents {docs_val!r} is not a path this server can read")

    for alias in _GENERATE_COUNT_ALIASES:
        if body.get(alias) is not None:
            _validate_positive_int(alias, body[alias])

    path = body.get("source_path")
    raw_text = body.get("source_text")
    if path is not None and raw_text is not None:
        raise ActuatorRefusal("give at most one of source_path and source_text")

    if path is not None:
        resolved = Path(str(path))
        if not resolved.is_file():
            raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
        return str(resolved.resolve()), None

    if raw_text is not None:
        if not isinstance(raw_text, str):
            raise ActuatorRefusal("source_text must be a YAML string")
        try:
            parsed = yaml.safe_load(raw_text)
        except yaml.YAMLError as exc:
            raise ActuatorRefusal(f"Invalid generation spec YAML: {exc}") from None
        if not isinstance(parsed, dict):
            raise ActuatorRefusal("generation spec must be a YAML mapping (key: value object)")
        spec_dict = dict(parsed)
        unknown_spec = sorted(set(spec_dict) - _GENERATE_SPEC_KEYS - _GENERATE_COUNT_ALIASES)
        if unknown_spec:
            raise ActuatorRefusal(
                f"Unknown generation spec key(s) {unknown_spec}; accepted keys are "
                f"{sorted(_GENERATE_SPEC_KEYS | _GENERATE_COUNT_ALIASES)}"
            )
        for alias in _GENERATE_COUNT_ALIASES:
            if alias in spec_dict:
                val = spec_dict.pop(alias)
                if val is not None:
                    _validate_positive_int(alias, val)
        if spec_dict.get("max_new_tokens") is None:
            spec_dict["max_new_tokens"] = (
                body.get("max_new_tokens")
                if body.get("max_new_tokens") is not None
                else DEFAULT_GENERATE_MAX_NEW_TOKENS
            )
    else:
        if docs_val is None:
            raise ActuatorRefusal(
                "give source_path, source_text, or documents (with model) to generate examples"
            )
        model = body.get("model")
        if not isinstance(model, str) or not model.strip():
            raise ActuatorRefusal("give model, the local Ollama or transformers model to generate examples")
        spec_dict = {
            "backend": body.get("backend") or "ollama",
            "model": model.strip(),
            "max_new_tokens": (
                body.get("max_new_tokens")
                if body.get("max_new_tokens") is not None
                else DEFAULT_GENERATE_MAX_NEW_TOKENS
            ),
        }
        if body.get("endpoint") is not None:
            spec_dict["endpoint"] = body["endpoint"]
        if body.get("samples") is not None:
            spec_dict["samples"] = body["samples"]
        if body.get("seed") is not None:
            spec_dict["seed"] = body["seed"]

    try:
        validated = GenerateSpec(**spec_dict)
    except ValueError as exc:
        if hasattr(exc, "errors"):
            problems = "; ".join(f"{p.path}: {p.message}" for p in _problems(exc))  # type: ignore[arg-type]
        else:
            problems = str(exc)
        raise ActuatorRefusal(f"Invalid generation spec: {problems}") from None

    dump_data = validated.model_dump(mode="json")
    if not dump_data.get("prompts"):
        dump_data.pop("prompts", None)
    rendered = yaml.safe_dump(dump_data, sort_keys=False)
    return str(folder / "source.yaml"), rendered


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
    if weights is not None:
        if not isinstance(weights, list) or not all(
            isinstance(w, (int, float)) and not isinstance(w, bool) for w in weights
        ):
            raise ActuatorRefusal(
                "mix_weights lists one number per dataset, in order, for example [0.7, 0.3]"
            )
        options.append("--mix-weights=" + ",".join(str(w) for w in weights))
    return options


def command_words(kind: str, body: dict[str, Any]) -> list[str]:
    """CLI words before the source argument for ``kind``."""
    words = list(COMMANDS[kind])
    if kind == "export":
        fmt = body.get("format") or "gguf"
        if fmt not in FORMATS:
            raise ActuatorRefusal(f"format {fmt!r} is not one of {list(FORMATS)}")
        words.append(f"--{fmt}")
    return words


def job_request(
    kind: str, body: dict[str, Any], folder: Path
) -> tuple[str | None, str | None, list[str]]:
    """Validate and resolve ``(source, pasted_text, flags)`` for a job request."""
    source_key = SOURCE_KEYS.get(kind)
    is_folder = kind in FOLDER_SOURCES
    is_rows = kind in ROWS_KINDS

    if source_key is not None:
        raw = body.get(source_key)
        if not raw or not isinstance(raw, str):
            raise ActuatorRefusal(f"give {source_key}, the model path or identifier for {kind}")
        if is_folder:
            resolved = Path(raw).expanduser()
            if not resolved.is_dir():
                raise ActuatorRefusal(f"{source_key} {raw!r} is not a directory this server can read")
            source: str | None = str(resolved.resolve())
        else:
            candidate = Path(raw).expanduser()
            source = str(candidate.resolve()) if candidate.exists() else raw
        text: str | None = None
    elif kind == "generate":
        source, text = _normalize_generate_request(body, folder)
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
        if path is not None and not Path(path).is_file():
            raise ActuatorRefusal(f"source_path {path!r} is not a file this server can read")
        suffix = train_suffix(body.get("source_name")) if is_rows else ".yaml"
        pasted = folder / f"source{suffix}"
        source = (
            str(pasted)
            if text is not None
            else str(hub)
            if hub is not None
            else str(Path(path).resolve())
        )

    options: list[str] = []
    for name, flag in OPTIONS.get(kind, {}).items():
        value = body.get(name)
        if isinstance(flag, dict) and value is not None:
            if value not in flag:
                raise ActuatorRefusal(f"{name} {value!r} is not one of {sorted(flag)}")
            options.append(flag[value])
        elif value is not None:
            options += [flag, str(value)]

    for name, flag in LISTS.get(kind, {}).items():
        values = body.get(name)
        if values is not None:
            if not isinstance(values, list) or not all(isinstance(v, str) and v for v in values):
                raise ActuatorRefusal(f"{name} must be a list of non-empty strings")
            for item in values:
                options += [flag, item]

    for name, flag in SWITCHES.get(kind, {}).items():
        value = body.get(name)
        if value not in (None, True, False):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        if value:
            options.append(flag)

    if kind == "train":
        named.compose([name for name in (body.get("mode"), body.get("recipe")) if name])
        options += named.override_argv(body.get("overrides") or {})
        if body.get("columns"):
            options.append(columns_flag(body["columns"]))
        options += _train_options(body)
        options += _train_control_options(body)

    return source, text, options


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
    process: subprocess.Popen | None = field(default=None, repr=False)
    future: Future | None = field(default=None, repr=False)
    stopping: bool = field(default=False, repr=False)

    def summary(self) -> dict[str, Any]:
        summary = {key: getattr(self, key) for key in SUMMARY_KEYS}
        for key, unset in OPTIONAL_KEYS.items():
            value = getattr(self, key)
            if value != unset:
                summary[key] = value
        if self.status == "running" and self.kind in KEEPS:
            with suppress(Exception):
                from actuator.cli.launch import trains_to_end

                if trains_to_end(self.report):
                    summary["trains_to_end"] = True
        return summary


def _derive_project(job: Job) -> str:
    """Stable project name for a job when no explicit project was set."""
    if job.project:
        return job.project
    req = job.request or {}
    if isinstance(req.get("project"), str) and req["project"].strip():
        return re.sub(r"\s+", " ", req["project"]).strip()[:PROJECT_LIMIT]
    name = req.get("source_name") or req.get("source_hub") or req.get("source_path")
    if isinstance(name, str) and name.strip():
        stem = Path(name.split("@")[0]).stem
        if stem and stem != "source":
            return stem[:PROJECT_LIMIT]
    if job.source:
        stem = Path(job.source.split("@")[0]).stem
        if stem and stem != "source":
            return stem[:PROJECT_LIMIT]
    return "Default Project"


def _stop(job: Job) -> None:
    """Terminate a job's process group with graceful wait before SIGKILL."""
    try:
        from actuator.cli.launch import STOP_GRACE
    except Exception:
        STOP_GRACE = 10.0

    if job.process is None:
        return
    pid = job.process.pid
    if os.name == "posix":
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGTERM)
        deadline = time.monotonic() + STOP_GRACE
        while time.monotonic() < deadline:
            try:
                os.killpg(pid, 0)
            except (ProcessLookupError, PermissionError):
                break
            time.sleep(0.05)
        with suppress(ProcessLookupError, PermissionError):
            os.killpg(pid, signal.SIGKILL)
    else:
        with suppress(OSError):
            job.process.terminate()
        with suppress(subprocess.TimeoutExpired):
            job.process.wait(timeout=STOP_GRACE)
        with suppress(OSError):
            job.process.kill()
    if job.future is not None:
        wait([job.future], timeout=EXIT_WAIT)


def _remove_tasks(tasks: Path) -> None:
    try:
        if any(tasks.iterdir()):
            with suppress(Exception):
                from actuator.cli.launch import remove_task_containers

                remove_task_containers(tasks)
        shutil.rmtree(tasks)
    except OSError as exc:
        logger.warning("could not remove the job's task folder %s: %s", tasks, exc)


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


class JobStore:
    """In-memory job registry mirrored atomically to disk, resilient to corrupt records."""

    def __init__(self, root: str | Path, *, max_jobs: int = 1) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        lock_path = self.root / LOCK_NAME
        if fcntl is not None:
            self._root_lock = open(lock_path, "a+")  # noqa: SIM115 - held until close()
            try:
                fcntl.flock(self._root_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
            except BlockingIOError:
                self._root_lock.close()
                raise RootInUse(
                    f"{self.root} is in use by another `actuator serve`; stop that server, or "
                    "pass another --root"
                ) from None
            with suppress(OSError):
                self._root_lock.seek(0)
                self._root_lock.truncate()
                self._root_lock.write(f"{os.getpid()}\n")
                self._root_lock.flush()
        else:
            # Windows fallback: detect live PID in lockfile and overwrite stale dead-PID lockfiles.
            if lock_path.is_file():
                with suppress(OSError, ValueError):
                    existing_pid = int(lock_path.read_text(encoding="utf-8").strip())
                    if existing_pid > 0 and existing_pid != os.getpid():
                        try:
                            os.kill(existing_pid, 0)
                        except OSError:
                            pass
                        else:
                            raise RootInUse(
                                f"{self.root} is in use by another `actuator serve` "
                                f"(pid {existing_pid}); stop that server, or pass another --root"
                            )
            self._root_lock = open(lock_path, "w", encoding="utf-8")  # noqa: SIM115
            self._root_lock.write(f"{os.getpid()}\n")
            self._root_lock.flush()

        self.admission_lock = threading.RLock()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self.quarantined: list[dict[str, str]] = []
        self.events = EventBus()

        for leftover in self.root.glob(f"{REMOVING}*"):
            try:
                shutil.rmtree(leftover)
            except OSError as exc:
                logger.warning("could not delete %s left by removal (%s)", leftover, exc)

        self._load_recorded()
        self._executor = ThreadPoolExecutor(max_workers=max_jobs)
        self.before_start: Callable[[], str | None] | None = None

    def _quarantine(self, job_dir: Path, reason: str) -> None:
        """Move a corrupt job directory into ``<root>/corrupt/`` instead of crashing boot."""
        quarantine_root = self.root / QUARANTINE_DIR
        quarantine_root.mkdir(parents=True, exist_ok=True)
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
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
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._quarantine(parent, f"{type(exc).__name__}: {exc}")
                continue
            if job.status != "finished":
                job.status, job.exit_code, job.lost = "finished", None, True
                if job.started_at is None:
                    self._note(job, "the server stopped while it was queued")
                self._mirror(job)
            self._jobs[job.id] = job

    def log_path(self, job_id: str) -> Path:
        return self.root / job_id / LOG_NAME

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
            staged: list[tuple[Job, Path, Path]] = []
            try:
                for job in members:
                    prev = job.project
                    job.project = new
                    target = self.root / job.id / "job.json"
                    tmp = target.with_suffix(".json.rename.tmp")
                    tmp.write_text(
                        json.dumps(job.summary(), indent=2, sort_keys=True) + "\n",
                        encoding="utf-8",
                    )
                    job.project = prev
                    staged.append((job, tmp, target))
            except OSError as exc:
                for _, tmp, _ in staged:
                    tmp.unlink(missing_ok=True)
                raise ActuatorRefusal(f"Could not rename project {name!r}: {exc}") from None
            for job, tmp, target in staged:
                os.replace(tmp, target)
                job.project = new
        self.events.publish("project.renamed", {"from": name, "to": new})
        return {"name": new, "previous": name, "count": len(members)}

    def door_model(self, job_id: str) -> str:
        """Locate the saved model directory of a finished job (export, adapter, merge, or abliterate)."""
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                raise ActuatorRefusal(f"no job {job_id}")
            if job.status != "finished":
                raise ActuatorRefusal(f"job {job_id} is {job.status}, not finished")
            report = Path(job.report)
        candidates = []
        receipt_path = report / "receipt.json"
        if receipt_path.is_file():
            with suppress(OSError, ValueError):
                receipt = json.loads(receipt_path.read_text(encoding="utf-8"))
                export_path = (receipt.get("export") or {}).get("path")
                if export_path:
                    candidates.append(Path(export_path))
                adapter_path = (receipt.get("export") or {}).get("adapter_path") or (
                    receipt.get("training") or {}
                ).get("adapter_path")
                if adapter_path:
                    candidates.append(Path(adapter_path))
        candidates.extend(
            [
                report / "adapter",
                report / "export-native",
                report / "model",
                report,
            ]
        )
        for path in candidates:
            if path.is_dir() and (
                (path / "adapter_config.json").is_file() or (path / "config.json").is_file()
            ):
                return str(path.resolve())
        raise ActuatorRefusal(
            f"job {job_id} has no saved model or adapter directory in {report}"
        )

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(j.status != "finished" for j in self._jobs.values())

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        kind = body.get("kind")
        if kind not in COMMANDS:
            raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(COMMANDS)}")
        proj = project_name(body.get("project"))
        again_from = body.get("again_from")
        if again_from is not None and not isinstance(again_from, str):
            raise ActuatorRefusal("again_from must be a job id string")
        job_id = str(uuid.uuid4())
        directory = self.root / job_id

        # Support targeting a merge/abliterate/train job by id for export/push.
        resolved_body = dict(body)
        if kind in BY_JOB and not resolved_body.get("artifact") and resolved_body.get("job"):
            resolved_body["artifact"] = self.door_model(str(resolved_body["job"]))

        if kind == "resume":
            source, text, options = None, None, []
        else:
            source, text, options = job_request(kind, resolved_body, directory)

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
            report = directory / "report"

        request = {key: value for key, value in resolved_body.items() if key != "source_text"}
        try:
            directory.mkdir()
            if text is not None and source is not None:
                Path(source).write_text(text, encoding="utf-8")
            with self.admission_lock, self._lock:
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
                job = Job(
                    job_id,
                    kind,
                    str(report),
                    source or str(resolved_body.get("documents") or ""),
                    command,
                    _now(),
                    project=proj,
                    again_from=again_from,
                    request=request,
                )
                job.future = self._executor.submit(self._run, job)
                self._jobs[job_id] = job
                self._mirror(job)
                shown = self._shown(job)
        except BaseException:
            if job_id not in self._jobs:
                shutil.rmtree(directory, ignore_errors=True)
            raise
        self.events.publish("job.created", {"job": shown})
        return shown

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
        return job.report

    def stop(self, job_id: str) -> dict[str, Any] | None:
        from actuator.cli.launch import request_stop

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
            if not Path(job.report).is_dir():
                raise ActuatorRefusal(
                    "This job has not started its run yet, so there is no model to keep. To end "
                    "it, cancel it."
                )
            request_stop(job.report)
            job.stop_requested = True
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
                job.cancelled = True
                self._not_started(job, "it was cancelled while queued")
            elif job.status == "running" and not job.stopping:
                job.stopping, stop = True, True
        if stop:
            _stop(job)
        if job.future is not None:
            wait([job.future], timeout=EXIT_WAIT)
        shown = self.get(job_id)
        if shown is not None:
            self.events.publish("job.updated", {"job": shown})
        return shown

    def remove(self, job_id: str) -> bool:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            if any(j.status != "finished" for j in self._jobs.values()):
                raise NotFinished(
                    "Runs are removed while nothing is queued or running: let what is running "
                    "end, or cancel it, then remove this one."
                )
            try:
                named_here = str(uuid.UUID(job.id)) == job.id
            except ValueError:
                named_here = False
            if not named_here:
                raise ActuatorRefusal(
                    f"{self.root / job.id} holds a job record this server did not write (its id "
                    f"{job.id!r} is not one the server makes), so nothing is removed; delete the "
                    "folder yourself if you do not need it."
                )
            directory = self.root / job.id
            aside: Path | None = self.root / f"{REMOVING}{job.id}"
            try:
                os.rename(directory, aside)
            except FileNotFoundError:
                aside = None
            except OSError as exc:
                raise ActuatorRefusal(
                    f"{directory} could not be deleted ({exc.strerror or exc}), so the job is "
                    "still listed. Free it, then remove the job again."
                ) from None
            del self._jobs[job_id]
        if aside is not None:
            try:
                shutil.rmtree(aside)
            except OSError as exc:
                logger.warning(
                    "%s was not wholly deleted (%s); the server deletes it when it next starts",
                    aside,
                    exc,
                )
                where = f" at {exc.filename}" if exc.filename else ""
                raise ActuatorRefusal(
                    f"The run is removed from the list, but its folder {aside} could not be fully "
                    f"deleted ({exc.strerror or exc}{where}); the server tries again when it next "
                    "starts."
                ) from None
        self.events.publish("job.removed", {"id": job_id})
        return True

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        for summary in self.jobs():
            if summary["status"] != "finished":
                self.cancel(summary["id"])
        self._executor.shutdown()
        self._root_lock.close()

    def _run(self, job: Job) -> None:
        try:
            from actuator.cli.launch import TASKS_PARENT_ENV
        except Exception:
            TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"

        note = self.before_start() if self.before_start is not None else None
        with self._lock:
            if job.status != "queued":
                return
            job.status, job.started_at = "running", _now()
            self._mirror(job)
            shown_started = self._shown(job)
            tasks: Path | None = None
            try:
                tasks = Path(tempfile.mkdtemp(prefix="actuator-job-"))
                with open(self.log_path(job.id), "wb") as log:
                    if note:
                        log.write(f"{note}\n".encode())
                        log.flush()
                    job.process = subprocess.Popen(
                        job.command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=(os.name == "posix"),
                        env={
                            **os.environ,
                            "PYTHONUNBUFFERED": "1",
                            "ACTUATOR_REFUSAL_FILE": str(self.refusal_path(job.id)),
                            TASKS_PARENT_ENV: str(tasks),
                        },
                    )
            except OSError as exc:
                if tasks is not None:
                    _remove_tasks(tasks)
                job.started_at = None
                self._not_started(
                    job, f"its process could not be started: {type(exc).__name__}: {exc}"
                )
                self.events.publish("job.updated", {"job": self._shown(job)})
                return
        self.events.publish("job.updated", {"job": shown_started})
        code = job.process.wait()
        with self._lock:
            job.status, job.exit_code, job.finished_at = "finished", code, _now()
            job.cancelled = job.stopping and code < 0
            self._mirror(job)
            shown_finished = self._shown(job)
        self.events.publish("job.updated", {"job": shown_finished})
        if tasks is not None:
            _remove_tasks(tasks)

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
