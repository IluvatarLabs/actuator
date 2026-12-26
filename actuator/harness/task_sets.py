"""Harbor task sets on the Hub or in a folder: download them, and read what their tasks declare."""

from __future__ import annotations

import functools
import importlib.util
import os
import re
import stat
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Any

from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
from actuator.errors import ActuatorRefusal
from actuator.harness.contracts import read_task_toml
from actuator.harness.qualify import MIN_SPLIT_FAMILIES, describe_family_key, infer_task_families
from actuator.io.atomic import atomic_write_bytes, atomic_write_text
from actuator.recipes.contracts import CompatFinding, refuse, warn
from actuator.recipes.pipeline import looks_like_local_dataset_path
from actuator.recipes.schema import hub_source

OFFLINE_TASK_SET = (
    "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa"
)
# Data that is no task set: other environments, rows of an earlier step, a folder to come.
_NO_SET = ("harbor:", "vf:", "env:", "$", "local:__")
_ONLINE_MODES = ("public", "allowlist")
_ONLY_TASK_FILES = ("task.toml", "*/task.toml", "**/task.toml")
_COMMIT = re.compile(r"[0-9a-f]{40}")


@dataclass(frozen=True)
class TaskSetScan:
    spec: str
    n_tasks: int
    internet_tasks: tuple[tuple[str, str], ...]
    family_key: str  # in plain words, for messages
    n_families: int

    @property
    def offline_count(self) -> int:
        return self.n_tasks - len(self.internet_tasks)


def cache_folder(name: str) -> Path:
    base = os.environ.get("XDG_CACHE_HOME")
    return (Path(base) if base else Path.home() / ".cache") / "actuator" / name


def _without_links(snapshot: Path, repo: str) -> Path:
    files = [p for p in sorted(snapshot.rglob("*")) if not p.is_dir()]
    if not any(p.is_symlink() for p in files):
        return snapshot
    own_cache = snapshot.resolve().parent.parent
    copy = cache_folder("task-sets") / repo.replace("/", "--") / snapshot.name
    for path in files:
        name = path.relative_to(snapshot)
        real = path.resolve()
        if not real.is_relative_to(own_cache) or not real.is_file():
            raise ActuatorRefusal(
                f"The downloaded task set {repo!r} holds a link that points outside its own "
                f"cache folder ({name.as_posix()}). Nothing was run."
            )
        info = real.stat()
        dest = copy / name
        if not dest.is_file() or dest.stat().st_size != info.st_size:
            atomic_write_bytes(dest, real.read_bytes(), mode=stat.S_IMODE(info.st_mode))
    return copy


def _download(
    repo: str, revision: str | None, only: Sequence[str] | None = None
) -> tuple[Path, bool]:
    from huggingface_hub import is_offline_mode, snapshot_download

    fetch = functools.partial(
        snapshot_download, repo, repo_type="dataset", revision=revision, allow_patterns=only
    )
    unreachable = None
    if not is_offline_mode():
        try:
            return Path(fetch()), True
        except Exception as exc:
            unreachable = exc
    try:
        return Path(fetch(local_files_only=True)), False
    except Exception as exc:
        raise unreachable or exc from None


def fetch_hub_task_set(repo: str, revision: str | None) -> Path:
    snapshot, asked_hub = _download(repo, revision)
    done = cache_folder("task-sets") / f"{repo.replace('/', '--')}--{snapshot.name}.complete"
    if not done.is_file():
        tasks = [p.parent for p in snapshot.rglob("task.toml")]
        whole = sum((t / "tests").is_dir() for t in tasks)
        if not asked_hub and whole != len(tasks):
            raise ActuatorRefusal(
                f"The task set {repo} is not fully downloaded on this computer ({whole} of "
                f"{len(tasks)} tasks complete in the local cache). Connect to the internet once to "
                "download all of it; after that it works offline. Nothing was run.",
                code="task_set_incomplete",
            )
        if asked_hub and tasks:
            atomic_write_text(done, f"{repo}@{snapshot.name}\n")
    return _without_links(snapshot, repo)


def _resolve_task_root(
    spec: str, *, scan_only: bool = False
) -> tuple[Path | None, str, str | None]:
    named = spec.strip().removeprefix("harbor:")
    named = (named if scan_only else named.removeprefix("local:")).strip()
    if not named:
        raise ActuatorRefusal(
            "A Harbor task set must name a folder or a Hub dataset. Nothing was run."
        )
    folder = Path(named).expanduser()
    if folder.is_dir():
        return folder, "", None
    if scan_only and named.startswith(("/", "./", "../", "~")):
        raise ActuatorRefusal(f"Harbor task folder {named!r} does not exist. Nothing was run.")
    if not scan_only and (spec.startswith("local:") or looks_like_local_dataset_path(named)):
        raise ActuatorRefusal(f"Harbor task directory does not exist: {folder.resolve()}.")
    repo, revision = hub_source(named)
    return None, repo, revision


def task_folders(spec: str) -> list[Path]:
    folder, repo, revision = _resolve_task_root(spec)
    found = discover_harbor_tasks(folder or fetch_hub_task_set(repo, revision))
    if not found:
        raise ActuatorRefusal(f"No Harbor tasks (containing task.toml) found in {spec!r}.")
    return found


def task_internet_reason(config: Mapping[str, Any]) -> str | None:
    for section in ("environment", "agent", "verifier", "verifier.environment"):
        found: Any = config
        for name in section.split("."):
            found = found.get(name) if isinstance(found, Mapping) else None
        if not isinstance(found, Mapping):
            continue
        mode = found.get("network_mode")
        if isinstance(mode, str) and mode.strip().lower() in _ONLINE_MODES:
            return f"[{section}] network_mode = {mode.strip().lower()!r}"
        has_switch = section.endswith("environment") and mode is None
        if has_switch and found.get("allow_internet") is True:
            return f"[{section}] allow_internet = true"
    return None


def split_internet_tasks(task_dirs: Sequence[Path]) -> tuple[list[Path], list[tuple[str, str]]]:
    asked = {Path(path): task_internet_reason(read_task_toml(path)) for path in task_dirs}
    offline = [path for path, reason in asked.items() if reason is None]
    return offline, [(path.name, reason) for path, reason in asked.items() if reason]


def _hub_task_files(spec: str, repo: str, revision: str | None) -> Path:
    if importlib.util.find_spec("huggingface_hub") is None:
        raise ActuatorRefusal(
            f"Reading the Hub task set {spec!r} needs huggingface_hub, which is not installed. "
            "Nothing was run."
        )
    try:
        return _without_links(_download(repo, revision, _ONLY_TASK_FILES)[0], repo)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not read the task.toml files of the Hub task set {spec!r} (not reachable "
            f"and not in the local cache): {type(exc).__name__}: {str(exc).rstrip('.')}. Nothing "
            "was run."
        ) from None


def _named_sets(step: Any) -> Iterator[str]:
    named = [step.options.dataset, step.options.environment]
    named += [step.t.environment, step.t.dataset] if step.trains else []
    for name in map(str, filter(None, named)):
        plain = step.kind in ("verifier_hygiene", "qualify") and not name.startswith(_NO_SET)
        if name.startswith("harbor:") or plain:
            yield name if name.startswith("harbor:") else f"harbor:{name}"


def problems(asked: Any) -> Iterator[CompatFinding]:
    readers: dict[str, list[Any]] = {}
    for step in asked.steps if asked.looks_up else ():
        if step.kind != "task_synth":
            for name in dict.fromkeys(_named_sets(step)):
                readers.setdefault(name, []).append(step)
    for name, steps in readers.items():
        ids = tuple(s.id for s in steps if s.id)
        said = f"`{name.removeprefix('harbor:')}`"
        try:
            scan = scan_harbor_task_set(name)
        except ActuatorRefusal as exc:
            why = str(exc).removesuffix("Nothing was run.").strip()
            msg = refuse("task_set_unreadable", why, "Name a folder of tasks, or a Hub set.")
            yield replace(msg, stage_ids=ids)
            continue
        closed = any(s.harnesses or s.block.agent_tasks for s in steps)
        if closed and scan.internet_tasks and not scan.offline_count:
            msg = refuse(
                "task_set_needs_internet",
                f"All {scan.n_tasks} tasks of {said} need the internet, and containers have "
                f"none ({scan.internet_tasks[0][1]}).",
                f"Name a set whose tasks need none, such as `{OFFLINE_TASK_SET}`.",
            )
            yield replace(msg, stage_ids=ids)
        elif closed and scan.internet_tasks:
            msg = warn(
                "task_set_internet_tasks_left_out",
                f"{len(scan.internet_tasks)} of {scan.n_tasks} tasks of {said} need the "
                f"internet and are left out; {scan.offline_count} remain.",
                "Nothing to do, if those are enough.",
            )
            yield replace(msg, stage_ids=ids)
        if any(s.kind == "qualify" for s in steps) and 0 < scan.n_families < MIN_SPLIT_FAMILIES:
            msg = refuse(
                "too_few_task_families",
                f"The {scan.offline_count} tasks of {said} are of {scan.n_families} kind(s) "
                f"({scan.family_key}), and training, choosing and testing need a kind each.",
                f"Name a set with {MIN_SPLIT_FAMILIES} kinds of tasks or more.",
            )
            yield replace(msg, stage_ids=ids)


def scan_harbor_task_set(spec: str) -> TaskSetScan:
    spec = spec.strip()
    folder, repo, revision = _resolve_task_root(spec, scan_only=True)
    if folder is not None:
        return _scan(spec, folder)
    if _COMMIT.fullmatch(revision or ""):
        return _scan_commit(spec, repo, revision)
    return _scan(spec, _hub_task_files(spec, repo, revision))


@functools.cache
def _scan_commit(spec: str, repo: str, commit: str) -> TaskSetScan:
    return _scan(spec, _hub_task_files(spec, repo, commit))


def _scan(spec: str, folder: Path) -> TaskSetScan:
    tasks = discover_harbor_tasks(folder)
    if not tasks:
        raise ActuatorRefusal(
            f"No Harbor tasks (folders holding task.toml) were found in {spec!r}. Nothing was run."
        )
    offline, internet = split_internet_tasks(tasks)
    families, key = infer_task_families(offline) if offline else ({}, "")
    grouped = describe_family_key(key)
    return TaskSetScan(spec, len(tasks), tuple(internet), grouped, len(set(families.values())))
