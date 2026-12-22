"""Harbor task sets: fetching real symlink-free snapshots and scanning ``task.toml`` pre-spend.

Pure stdlib at import time; ``huggingface_hub`` is imported lazily only when fetching
or scanning a Hub task set.
"""

from __future__ import annotations

import importlib.util
import os
import re
import stat
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_bytes, atomic_write_text

__all__ = [
    "OFFLINE_TASK_SET",
    "TaskSetScan",
    "fetch_hub_task_set",
    "scan_harbor_task_set",
    "split_internet_tasks",
    "symlink_free_snapshot",
    "task_internet_reason",
]

OFFLINE_TASK_SET = (
    "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa"
)
_INTERNET_MODES = frozenset({"public", "allowlist"})
_TASK_TOML_PATTERNS = ["task.toml", "*/task.toml", "**/task.toml"]
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_HUB_SCANS: dict[str, TaskSetScan] = {}


@dataclass(frozen=True)
class TaskSetScan:
    """Pre-spend summary of a Harbor task set's ``task.toml`` declarations."""

    spec: str
    n_tasks: int
    internet_tasks: tuple[tuple[str, str], ...]
    family_key: str
    n_families: int

    @property
    def offline_count(self) -> int:
        return self.n_tasks - len(self.internet_tasks)


def _cache_base() -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    return (Path(xdg) if xdg else Path.home() / ".cache") / "actuator" / "task-sets"


def symlink_free_snapshot(snapshot: Path, repo: str) -> Path:
    """Copy a symlinked Hub snapshot into a commit-keyed cache directory as real files."""
    folder = Path(snapshot)
    entries = sorted(folder.rglob("*"))
    if not any(p.is_symlink() for p in entries):
        return folder
    allowed = folder.resolve().parent.parent
    dest = _cache_base() / repo.replace("/", "--") / folder.name
    for src in entries:
        if src.is_dir():
            continue
        target = src.resolve()
        if not target.is_relative_to(allowed) or not target.is_file():
            raise ActuatorRefusal(
                f"The downloaded task set {repo!r} holds a link that points outside its own "
                f"cache folder ({src.relative_to(folder).as_posix()}). Nothing was run."
            )
        out = dest / src.relative_to(folder)
        if out.is_file() and out.stat().st_size == target.stat().st_size:
            continue
        atomic_write_bytes(out, target.read_bytes(), mode=stat.S_IMODE(target.stat().st_mode))
    return dest


def _is_hf_offline() -> bool:
    env = os.environ.get("HF_HUB_OFFLINE")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"}
    from huggingface_hub import is_offline_mode

    return bool(is_offline_mode())


def _hub_snapshot(
    repo: str, revision: str | None, patterns: Sequence[str] | None
) -> tuple[Path, bool]:
    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {"repo_id": repo, "repo_type": "dataset", "revision": revision}
    if patterns is not None:
        kwargs["allow_patterns"] = list(patterns)
    if _is_hf_offline():
        return Path(snapshot_download(**kwargs, local_files_only=True)), False
    try:
        return Path(snapshot_download(**kwargs)), True
    except Exception as online_exc:
        try:
            return Path(snapshot_download(**kwargs, local_files_only=True)), False
        except Exception:
            raise online_exc from None


def _complete_marker(repo: str, commit: str) -> Path:
    return _cache_base() / f"{repo.replace('/', '--')}--{commit}.complete"


def _whole_tasks(snapshot: Path) -> tuple[int, int]:
    found = complete = 0
    for toml in snapshot.rglob("task.toml"):
        found += 1
        if (toml.parent / "tests").is_dir():
            complete += 1
    return complete, found


def fetch_hub_task_set(repo: str, revision: str | None) -> Path:
    """Fetch a complete Hub task set as real files, serving from local cache when offline."""
    snapshot, reached = _hub_snapshot(repo, revision, None)
    marker = _complete_marker(repo, snapshot.name)
    if not marker.is_file():
        complete, found = _whole_tasks(snapshot)
        if not reached and complete != found:
            raise ActuatorRefusal(
                f"The task set {repo} is not fully downloaded on this computer ({complete} of "
                f"{found} tasks complete in the local cache). Connect to the internet once to "
                "download all of it; after that it works offline. Nothing was run.",
                code="task_set_incomplete",
            )
        if reached and found:
            atomic_write_text(marker, f"{repo}@{snapshot.name}\n")
    return symlink_free_snapshot(snapshot, repo)


def _section(cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    val = cfg.get(name)
    return val if isinstance(val, Mapping) else {}


def task_internet_reason(cfg: Mapping[str, Any]) -> str | None:
    """Return why a parsed ``task.toml`` declares internet access, or ``None`` if offline."""
    env = _section(cfg, "environment")
    mode = env.get("network_mode")
    if isinstance(mode, str) and mode.strip().lower() in _INTERNET_MODES:
        return f"[environment] network_mode = {mode.strip().lower()!r}"
    if mode is None and env.get("allow_internet") is True:
        return "[environment] allow_internet = true"
    for phase in ("agent", "verifier"):
        pm = _section(cfg, phase).get("network_mode")
        if isinstance(pm, str) and pm.strip().lower() in _INTERNET_MODES:
            return f"[{phase}] network_mode = {pm.strip().lower()!r}"
    venv = _section(_section(cfg, "verifier"), "environment")
    vm = venv.get("network_mode")
    if isinstance(vm, str) and vm.strip().lower() in _INTERNET_MODES:
        return f"[verifier.environment] network_mode = {vm.strip().lower()!r}"
    if vm is None and venv.get("allow_internet") is True:
        return "[verifier.environment] allow_internet = true"
    return None


def _read_cfg(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def split_internet_tasks(task_dirs: Sequence[Path]) -> tuple[list[Path], list[tuple[str, str]]]:
    """Split ``task_dirs`` into ``(offline_tasks, [(name, reason) for internet_tasks])``."""
    offline: list[Path] = []
    internet: list[tuple[str, str]] = []
    for task_dir in task_dirs:
        p = Path(task_dir)
        reason = task_internet_reason(_read_cfg(p / "task.toml"))
        if reason is None:
            offline.append(p)
        else:
            internet.append((p.name, reason))
    return offline, internet


def _hub_task_tomls(spec: str, raw: str) -> Path:
    from actuator.recipes.schema import hub_source

    if importlib.util.find_spec("huggingface_hub") is None:
        raise ActuatorRefusal(
            (
                f"Reading the Hub task set {spec!r} needs huggingface_hub, which is not "
                "installed. Nothing was run."
            )
        )
    repo, revision = hub_source(raw)
    try:
        return symlink_free_snapshot(_hub_snapshot(repo, revision, _TASK_TOML_PATTERNS)[0], repo)
    except ActuatorRefusal:
        raise
    except Exception as exc:
        raise ActuatorRefusal(
            f"Could not read the task.toml files of the Hub task set {spec!r} (not reachable "
            f"and not in the local cache): {type(exc).__name__}: {str(exc).rstrip('.')}. Nothing was run."
        ) from None


def scan_harbor_task_set(spec: str) -> TaskSetScan:
    """Scan a ``harbor:<local dir | owner/name[@revision]>`` task set from its ``task.toml`` files."""
    key = str(spec).strip()
    cached = _HUB_SCANS.get(key)
    if cached is not None:
        return cached

    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
    from actuator.harness.qualify import infer_task_families
    from actuator.recipes.schema import hub_source

    raw = key.removeprefix("harbor:").strip()
    if not raw:
        raise ActuatorRefusal(
            "A Harbor task set must name a folder or a Hub dataset. Nothing was run."
        )
    local = Path(raw).expanduser()
    pinned = False
    if local.is_dir():
        root = local
    elif raw.startswith(("/", "./", "../", "~")):
        raise ActuatorRefusal(f"Harbor task folder {raw!r} does not exist. Nothing was run.")
    else:
        root = _hub_task_tomls(key, raw)
        pinned = bool(_COMMIT_RE.fullmatch(str(hub_source(raw)[1] or "")))

    task_dirs = discover_harbor_tasks(root)
    if not task_dirs:
        raise ActuatorRefusal(
            f"No Harbor tasks (folders holding task.toml) were found in {key!r}. Nothing was run."
        )
    offline, internet = split_internet_tasks(task_dirs)
    family_map, family_key = infer_task_families(offline) if offline else ({}, "")
    scan = TaskSetScan(
        spec=key,
        n_tasks=len(task_dirs),
        internet_tasks=tuple(internet),
        family_key=family_key,
        n_families=len(set(family_map.values())),
    )
    if pinned:
        _HUB_SCANS[key] = scan
    return scan
