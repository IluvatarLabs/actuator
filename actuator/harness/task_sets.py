"""Harbor task sets: fetching them as real files, and checking them before anything is spent.

Every harness trial runs with Harbor's egress control forced to "no network" (the agent phase
may reach the model endpoint only; :func:`actuator.adapters.trl.harbor_openenv.isolated_task_config`),
whatever its ``task.toml`` declares. This module reads ONLY the ``task.toml`` files of a task
set (for a Hub task set: downloads nothing else) and reports, before any spend:

* tasks that declare internet access (``[environment] allow_internet = true``, or a
  ``network_mode`` of ``public`` / ``allowlist`` for the environment, agent, or verifier):
  they are left out (verifier hygiene quarantines them without running them), and a set is
  refused only when too few of its tasks are left;
* how qualification would group the remaining tasks into families
  (:func:`actuator.harness.qualify.infer_task_families`).

Declarations are all this check can see: a task that declares no network, or nothing (which
Harbor treats as public), but whose setup or verifier still downloads something fails its
reference check in verifier hygiene, which runs it exactly as rollouts do, and is quarantined
there with the verifier output in the reason.

:func:`fetch_hub_task_set` is the one loader of a Hub task set for every route (pipeline steps,
``actuator eval --harness``, the SDK and the native ``harbor:`` route): the whole snapshot,
served from the local cache when the Hub cannot be reached or ``HF_HUB_OFFLINE`` is set, as
real files (:func:`symlink_free_snapshot`). Pure stdlib at import time; ``huggingface_hub`` is
imported only to read a Hub task set.
"""

from __future__ import annotations

import os
import re
import shutil
import stat
import tempfile
import tomllib
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "OFFLINE_TASK_SET",
    "TaskSetScan",
    "fetch_hub_task_set",
    "scan_harbor_task_set",
    "split_internet_tasks",
    "symlink_free_snapshot",
    "task_internet_reason",
]

OFFLINE_TASK_SET = "harbor:harness-hub/termgrade-train-harbor@151205e3714d8d1cec6b7d5770d344853e11d7aa"
"""A public Apache-2.0 task set whose 904 tasks all run with no network, named in refusals."""

_INTERNET_MODES = frozenset({"public", "allowlist"})
_TASK_TOML_PATTERNS = ["task.toml", "*/task.toml", "**/task.toml"]
_COMMIT_RE = re.compile(r"[0-9a-f]{40}")
_HUB_SCANS: dict[str, TaskSetScan] = {}
"""Scans of Hub task sets pinned to a commit (their files cannot change). Local folders and
unpinned Hub revisions are read again on every check, so a fixed folder is seen at once."""


@dataclass(frozen=True)
class TaskSetScan:
    """What one task set's ``task.toml`` files say, before anything runs.

    ``family_key`` and ``n_families`` describe the tasks that are left once the tasks that
    declare internet access (``internet_tasks``) are left out."""

    spec: str
    n_tasks: int
    internet_tasks: tuple[tuple[str, str], ...]
    family_key: str
    n_families: int

    @property
    def offline_count(self) -> int:
        """Tasks that do not declare internet access (the ones that can run)."""
        return self.n_tasks - len(self.internet_tasks)


def symlink_free_snapshot(snapshot: Path, repo: str) -> Path:
    """A folder holding a Hub snapshot's files as real files, not links.

    The Hugging Face cache keeps each file once under ``blobs/`` and links it into the commit's
    snapshot folder. Harbor copies a task's folders into its container with
    ``docker compose cp``, which copies a link as a link (dangling inside the container), and
    Harbor task discovery refuses linked ``task.toml`` files on purpose. So a snapshot with
    links is copied, once per commit (files already copied are kept), into
    ``$XDG_CACHE_HOME/actuator/task-sets/<owner>--<name>/<commit>`` with every link replaced by
    the file it points to, keeping that file's mode. Each file is written to a temporary file
    of its own in the destination folder and renamed into place, so two processes copying the
    same snapshot never write into one file. A snapshot without links (a cache on a disk
    without links) is returned as it is. A link that points outside the repository's own cache
    folder is refused.
    """
    folder = Path(snapshot)
    entries = sorted(folder.rglob("*"))
    if not any(p.is_symlink() for p in entries):
        return folder
    allowed = folder.resolve().parent.parent  # <cache>/datasets--<owner>--<name>
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    dest = base / "actuator" / "task-sets" / repo.replace("/", "--") / folder.name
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
        out.parent.mkdir(parents=True, exist_ok=True)
        fd, tmp_name = tempfile.mkstemp(prefix=f".{out.name}.", suffix=".part", dir=out.parent)
        os.close(fd)
        try:
            shutil.copyfile(target, tmp_name)
            os.chmod(tmp_name, stat.S_IMODE(target.stat().st_mode))
            os.replace(tmp_name, out)
        except BaseException:
            Path(tmp_name).unlink(missing_ok=True)
            raise
    return dest


def _is_hf_offline() -> bool:
    """Whether Hugging Face offline mode is active (checking ``HF_HUB_OFFLINE`` live as well as
    ``huggingface_hub.is_offline_mode()``, which caches the env var at import time)."""
    env = os.environ.get("HF_HUB_OFFLINE")
    if env is not None:
        return env.strip().lower() in {"1", "true", "yes", "on"}
    from huggingface_hub import is_offline_mode

    return bool(is_offline_mode())


def _hub_snapshot(
    repo: str, revision: str | None, patterns: Sequence[str] | None
) -> tuple[Path, bool]:
    """``snapshot_download`` of ``repo`` at ``revision``, and whether the Hub was reached.

    Served from the local cache when the Hub cannot be reached (or ``HF_HUB_OFFLINE`` is set)
    and the snapshot is there. A snapshot served from the cache may hold only some of the
    commit's files (``huggingface_hub`` keeps no list of them): a scan downloads only the
    ``task.toml`` files into the same snapshot folder."""
    from huggingface_hub import snapshot_download

    kwargs: dict[str, Any] = {"repo_id": repo, "repo_type": "dataset", "revision": revision}
    if patterns is not None:
        kwargs["allow_patterns"] = list(patterns)
    if _is_hf_offline():
        return Path(snapshot_download(**kwargs, local_files_only=True)), False
    try:
        return Path(snapshot_download(**kwargs)), True
    except Exception as online_exc:  # noqa: BLE001 - offline, outage or rate limit: try the cache
        try:
            return Path(snapshot_download(**kwargs, local_files_only=True)), False
        except Exception:  # noqa: BLE001 - not cached either: the Hub's own error is the reason
            raise online_exc from None


def _complete_marker(repo: str, commit: str) -> Path:
    xdg = os.environ.get("XDG_CACHE_HOME")
    base = Path(xdg) if xdg else Path.home() / ".cache"
    return base / "actuator" / "task-sets" / f"{repo.replace('/', '--')}--{commit}.complete"


def _whole_tasks(snapshot: Path) -> tuple[int, int]:
    """``(tasks complete, tasks found)`` in a cached snapshot.

    The Hub's cache keeps no list of a commit's files, and a pre-spend scan downloads only the
    ``task.toml`` files into the same snapshot folder. A task is complete when its ``task.toml``
    sits in a folder that has its ``tests/``: a set downloaded whole has them all, a scan has
    none, and a download cut short has some.
    """
    found = complete = 0
    for toml in snapshot.rglob("task.toml"):
        found += 1
        if (toml.parent / "tests").is_dir():
            complete += 1
    return complete, found


def fetch_hub_task_set(repo: str, revision: str | None) -> Path:
    """The whole Hub task set ``repo`` at ``revision`` as real files (one copy per commit).

    Served from the local cache when the Hub cannot be reached or ``HF_HUB_OFFLINE`` is set,
    but only when the whole commit is there (recorded next to the copies after a whole download,
    ``<owner>--<name>--<commit>.complete``; a snapshot downloaded by an earlier Actuator, with
    no record, counts as whole when every one of its tasks has its ``tests/`` folder). The
    cache alone cannot tell a whole set from the ``task.toml`` files a pre-spend scan
    downloaded, and a partial set run as whole would have every task set aside as broken. The
    returned folder is named by the snapshot's commit. Raises the Hub's own exception when the
    task set is neither reachable nor cached, and refuses when only part of it is cached.
    """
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
            marker.parent.mkdir(parents=True, exist_ok=True)
            marker.write_text(f"{repo}@{snapshot.name}\n", encoding="utf-8")
    return symlink_free_snapshot(snapshot, repo)


def _section(cfg: Mapping[str, Any], name: str) -> Mapping[str, Any]:
    value = cfg.get(name)
    return value if isinstance(value, Mapping) else {}


def task_internet_reason(cfg: Mapping[str, Any]) -> str | None:
    """Why a parsed ``task.toml`` declares internet access, or ``None`` if it declares none.

    Mirrors Harbor 0.25: an explicit ``network_mode`` wins over the deprecated
    ``allow_internet`` flag, and the agent and verifier phases may each widen the policy.
    """
    env = _section(cfg, "environment")
    mode = env.get("network_mode")
    if isinstance(mode, str) and mode.strip().lower() in _INTERNET_MODES:
        return f"[environment] network_mode = {mode.strip().lower()!r}"
    if mode is None and env.get("allow_internet") is True:
        return "[environment] allow_internet = true"
    for phase in ("agent", "verifier"):
        sec = _section(cfg, phase)
        phase_mode = sec.get("network_mode")
        if isinstance(phase_mode, str) and phase_mode.strip().lower() in _INTERNET_MODES:
            return f"[{phase}] network_mode = {phase_mode.strip().lower()!r}"
    verifier_env = _section(_section(cfg, "verifier"), "environment")
    verifier_mode = verifier_env.get("network_mode")
    if isinstance(verifier_mode, str) and verifier_mode.strip().lower() in _INTERNET_MODES:
        return f"[verifier.environment] network_mode = {verifier_mode.strip().lower()!r}"
    if verifier_mode is None and verifier_env.get("allow_internet") is True:
        return "[verifier.environment] allow_internet = true"
    return None


def _read_cfg(path: Path) -> Mapping[str, Any]:
    try:
        with path.open("rb") as handle:
            return tomllib.load(handle)
    except (OSError, tomllib.TOMLDecodeError):
        return {}


def split_internet_tasks(task_dirs: Sequence[Path]) -> tuple[list[Path], list[tuple[str, str]]]:
    """``(the tasks that declare no internet access, (name, reason) of each task that does)``,
    in ``task_dirs``' order. Every trial runs with no network, so a task that declares it
    needs the internet is left out rather than run to a failure that says nothing."""
    offline: list[Path] = []
    internet: list[tuple[str, str]] = []
    for task_dir in task_dirs:
        reason = task_internet_reason(_read_cfg(Path(task_dir) / "task.toml"))
        if reason is None:
            offline.append(Path(task_dir))
        else:
            internet.append((Path(task_dir).name, reason))
    return offline, internet


def _hub_task_tomls(spec: str, raw: str) -> Path:
    """Download only the ``task.toml`` files of a Hub task set (from the local cache when the
    Hub cannot be reached); return the folder holding them as real files."""
    from actuator.recipes.schema import hub_source

    try:
        import huggingface_hub  # noqa: F401 - only to say plainly that it is missing
    except ImportError as exc:
        raise ActuatorRefusal(
            f"Reading the Hub task set {spec!r} needs huggingface_hub, which is not installed "
            f"({exc}). Nothing was run."
        ) from None
    repo, revision = hub_source(raw)
    try:
        root = symlink_free_snapshot(_hub_snapshot(repo, revision, _TASK_TOML_PATTERNS)[0], repo)
    except ActuatorRefusal:
        raise
    except Exception as exc:  # noqa: BLE001 - every Hub failure is reported to the operator
        raise ActuatorRefusal(
            f"Could not read the task.toml files of the Hub task set {spec!r} (not reachable "
            f"and not in the local cache): {type(exc).__name__}: {str(exc).rstrip('.')}. Nothing was run."
        ) from None
    return root


def scan_harbor_task_set(spec: str) -> TaskSetScan:
    """Scan a ``harbor:<local dir | owner/name[@revision]>`` task set from its ``task.toml`` files.

    A Hub task set pinned to a commit is scanned once per process; a local folder (or an
    unpinned Hub revision) is read again on every call, so a folder fixed on disk is seen by the
    next check.
    """
    key = str(spec).strip()
    cached = _HUB_SCANS.get(key)
    if cached is not None:
        return cached

    from actuator.adapters.trl.harbor_openenv import discover_harbor_tasks
    from actuator.harness.qualify import infer_task_families
    from actuator.recipes.schema import hub_source

    raw = key.removeprefix("harbor:").strip()
    if not raw:
        raise ActuatorRefusal("A Harbor task set must name a folder or a Hub dataset. Nothing was run.")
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
