# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Job dataclass, pub-sub EventBus, shutdown signal, OS process identity/control, and path helpers."""

from __future__ import annotations

import asyncio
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
from concurrent.futures import Future, wait
from contextlib import suppress
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.recipes import train
from actuator.server.jobs._options import (
    BY_JOB,
    KEEPS,
    OPTIONAL_KEYS,
    PROJECT_LIMIT,
    SUMMARY_KEYS,
    _now,
)
from actuator.server.runner import is_cli_argv, is_cli_line, is_runner_argv, is_runner_line

logger = logging.getLogger(__name__)

LOG_NAME = "stdout.log"
EVENTS_NAME = "events.jsonl"
REFUSAL_NAME = "refusal.json"
PROCESS_NAME = "process.json"
EXIT_NAME = "exit_code"
PROJECTS_NAME = "projects.json"
TASKS_PREFIX = "actuator-job-"
RUNNER = "actuator.server.runner"
WATCH_EVERY = 1.0
_UNENDED = (
    "Actuator could not end every process of this job: one still ran after it was sent the "
    "signal no process can refuse. Restart the computer to end it."
)
LOCK_NAME = ".serve.lock"
REMOVING = ".removing-"
QUARANTINE_DIR = "corrupt"
EXIT_WAIT = 5.0
KILL_WAIT = 10.0
SAMPLE_PROJECT = "Sample"
_EXPORT_FOLDERS = frozenset({"export-native", "export-adapter"})
_PS_ENV = {"LC_ALL": "C", "TZ": "UTC"}
_YAML_SPEC_KINDS = ("merge", "recipe", "pipeline", "generate", "search", "corpus-build")
_YAML_SCAN_MAX_BYTES = 10 * 1024 * 1024
_NON_PATH_REQUEST_KEYS = frozenset(
    {"again_from", "project", "provider_project", "kind", "source_name", "source_text", "spec_yaml"}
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
    late_stop_noted: bool = field(default=False, repr=False)
    ephemeral_credentials: dict[str, Any] | None = field(default=None, repr=False)

    def summary(self) -> dict[str, Any]:
        summary = {key: getattr(self, key) for key in SUMMARY_KEYS}
        for key, unset in OPTIONAL_KEYS.items():
            value = getattr(self, key)
            if value != unset:
                summary[key] = value
        if self.stopping and self.status != "finished":
            summary["cancel_requested"] = True
        if self.status == "running" and self.kind in KEEPS:
            with suppress(ImportError, OSError, ValueError):
                from actuator.cli.launch import trains_to_end

                if trains_to_end(self.report):
                    summary["trains_to_end"] = True
        return summary


def _eval_project(req: dict[str, Any]) -> str | None:
    data = req.get("data")
    if isinstance(data, str):
        given = data.strip()
        if given:
            if given.startswith(train.EXAMPLE):
                return SAMPLE_PROJECT
            stem = Path(given.split("@")[0]).stem
            if stem and stem != "source":
                return stem[:PROJECT_LIMIT]
    for key in ("pack", "eval"):
        raw = req.get(key)
        items = raw if isinstance(raw, list) else ([raw] if isinstance(raw, str) else [])
        names = [str(item).strip() for item in items if isinstance(item, str) and item.strip()]
        if names:
            return ", ".join(names)[:PROJECT_LIMIT]
    return None


def _derive_project(job: Job) -> str:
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
        return (
            Path(job.source.split("@")[0].rstrip("/\\")).name[:PROJECT_LIMIT] or "Default Project"
        )
    name = req.get("source_name") or req.get("source_hub") or req.get("source_path")
    for given in (name, job.source):
        if not isinstance(given, str) or not given.strip():
            continue
        if given.startswith(train.EXAMPLE):
            return SAMPLE_PROJECT
        stem = Path(given.split("@")[0]).stem
        if stem and stem != "source" and not (job.kind == "eval" and stem in _EXPORT_FOLDERS):
            return stem[:PROJECT_LIMIT]
    return "Default Project"


def _project_examples(members: list[Job]) -> list[dict[str, Any]]:
    examples: list[dict[str, Any]] = []
    seen_sources: set[str] = set()
    for j in members:
        if (
            j.source
            and j.source not in seen_sources
            and j.kind in ("train", "generate", "data-split", "data-filter")
        ):
            seen_sources.add(j.source)
            examples.append(
                {
                    "path": j.source,
                    "name": (j.request or {}).get("source_name")
                    or Path(j.source.split("@")[0]).name,
                    "job_id": j.id,
                    "kind": j.kind,
                }
            )
        elif (
            j.kind in ("corpus-build", "corpus-pull")
            and j.status == "finished"
            and j.exit_code == 0
        ):
            report_dir = Path(j.report)
            req_meta = j.request or {}
            base_label = str(req_meta.get("name") or req_meta.get("source") or j.kind).strip()
            if "/" in base_label or "\\" in base_label:
                base_label = Path(base_label).stem
            for split_file, split_tag in (
                ("train.jsonl", "train"),
                ("heldout.jsonl", "heldout"),
                ("corpus.jsonl", "corpus"),
            ):
                cand = report_dir / split_file
                if not cand.is_file() or cand.is_symlink():
                    continue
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
    return examples


def _collect_referenced_paths(
    kind: str, resolved_body: dict[str, Any], source: str | None, text: str | None, directory: Path
) -> list[Path]:
    referenced: list[Path] = []
    seen: set[Path] = set()

    def _remember(raw_strings: list[str], *, base: Path | None = None) -> None:
        for item in raw_strings:
            for cand in _candidate_paths(item, base=base):
                if cand in seen:
                    continue
                with suppress(OSError):
                    if cand.exists():
                        seen.add(cand)
                        referenced.append(cand)

    req_strings = [source] if (source is not None and text is None) else []
    for key, value in resolved_body.items():
        if key not in _NON_PATH_REQUEST_KEYS and key != "out":
            _collect_strings(value, req_strings)
    _remember(req_strings)
    if kind in _YAML_SPEC_KINDS:
        if text is not None:
            import yaml

            with suppress(yaml.YAMLError):
                yaml_strings: list[str] = []
                for doc in yaml.safe_load_all(text):
                    if doc is not None:
                        _collect_strings(doc, yaml_strings)
                _remember(yaml_strings, base=directory)
        elif source is not None:
            src_path = Path(source).expanduser().resolve(strict=False)
            yaml_strings_file = _scan_yaml_strings(src_path)
            if yaml_strings_file:
                _remember(yaml_strings_file, base=src_path.parent)
    return referenced


def _ps(*arguments: str) -> str | None:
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
    try:
        return Path("/proc/sys/kernel/random/boot_id").read_text(encoding="utf-8").strip()
    except OSError:
        return ""


def _started_windows(pid: int) -> str | None:
    import ctypes
    from ctypes import wintypes

    kernel = getattr(ctypes, "WinDLL")("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = wintypes.HANDLE
    handle = kernel.OpenProcess(0x1000, False, pid)
    if not handle:
        return None
    try:
        code = wintypes.DWORD()
        if not kernel.GetExitCodeProcess(handle, ctypes.byref(code)) or code.value != 259:
            return None
        times = [wintypes.FILETIME() for _ in range(4)]
        if not kernel.GetProcessTimes(handle, *(ctypes.byref(t) for t in times)):
            return None
        return str((times[0].dwHighDateTime << 32) | times[0].dwLowDateTime)
    finally:
        kernel.CloseHandle(handle)


def _started(pid: int) -> str | None:
    """OS-native process start token for ``pid``, or ``None`` if absent/zombie."""
    if pid <= 0:
        return None
    if sys.platform.startswith("linux"):
        try:
            line = Path(f"/proc/{pid}/stat").read_text(encoding="utf-8", errors="replace")
        except OSError:
            return None
        fields = line.rpartition(")")[2].split()
        return None if (len(fields) < 20 or fields[0] in ("Z", "X")) else fields[19]
    if os.name == "nt":
        return _started_windows(pid)
    words = (_ps("-o", "stat=,lstart=", "-p", str(pid)) or "").split()
    return None if (len(words) < 2 or words[0].startswith("Z")) else " ".join(words[1:])


def _command_argv(pid: int) -> list[str] | None:
    if pid <= 0 or not sys.platform.startswith("linux"):
        return None
    try:
        raw = Path(f"/proc/{pid}/cmdline").read_bytes()
    except OSError:
        return None
    return [os.fsdecode(part) for part in raw.split(b"\0") if part] or None


def _command_line(pid: int) -> str | None:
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
                        f"(Get-CimInstance Win32_Process -Filter 'ProcessId={int(pid)}"
                        "').CommandLine"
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
    return is_runner_line(line, job_id, exit_file)


def _is_runner(pid: int, job_id: str, exit_file: str | Path | None = None) -> bool:
    argv = _command_argv(pid)
    if argv is not None:
        return is_runner_argv(argv, job_id, exit_file)
    line = _command_line(pid)
    return line is not None and _runner_line(line, job_id, exit_file)


def _command_of(line: str, job_id: str) -> bool:
    return is_cli_line(line, job_id)


def _group_argvs(pgid: int) -> list[list[str]]:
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
    if os.name != "posix":
        return []
    if sys.platform.startswith("linux"):
        return [" ".join(argv) for argv in _group_argvs(pgid)]
    listed = _ps("-A", "-ww", "-o", "pgid=,command=") or ""
    rows = (line.strip().partition(" ") for line in listed.splitlines())
    return [rest.strip() for group, _, rest in rows if group == str(pgid)]


def _left_group(pgid: int, job_id: str) -> bool:
    if os.name != "posix" or _started(pgid) is not None:
        return False
    if sys.platform.startswith("linux"):
        return any(is_cli_argv(argv, job_id) for argv in _group_argvs(pgid))
    return any(_command_of(line, job_id) for line in _group_commands(pgid))


def _started_as_before(pid: int) -> str | None:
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
    return (
        None
        if (done.returncode != 0 or len(words) < 2 or words[0].startswith("Z"))
        else " ".join(words[1:])
    )


def _running(job: Job) -> bool:
    if job.pid is None or job.started is None or (job.boot and job.boot != _boot_id()):
        return False
    now = _started(job.pid)
    return now is not None and (now == job.started or _started_as_before(job.pid) == job.started)


def _ours(job: Job) -> bool:
    return _running(job) and job.pid is not None and _is_runner(job.pid, job.id, job.exit_file)


def _grace() -> float:
    try:
        from actuator.cli.launch import STOP_GRACE
    except (ImportError, OSError, AttributeError, ValueError):
        return 10.0
    return float(STOP_GRACE)


def _group_alive(pgid: int) -> bool:
    if os.name != "posix" or pgid <= 0:
        return False
    try:
        os.killpg(pgid, 0)
    except (ProcessLookupError, PermissionError):
        return False
    return True


def _end_group(pgid: int, *, terminate: bool = True) -> bool:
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


def _collect_strings(value: Any, out: list[str]) -> None:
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
    if not raw or "\x00" in raw or "\n" in raw or "\r" in raw or len(raw) > 4096:
        return []
    tokens = [raw]
    if "," in raw:
        tokens.extend(p for part in raw.split(",") if (p := part.strip()) and p not in tokens)
    variants: list[str] = []
    for tok in tokens:
        if tok not in variants:
            variants.append(tok)
        if ":" in tok:
            stem = tok.rpartition(":")[0]
            if (len(stem) > 1) and (stem not in variants):
                variants.append(stem)
        if "@" in tok:
            stem = tok.split("@", 1)[0]
            if stem and (stem not in variants):
                variants.append(stem)
    resolved: list[Path] = []
    for item in variants:
        try:
            expanded = Path(item).expanduser()
            path = (
                expanded.resolve(strict=False)
                if expanded.is_absolute()
                else ((base / expanded).resolve(strict=False) if base is not None else None)
            )
        except (OSError, ValueError, RuntimeError):
            continue
        if path is not None and path not in resolved:
            resolved.append(path)
    return resolved


def _path_in_dirs(raw: str, going_dirs: list[Path], *, base: Path | None = None) -> bool:
    return any(
        cand.is_relative_to(folder)
        for cand in _candidate_paths(raw, base=base)
        for folder in going_dirs
    )


def _scan_yaml_strings(yaml_path: Path) -> list[str] | None:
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


def _origin(job: Job, jobs: dict[str, Job], reports: list[tuple[str, Path]]) -> str | None:
    if job.kind not in BY_JOB:
        return None
    named_id = (job.request or {}).get("job")
    if isinstance(named_id, str) and named_id in jobs:
        return named_id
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
    if job.future is not None and not job.future.cancelled():
        wait([job.future], timeout=EXIT_WAIT)


def _canonical_id(job_id: Any) -> bool:
    try:
        return isinstance(job_id, str) and str(uuid.UUID(job_id)) == job_id
    except ValueError:
        return False


def _make_tasks_dir(job_id: str) -> Path:
    return Path(tempfile.mkdtemp(prefix=f"{TASKS_PREFIX}{job_id}-"))


def _own_tasks(tasks: str | None, job_id: str) -> Path | None:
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
        return None
    if (
        found is not None
        and stat.S_ISDIR(found.st_mode)
        and (os.name != "posix" or found.st_uid == os.getuid())
    ):
        return resolved
    logger.warning(
        (
            "job %s names %s as its task folder, which is not one this server made for it, "
            "so it is left alone"
        ),
        job_id,
        tasks,
    )
    return None


def _remove_tasks(tasks: str | None, job_id: str) -> None:
    folder = _own_tasks(tasks, job_id)
    if folder is None:
        return
    try:
        if any(folder.iterdir()):
            with suppress(ImportError, OSError, RuntimeError, ValueError):
                from actuator.cli.launch import remove_task_containers

                remove_task_containers(folder)
        shutil.rmtree(folder)
    except OSError as exc:
        logger.warning("could not remove the job's task folder %s: %s", folder, exc)


class EventBus:
    """Thread-safe pub-sub bridge from sync worker threads to async SSE streams."""

    def __init__(self) -> None:
        self._lock = threading.Lock()
        self._subscribers: set[tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]] = (
            set()
        )

    def subscribe(self) -> tuple[asyncio.AbstractEventLoop, asyncio.Queue[dict[str, Any]]]:
        sub = (asyncio.get_running_loop(), asyncio.Queue(maxsize=256))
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

            def _put(
                q: asyncio.Queue[dict[str, Any]] = queue, msg: dict[str, Any] = message
            ) -> None:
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
    """Thread-safe signal waking every live SSE stream immediately on server shutdown."""

    def __init__(self) -> None:
        self._flag = threading.Event()
        self._lock = threading.Lock()
        self._waiters: list[tuple[asyncio.AbstractEventLoop, asyncio.Event]] = []

    @property
    def flag(self) -> threading.Event:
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
        entry = (asyncio.get_running_loop(), asyncio.Event())
        with self._lock:
            self._waiters.append(entry)
        if self._flag.is_set():
            entry[1].set()
        task = asyncio.ensure_future(work if work is not None else asyncio.sleep(timeout or 0))
        halt = asyncio.ensure_future(entry[1].wait())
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
