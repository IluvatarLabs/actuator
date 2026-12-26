# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""SQLite-backed Studio job store with JSON history migration and PID/pgid re-attach."""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import signal
import sqlite3
import subprocess
import sys
import tempfile
import threading
import time
import uuid
from collections.abc import Callable, Iterable, Iterator, Mapping
from concurrent.futures import Future, ThreadPoolExecutor, wait
from contextlib import ExitStack, closing, suppress
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

import yaml

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json, atomic_write_text, file_lock
from actuator.io.sqlite import open_sqlite
from actuator.runtime import launch
from actuator.runtime._process import pgid_alive
from actuator.server import runner, summary
from actuator.server.jobs import guards
from actuator.server.jobs.kinds import (
    KINDS,
    Is,
    command_words,
    job_kind,
    job_request,
    kind_of,
    option_argv,
    parse_argv,
    project_name,
    resolve_examples,
)
from actuator.server.jobs.projects import examples, project_of
from actuator.server.web import EventBus, now

logger = logging.getLogger(__name__)
DB_NAME = "jobs.sqlite3"
_REMOVING = ".removing-"
_LATE_STOP = "Stop and Keep came after training ended; finishing checks and export as planned."
_RECORDED = (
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
)
_OPTIONAL = ("request", "run_number", "project", "again_from")
_SECRET_RE = re.compile(r"(?i)\b(bearer|token|api[_-]?key|secret[_-]?key)\s*[:=]\s*[^\s,;\"']+")
_SCHEMA = (
    "CREATE TABLE IF NOT EXISTS jobs "
    "(id TEXT PRIMARY KEY, created_at TEXT NOT NULL, pid INTEGER, tasks TEXT, "
    "record_json TEXT NOT NULL);"
    "CREATE TABLE IF NOT EXISTS project_numbers "
    "(name TEXT PRIMARY KEY, last_run_number INTEGER NOT NULL);"
    "CREATE TABLE IF NOT EXISTS chats "
    "(id TEXT PRIMARY KEY, updated_at TEXT NOT NULL, record_json TEXT NOT NULL);"
)


class RootInUse(ActuatorRefusal):
    """Another ``actuator serve`` holds this jobs root."""


class NotFinished(ActuatorRefusal):
    """A job is queued or running, so removal is refused (HTTP 409)."""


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
    process: subprocess.Popen[bytes] | None = None
    future: Future[None] | None = None
    stopping: bool = False
    pid: int | None = None
    tasks: str | None = None
    late_stop_noted: bool = False
    credentials: dict[str, Any] | None = field(default=None, repr=False)

    def summary(self) -> dict[str, Any]:
        out = {k: getattr(self, k) for k in (*_RECORDED, "request", "run_number")}
        for k in ("lost", "stop_requested", "project", "again_from"):
            if getattr(self, k):
                out[k] = getattr(self, k)
        if self.stopping and self.status != "finished":
            out["cancel_requested"] = True
        if self.status == "running" and kind_of(self.kind).has(Is.KEEPS):
            with suppress(OSError, ValueError):
                if launch.trains_to_end(self.report):
                    out["trains_to_end"] = True
        return out


def _from_raw(raw: Mapping[str, Any], *, pid: int | None = None, tasks: str | None = None) -> Job:
    return Job(
        **{k: raw[k] for k in _RECORDED},
        **{k: raw.get(k) for k in _OPTIONAL},
        lost=bool(raw.get("lost")),
        stop_requested=bool(raw.get("stop_requested")),
        pid=pid,
        tasks=tasks,
    )


def _strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, Mapping):
        for item in value.values():
            yield from _strings(item)
    elif isinstance(value, (list, tuple)):
        for item in value:
            yield from _strings(item)


def _mentioned(value: Any, ids: set[str]) -> set[str]:
    found: set[str] = set()
    for text in set(_strings(value)):
        real = os.path.realpath(os.path.expanduser(text)) if "\0" not in text else ""
        found |= {i for i in ids if i in text or i in real}
    return found


def hide_secrets(text: str, credentials: Any) -> str:
    """``text`` without request credentials or secret-shaped tokens."""
    for secret in sorted(set(_strings(credentials)), key=len, reverse=True):
        trimmed = secret.strip()
        if len(trimmed) >= 4:
            text = text.replace(trimmed, "[REDACTED]")
    return _SECRET_RE.sub(r"\1=[REDACTED]", text)


def _write_db(
    conn: sqlite3.Connection,
    jobs: Iterable[Job] = (),
    numbers: Mapping[str, int] | None = None,
    delete_ids: Iterable[str] = (),
) -> None:
    rows = [
        (j.id, j.created_at, j.pid, j.tasks, json.dumps(j.summary(), sort_keys=True)) for j in jobs
    ]
    if rows:
        conn.executemany("INSERT OR REPLACE INTO jobs VALUES (?, ?, ?, ?, ?)", rows)
    gone = [(i,) for i in delete_ids]
    if gone:
        conn.executemany("DELETE FROM jobs WHERE id = ?", gone)
    if numbers is not None:
        conn.executemany(
            "INSERT OR REPLACE INTO project_numbers VALUES (?, ?)", sorted(numbers.items())
        )
    conn.commit()


class JobStore:
    """Studio jobs for one folder, persisted in SQLite with automatic JSON history migration."""

    def __init__(self, root: str | Path, *, max_jobs: int = 1) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._held = ExitStack()
        try:
            self._held.enter_context(
                file_lock(self.root / runner.SERVE_LOCK, timeout=0, error_cls=RootInUse)
            )
        except RootInUse:
            raise RootInUse(
                f"{self.root} is in use by another `actuator serve`; stop it or pass --root"
            ) from None
        self._db_path = self.root / DB_NAME
        self.admission_lock = threading.RLock()
        self._lock = threading.RLock()
        self._jobs: dict[str, Job] = {}
        self._numbers: dict[str, int] = {}
        self.quarantined: list[dict[str, str]] = []
        self.events = EventBus()
        self.before_start: Callable[[], str | None] | None = None
        self.before_remove: Callable[[list[Path]], None] | None = None
        for left in self.root.glob(f"{_REMOVING}*"):
            runner.delete_aside(left)
        self._executor = ThreadPoolExecutor(max_workers=max_jobs)
        self._load_all()

    def _save(self, *jobs: Job, numbers: bool = False, delete_ids: tuple[str, ...] = ()) -> None:
        try:
            with closing(open_sqlite(self._db_path)[0]) as conn:
                _write_db(conn, jobs, self._numbers if numbers else None, delete_ids)
        except sqlite3.Error as exc:
            logger.warning("could not persist jobs in %s: %s", self._db_path, exc)

    def _load_all(self) -> None:
        dirty: dict[str, Job] = {}
        dirty_nums = False
        with closing(open_sqlite(self._db_path)[0]) as conn:
            tables = {
                r[0] for r in conn.execute("SELECT name FROM sqlite_master WHERE type='table'")
            }
            if not {"jobs", "project_numbers", "chats"} <= tables:
                conn.executescript(_SCHEMA)
                conn.commit()
            for jid, pid, tasks, raw in conn.execute(
                "SELECT id, pid, tasks, record_json FROM jobs"
            ):
                with suppress(ValueError, KeyError, TypeError):
                    self._jobs[jid] = _from_raw(json.loads(raw), pid=pid, tasks=tasks)
            for name, num in conn.execute("SELECT name, last_run_number FROM project_numbers"):
                self._numbers[str(name)] = int(num)
            for path in sorted(self.root.glob("*/job.json")):
                if path.parent.name.startswith(_REMOVING) or path.parent.name in self._jobs:
                    continue
                try:
                    job = _from_raw(json.loads(path.read_text(encoding="utf-8")))
                    if not runner.canonical_uuid(job.id) or job.id != path.parent.name:
                        raise ValueError(f"id {job.id!r} does not match folder {path.parent.name}")
                    self._jobs[job.id] = dirty[job.id] = job
                except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
                    dest = (
                        self.root
                        / "corrupt"
                        / f"{path.parent.name}-{datetime.now(UTC):%Y%m%dT%H%M%SZ}"
                    )
                    try:
                        dest.parent.mkdir(exist_ok=True)
                        os.rename(path.parent, dest)
                    except OSError:
                        dest = path.parent
                    self.quarantined.append(
                        {
                            "id": path.parent.name,
                            "quarantined_to": str(dest),
                            "reason": f"{type(exc).__name__}: {exc}",
                        }
                    )
            with suppress(OSError, ValueError, AttributeError, KeyError, TypeError):
                for name, kept in json.loads(
                    (self.root / "projects.json").read_text(encoding="utf-8")
                ).items():
                    num = int(kept["last_run_number"])
                    if num > self._numbers.get(name, 0):
                        self._numbers[name] = num
                        dirty_nums = True
            for job in sorted(self._jobs.values(), key=lambda j: j.created_at):
                if job.status != "finished":
                    if job.status == "running" and self._take_up(job):
                        job.future = self._executor.submit(self._watch, job)
                    else:
                        if job.status != "finished":
                            job.status = "finished"
                            job.exit_code = None
                            job.lost = True
                            if job.started_at is None:
                                self._note(job, "the server stopped while it was queued")
                        dirty[job.id] = job
                prev = self._numbers.get(project_of(job), 0)
                if self._number(job):
                    dirty[job.id] = job
                dirty_nums = dirty_nums or self._numbers.get(project_of(job), 0) != prev
            if dirty or dirty_nums:
                _write_db(conn, dirty.values(), self._numbers if dirty_nums else None)

    def _number(self, job: Job) -> bool:
        name = project_of(job)
        last = self._numbers.get(name, 0)
        fresh = job.run_number is None and kind_of(job.kind).has(Is.RUN | Is.NUMBERED)
        if fresh:
            job.run_number = last + 1
        if job.run_number is not None:
            self._numbers[name] = max(last, job.run_number)
        return fresh

    def _note(self, job: Job, reason: str) -> None:
        with suppress(OSError), self.log_path(job.id).open("a", encoding="utf-8") as log:
            log.write(" ".join(reason.split()) + "\n")

    def log_path(self, job_id: str) -> Path:
        return self.root / job_id / "stdout.log"

    def refusal_path(self, job_id: str) -> Path:
        return self.root / job_id / "refusal.json"

    def exit_path(self, job_id: str) -> Path:
        return self.root / job_id / runner.EXIT_NAME

    def _shown(self, job: Job) -> dict[str, Any]:
        return {**job.summary(), "project": project_of(job)}

    def _changed(self, job: Job) -> dict[str, Any]:
        self._save(job)
        shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        return shown

    def jobs(self, project: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            shown = [self._shown(j) for j in ordered]
        return [s for s in shown if project in (None, s["project"])]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else self._shown(job)

    def _origin(self, job: Job) -> str | None:
        if not kind_of(job.kind).has(Is.BY_JOB):
            return None
        named = (job.request or {}).get("job")
        if isinstance(named, str) and named in self._jobs:
            return named
        src = Path(job.source or ".")
        hits = [
            (len(j.report), j.id)
            for j in self._jobs.values()
            if j is not job and Path(j.report).is_absolute() and src.is_relative_to(j.report)
        ]
        return max(hits)[1] if hits else None

    def origin(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            found = None if job is None else self._origin(job)
            return None if found is None else self._shown(self._jobs[found])

    def projects(self) -> list[dict[str, Any]]:
        with self._lock:
            groups: dict[str, list[Job]] = {}
            for job in sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True):
                groups.setdefault(project_of(job), []).append(job)
            items = []
            for name, jobs in groups.items():
                runs = [j for j in jobs if kind_of(j.kind).has(Is.RUN)]
                items.append(
                    {
                        "name": name,
                        "job_ids": [j.id for j in jobs],
                        "run_count": len(runs),
                        "job_count": len(jobs),
                        "active": any(j.status != "finished" for j in jobs),
                        "latest_job_id": jobs[0].id,
                        "latest_finished": next(
                            (j.id for j in runs if j.status == "finished"), None
                        ),
                        "updated_at": jobs[0].created_at,
                        "examples": examples(jobs),
                    }
                )
            return items

    def rename_project(self, name: Any, to: Any) -> dict[str, Any] | None:
        if not isinstance(name, str):
            raise ActuatorRefusal("give name, the project to rename")
        new = project_name(to, what="to")
        if new is None:
            raise ActuatorRefusal("give to, the project's new name")
        with self._lock:
            names = {j.id: project_of(j) for j in self._jobs.values()}
            jobs = [j for j in self._jobs.values() if names[j.id] == name]
            if not jobs:
                return None
            if new != name and new in names.values():
                raise ActuatorRefusal(f"A project named {new!r} exists; choose another name.")
            last = self._numbers.get(new, 0) if new != name else 0
            ordered = sorted(jobs, key=lambda j: (j.run_number or 0, j.created_at))
            for job in ordered:
                job.project = new
                if job.run_number is not None:
                    job.run_number = max(last + 1, job.run_number)
                    last = job.run_number
            self._numbers[new] = max(last, self._numbers.get(name, 0))
            self._save(*ordered, numbers=True)
        self.events.publish("project.renamed", {"from": name, "to": new})
        return {"name": new, "previous": name, "count": len(jobs)}

    def run_model(self, job_id: str) -> tuple[Path, bool]:
        job = self.get(job_id)
        if job is None:
            raise ActuatorRefusal(f"no job {job_id}", code="no_model")
        if job["status"] != "finished":
            raise ActuatorRefusal(f"job {job_id} is {job['status']}, not finished", code="no_model")
        found = summary.kept(job)
        if found is not None:
            return found
        msg = (
            "This search chose no try whose model was saved."
            if kind_of(job["kind"]).holds == "search"
            else "This job kept no model to use."
        )
        raise ActuatorRefusal(msg, code="no_model")

    def has_active_jobs(self) -> bool:
        with self._lock:
            return any(j.status != "finished" for j in self._jobs.values())

    def _check_conversions(self, kind: str, *raws: Any) -> None:
        markers = ("convert_manifest.json", "gates.json", summary.CONVERT_PROGRESS)
        for raw in raws:
            if not isinstance(raw, str) or not raw.strip():
                continue
            path = Path(raw).expanduser().resolve()
            for folder in (path.parent, path):
                if any((folder / n).is_file() for n in markers):
                    outcome, blocked, _ = summary.convert_outcome(folder)
                    if outcome != "passed":
                        done = kind_of(kind).done or "compressed or exported"
                        why = guards.conversion_words(outcome, blocked)
                        raise ActuatorRefusal(
                            f"{why}, so its model cannot be {done}. Nothing was started."
                        )
                    break

    def _use_job(self, kind: str, body: dict[str, Any]) -> None:
        spec = KINDS[kind]
        if not spec.has(Is.BY_JOB) or body.get("artifact") or not body.get("job"):
            return
        jid = str(body["job"])
        model, held = self.run_model(jid)
        body["artifact"] = str(model)
        paused = kind_of((self.get(jid) or {}).get("kind")).pauses
        if spec.done and held and not paused and not body.get("export_anyway"):
            raise ActuatorRefusal(
                f"The gate of job {jid} held its model back; pass export_anyway to proceed. Nothing was started."
            )
        if spec.engine == "judge" and not body.get("against"):
            from actuator.server.chat import original_model

            body["against"] = original_model(model)
            if body["against"] is None:
                raise ActuatorRefusal(
                    f"Could not tell which model job {jid} started from: give against. Nothing was started.",
                    code="no_original_model",
                )

    def create(
        self, body: dict[str, Any], *, credentials: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        job_id = str(uuid.uuid4())
        folder = self.root / job_id
        kind = body.get("kind")
        spec = job_kind(kind)
        guards.refuse_locked(kind, body)
        project = project_name(body.get("project"))
        again = body.get("again_from")
        if again is not None and not isinstance(again, str):
            raise ActuatorRefusal("again_from must be a job id string")
        body = dict(body)
        self._use_job(kind, body)
        if spec.has(Is.EXAMPLES):
            resolve_examples(body)
        if spec.source == "job":
            source = None
            text = None
            argv = option_argv(kind, body)
        else:
            source, text, argv = job_request(kind, body, folder)
        doc = (
            guards.recipe_document(source, text)
            if (spec.has(Is.RECIPE) or spec.holds == "search")
            else None
        )
        if kind == "recipe" and doc and (doc.get("steps") or "stages" in doc):
            kind = body["kind"] = "pipeline"
            spec = KINDS[kind]
            argv = option_argv(kind, body)
        conv_refs = (
            *((body.get("artifact"),) if spec.done else ()),
            *(
                (body.get("model"), body.get("against"), (doc or {}).get("model"))
                if (spec.compressor or spec.is_pipeline)
                else ()
            ),
        )
        self._check_conversions(kind, *conv_refs)
        with self._lock:
            named = _mentioned([body, source, doc], set(self._jobs))
        guards.refuse_locked(
            kind, body, source=source, doc=doc, earlier=self.get(str(body.get("job")))
        )
        guards.refuse_unequipped(kind, body, text, doc=doc)
        report = folder / ("corpus" if spec.has(Is.CORPUS) else "report")
        if body.get("out") is not None:
            where = Path(body["out"]).resolve()
            if any(p.exists() and p.samefile(self.root) for p in (where, *where.parents)):
                raise ActuatorRefusal(
                    f"Report folder {body['out']} is inside {self.root}; choose one outside it."
                )
            report = where / job_id
        req = {k: v for k, v in body.items() if k not in ("source_text", "spec_yaml")}
        model = str((doc or {}).get("model") or "").strip()
        if spec.is_pipeline and model:
            req.setdefault("model", model)
        folder.mkdir()
        try:
            if text is not None:
                Path(source).write_text(text, encoding="utf-8")
            with self.admission_lock, self._lock:
                if not named <= set(self._jobs):
                    raise ActuatorRefusal("A run this job reads from is gone. Nothing was started.")
                if spec.source == "job":
                    source = self._resumed(body.get("job"))
                cmd = [sys.executable, "-m", runner.CLI_MODULE, *command_words(kind, body)]
                if source is not None:
                    cmd.append(source)
                cmd += argv + (
                    [spec.out_flag, str(report / spec.out_name)]
                    if spec.out_flag is not None
                    else []
                )
                parse_argv(cmd[3:])
                job = Job(
                    job_id,
                    kind,
                    str(report),
                    source or str(body.get("documents") or body.get("source") or ""),
                    cmd,
                    now(),
                    project=project,
                    again_from=again,
                    request=req,
                    credentials=dict(credentials) if credentials else None,
                )
                self._number(job)
                self._save(job, numbers=True)
                self._jobs[job_id] = job
                shown = self._shown(job)
                job.future = self._executor.submit(self._run, job)
        except BaseException:
            if job_id not in self._jobs:
                shutil.rmtree(folder, ignore_errors=True)
            raise
        self.events.publish("job.created", {"job": shown})
        return shown

    def _uses(self, job: Job, ids: set[str]) -> bool:
        given: list[Any] = [job.request, job.command, job.source]
        folder = self.root / job.id
        for path in {Path(job.source), folder / "source.yaml", folder / "concept.yaml"}:
            if path.suffix.lower() in (".yaml", ".yml") and path.exists():
                try:
                    given += yaml.safe_load_all(path.read_text(encoding="utf-8"))
                except (OSError, ValueError, yaml.YAMLError):
                    return True
        return bool(_mentioned(given, ids))

    def remove(self, job_id: str) -> bool:
        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            origins = {j.id: self._origin(j) for j in self._jobs.values()}
            going = {job.id: job}
            while True:
                more = [
                    j for j in self._jobs.values() if j.id not in going and origins[j.id] in going
                ]
                if not more:
                    break
                going |= {item.id: item for item in more}
            ids = set(going)
            if any(j.status != "finished" for j in going.values()):
                raise NotFinished(
                    "Cannot remove a run while it or a dependent job is queued or running."
                )
            for other in (j for j in self._jobs.values() if j.id not in ids):
                if other.status != "finished" and self._uses(other, ids):
                    raise NotFinished("Cannot remove a run while an active job uses its files.")
                if other.status == "finished" and kind_of(other.kind).holds == "pipeline":
                    rep = Path(other.report)
                    refs = [
                        (summary.pipeline_artifact(rep) or {}).get("path"),
                        *map(str, summary.pipeline_model(rep) or ()),
                    ]
                    if _mentioned(refs, ids):
                        name = f"Run {other.run_number}" if other.run_number else "the resuming run"
                        raise ActuatorRefusal(
                            f"Nothing was removed: {name} resumed this run and keeps its output "
                            f"here. Remove {name} first.",
                            code="in_use",
                            facts={"job": other.id},
                        )
            folders = [self.root / gid for gid in ids]
            link = next((f for f in folders if f.is_symlink()), None)
            if link is not None:
                raise ActuatorRefusal(
                    f"Nothing was removed: {link} is a symlink to {link.readlink()}."
                )
            if self.before_remove:
                self.before_remove(folders)
            aside = {f: self.root / f"{_REMOVING}{f.name}" for f in folders if f.exists()}
            for folder, held in aside.items():
                try:
                    os.rename(folder, held)
                except OSError as exc:
                    for back in (f for f in aside if aside[f].exists()):
                        os.rename(aside[back], back)
                    raise ActuatorRefusal(
                        f"{folder} could not be moved aside ({exc.strerror or 'refused'})."
                    ) from None
            for gid in ids:
                del self._jobs[gid]
            self._save(delete_ids=tuple(ids))
        for gid in ids:
            self.events.publish("job.removed", {"id": gid})
        left = []
        for held in aside.values():
            why = runner.delete_aside(held)
            if why:
                left.append(why)
        if left:
            raise ActuatorRefusal(
                f"Removed from the list, but {'; '.join(left)} could not be fully deleted."
            )
        return True

    def _group(self, job: Job) -> int | None:
        if job.process is not None:
            return job.process.pid
        return job.pid if job.pid and runner.held(self.root / job.id / runner.LOCK_NAME) else None

    def _exit_code(self, job: Job) -> int | None:
        with suppress(OSError, ValueError):
            return int(self.exit_path(job.id).read_text(encoding="utf-8"))
        return None

    def _ended_at(self, job: Job) -> str:
        with suppress(OSError):
            return datetime.fromtimestamp(self.exit_path(job.id).stat().st_mtime, UTC).isoformat(
                timespec="microseconds"
            )
        return now()

    def _take_up(self, job: Job) -> bool:
        kept = summary.read_json(self.root / job.id / "process.json")
        if kept:
            job.tasks = kept.get("tasks")
            job.pid = kept["pid"] if isinstance(kept.get("pid"), int) else None
        if self._group(job) is not None:
            return True
        job.pid = None
        code = self._exit_code(job)
        if code is None:
            return False
        self._note(job, "it ended while no server was watching it")
        job.status = "finished"
        job.exit_code = code
        job.finished_at = self._ended_at(job)
        runner.remove_tasks(job.tasks, job.id)
        return False

    def _finish(self, job: Job, *, waited: int | None = None) -> None:
        recorded = self._exit_code(job)
        group = job.process.pid if job.process is not None else job.pid
        left = bool(group) and os.name == "posix" and pgid_alive(group)
        unended = not runner.end_group(group, asked=job.stopping)
        code = recorded if waited is None else waited
        note = ""
        if unended:
            note = "Actuator could not end every process of this job."
        elif code is None:
            note = "Process ended without writing an exit code."
        elif recorded is not None and recorded < 0:
            sig = -recorded
            if sig == signal.SIGTERM and job.stop_requested and kind_of(job.kind).pauses:
                done = (Path(job.report) / "convert_manifest.json").is_file()
                note = (
                    "Paused in a check: the model and finished checks are kept; Resume does the rest."
                    if done
                    else "Paused: earlier checkpoints are kept, and Resume goes on from them."
                )
            else:
                try:
                    sname = signal.Signals(sig).name
                except ValueError:
                    sname = f"signal {sig}"
                tail = ": out of memory, or killed from outside" if sname == "SIGKILL" else ""
                note = f"Command ended by {sname}{tail}."
        elif left:
            note = "Actuator ended processes left running by the job."
        if note and (unended or not job.stopping):
            self._note(job, note)
        with self._lock:
            job.status = "finished"
            job.exit_code = code
            job.finished_at = now() if waited is not None else self._ended_at(job)
            job.cancelled = job.stopping and code != 0 and not unended
            job.lost = unended or (code is None and not job.stopping)
            self._changed(job)
        runner.remove_tasks(job.tasks, job.id)

    def _watch(self, job: Job) -> None:
        while self._exit_code(job) is None and runner.held(self.root / job.id / runner.LOCK_NAME):
            time.sleep(1.0)
        self._finish(job)

    def _resumed(self, earlier: Any) -> str:
        from actuator.cli._main import _is_pipeline_run_dir, pipeline_resume_point, resume_point

        job = self._jobs.get(earlier) if isinstance(earlier, str) else None
        if job is None:
            raise ActuatorRefusal(f"give job, the stopped job id to resume; {earlier!r} is unknown")
        if job.status != "finished":
            raise ActuatorRefusal(f"job {earlier} is {job.status}; cancel it before resuming")
        report = Path(job.report)
        if kind_of(job.kind).is_pipeline or _is_pipeline_run_dir(report):
            guards.refuse_unready_pipeline(
                guards.recipe_document(pipeline_resume_point(report)), "Resuming this pipeline"
            )
            return job.report
        resume_point(report)
        for path in (report / "recipe.yaml", report / "recipe.toml", job.source or None):
            guards.refuse_locked("recipe", {}, doc=guards.recipe_document(path))
        return job.report

    def stop(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            report = Path(job.report)
            spec = kind_of(job.kind)
            if spec.pauses:
                if job.status != "running" or job.stopping:
                    state = "being cancelled" if job.stopping else job.status
                    raise ActuatorRefusal(
                        f"Only a running conversion can be paused: this one is {state}."
                    )
                started = (report / summary.CONVERT_PROGRESS).is_file() or (
                    summary.convert_place(report) is not None
                )
                if not started:
                    raise ActuatorRefusal(
                        "This conversion has not started training yet; cancel it or wait."
                    )
                if os.name != "posix":
                    raise ActuatorRefusal(
                        "Pausing a conversion is not available on Windows yet; cancel instead."
                    )
                group = self._group(job)
                if group is None:
                    raise ActuatorRefusal(
                        "Cannot reach this conversion's process to pause; cancel instead."
                    )
                if not job.stop_requested:
                    with suppress(ProcessLookupError):
                        os.killpg(group, signal.SIGTERM)
            else:
                if not spec.has(Is.KEEPS) and not (spec.is_pipeline and summary.multi_step(report)):
                    raise ActuatorRefusal(
                        f"A {job.kind} job trains no single model to keep; cancel it instead."
                    )
                if job.status != "running":
                    raise ActuatorRefusal(
                        f"Only a running job can be stopped and kept: this one is {job.status}."
                    )
                if summary.progress(report)["step"] is None and not (
                    summary.completed_pipeline_steps(report)
                ):
                    raise ActuatorRefusal(
                        "This run has not finished its first training steps yet; cancel it or wait."
                    )
                if summary.training_ended(report):
                    if not job.stop_requested and not job.late_stop_noted:
                        job.late_stop_noted = True
                        self._note(job, _LATE_STOP)
                    return self._shown(job)
                launch.request_stop(job.report)
            job.stop_requested = True
            return self._changed(job)

    def resume(self, job_id: str) -> dict[str, Any] | None:
        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if not kind_of(job.kind).pauses:
                raise ActuatorRefusal(f"A {job.kind} job resumes with kind='resume'.")
            if job.status != "finished":
                raise ActuatorRefusal(f"This conversion is {job.status}; resume once it ends.")
            if not summary.convert_resumable(job.summary()):
                raise ActuatorRefusal(
                    "This conversion has nothing left to resume; start a new one."
                )
            guards.refuse_unequipped(job.kind, dict(job.request or {}), None)
            for name in (runner.EXIT_NAME, "refusal.json", "process.json"):
                (self.root / job.id / name).unlink(missing_ok=True)
            fresh = Job(
                job.id,
                job.kind,
                job.report,
                job.source,
                job.command,
                job.created_at,
                **{k: getattr(job, k) for k in _OPTIONAL},
            )
            self._jobs[job.id] = fresh
            self._note(fresh, "Resumed: carrying on from its last saved place.")
            shown = self._changed(fresh)
            fresh.future = self._executor.submit(self._run, fresh)
        return shown

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                if job.future:
                    job.future.cancel()
                job.cancelled = True
                self._not_started(job, "it was cancelled while queued")
                return self._shown(job)
            if job.status == "finished" or job.stopping:
                return self._shown(job)
            job.stopping = True
            self._changed(job)
        unwatched = job.process is None and job.future is not None and job.future.cancel()
        group = self._group(job)
        if os.name == "posix":
            runner.end_group(group)
        elif group is not None:
            subprocess.run(["taskkill", "/PID", str(group), "/T", "/F"], timeout=60, check=False)
        if unwatched:
            self._finish(job)
        elif job.future is not None:
            wait([job.future], timeout=5.0)
        return self.get(job_id)

    def _run(self, job: Job) -> None:
        note = self.before_start() if self.before_start else None
        with self._lock:
            if job.status != "queued":
                return
            job.status = "running"
            job.started_at = now()
            try:
                job.tasks = tempfile.mkdtemp(prefix=f"{runner.TASKS_PREFIX}{job.id}-")
                env = {
                    **os.environ,
                    "PYTHONUNBUFFERED": "1",
                    "ACTUATOR_REFUSAL_FILE": str(self.refusal_path(job.id)),
                    launch.TASKS_PARENT_ENV: job.tasks,
                }
                if job.credentials:
                    handed = Path(job.tasks) / "credentials.json"
                    atomic_write_text(handed, json.dumps(job.credentials), mode=0o600)
                    env |= {
                        "ACTUATOR_CREDENTIAL_FILE": str(handed),
                        "ACTUATOR_CREDENTIAL_EPHEMERAL": "1",
                    }
                if note:
                    self._note(job, note)
                cmd = [
                    sys.executable,
                    "-m",
                    runner.RUNNER_MODULE,
                    str(self.exit_path(job.id)),
                    *job.command,
                ]
                with self.log_path(job.id).open("ab") as log:
                    job.process = subprocess.Popen(
                        cmd,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=(os.name == "posix"),
                        env=env,
                    )
                job.pid = job.process.pid
                with suppress(OSError):
                    atomic_write_json(
                        self.root / job.id / "process.json", {"pid": job.pid, "tasks": job.tasks}
                    )
            except OSError as exc:
                job.started_at = None
                self._not_started(
                    job,
                    hide_secrets(
                        f"its process could not be started: {type(exc).__name__}: {exc}",
                        job.credentials,
                    ),
                )
                runner.remove_tasks(job.tasks, job.id)
                return
            finally:
                job.credentials = None
            self._changed(job)
        self._finish(job, waited=job.process.wait())

    def _not_started(self, job: Job, reason: str) -> None:
        job.status = "finished"
        job.finished_at = now()
        job.credentials = None
        self._note(job, reason)
        self._changed(job)

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        for job in self.jobs():
            if job["status"] != "finished":
                self.cancel(job["id"])
        self._executor.shutdown()
        self._held.close()
