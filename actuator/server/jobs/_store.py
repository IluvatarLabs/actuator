# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Resilient disk-backed JobStore with process adoption, project grouping, and atomic mirroring."""

from __future__ import annotations

import json
import os
import shutil
import signal
import sys
import threading
import time
import uuid
from collections.abc import Callable, Mapping
from concurrent.futures import ThreadPoolExecutor
from contextlib import suppress
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.server.jobs import _options as _opt
from actuator.server.jobs import _process as _proc
from actuator.server.jobs import _request as _req
from actuator.server.jobs._options import RootInUse
from actuator.server.jobs._process import EventBus, Job, logger
from actuator.server.jobs._store_lifecycle import (
    _JobStoreLifecycleMixin,
    _request_stop_active_steps as _request_stop_active_steps,
)

try:
    import fcntl as _fcntl
except ImportError:
    _fcntl = None


class JobStore(_JobStoreLifecycleMixin):
    """In-memory job registry mirrored atomically to disk, resilient to corrupt records."""

    def __init__(self, root: str | Path, *, max_jobs: int = 1) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        self._root_lock = (self.root / _proc.LOCK_NAME).open("a+", encoding="utf-8")
        in_use = RootInUse(
            (
                f"{self.root} is in use by another `actuator serve`; stop that server, or "
                "pass another --root"
            )
        )
        if _fcntl is not None:
            try:
                _fcntl.flock(self._root_lock, _fcntl.LOCK_EX | _fcntl.LOCK_NB)
            except BlockingIOError:
                self._root_lock.close()
                raise in_use from None
        else:
            import msvcrt

            try:
                self._root_lock.seek(0)
                msvcrt.locking(self._root_lock.fileno(), msvcrt.LK_NBLCK, 1)
            except OSError:
                self._root_lock.close()
                raise in_use from None
        with suppress(OSError):
            self._root_lock.seek(0)
            self._root_lock.truncate()
            self._root_lock.write(f"{os.getpid()}\n")
            self._root_lock.flush()

        self.admission_lock = threading.RLock()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        self.quarantined: list[dict[str, str]] = []
        self.events = EventBus()

        for leftover in self.root.glob(f"{_proc.REMOVING}*"):
            try:
                if leftover.is_symlink():
                    leftover.unlink()
                else:
                    shutil.rmtree(leftover)
            except OSError as exc:
                logger.warning("could not delete %s left by removal (%s)", leftover, exc)

        self._executor = ThreadPoolExecutor(max_workers=max_jobs)
        self._load_recorded()
        self.before_start: Callable[[], str | None] | None = None
        self.before_remove: Callable[[list[Path]], None] | None = None

    def _quarantine(self, job_dir: Path, reason: str) -> None:
        quarantine_root = self.root / _proc.QUARANTINE_DIR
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
        self.quarantined.append({"id": job_dir.name, "quarantined_to": str(dest), "reason": reason})

    def _load_recorded(self) -> None:
        for path in sorted(self.root.glob("*/job.json")):
            parent = path.parent
            if parent.name.startswith(_proc.REMOVING) or parent.name in (
                _proc.QUARANTINE_DIR,
                ".uploads",
            ):
                continue
            try:
                raw = json.loads(path.read_text(encoding="utf-8"))
                if not isinstance(raw, dict):
                    raise TypeError("job.json root is not a JSON object")
                job = Job(
                    **{key: raw[key] for key in _opt.SUMMARY_KEYS if key not in _opt.LATER_KEYS},
                    **{key: raw.get(key, unset) for key, unset in _opt.LATER_KEYS.items()},
                    **{key: raw.get(key, unset) for key, unset in _opt.OPTIONAL_KEYS.items()},
                )
                if not _proc._canonical_id(job.id) or job.id != parent.name:
                    raise ValueError(
                        (
                            f"its id {job.id!r} is not one this server gives to the job in "
                            f"{parent.name}"
                        )
                    )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._quarantine(parent, f"{type(exc).__name__}: {exc}")
                continue
            if (
                not isinstance(job.run_number, int)
                or isinstance(job.run_number, bool)
                or job.run_number < 1
            ):
                job.run_number = None
            job.exit_file = str(self.root / job.id / _proc.EXIT_NAME)
            if job.status == "running" and self._take_up(job):
                job.future = self._executor.submit(self._watch, job)
            elif job.status != "finished":
                job.status = "finished"
                job.exit_code = None
                job.lost = True
                if job.started_at is None:
                    self._note(job, "the server stopped while it was queued")
                self._mirror(job)
            self._jobs[job.id] = job
        with self._lock:
            self._numbers = self._read_projects()
            for job in sorted(self._jobs.values(), key=lambda j: j.created_at):
                if job.kind in _opt.NUMBERED and job.run_number is None:
                    self._number(job)
                    self._mirror(job)
                elif job.run_number is not None:
                    project = _proc._derive_project(job)
                    self._numbers[project] = max(self._numbers.get(project, 0), job.run_number)
            self._write_projects()

    def _read_projects(self) -> dict[str, int]:
        path = self.root / _proc.PROJECTS_NAME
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
        target = self.root / _proc.PROJECTS_NAME
        listed = {name: {"last_run_number": n} for name, n in sorted(self._numbers.items())}
        try:
            atomic_write_json(target, listed, indent=2)
        except OSError as exc:
            logger.warning("could not record the projects' run numbers in %s: %s", target, exc)

    def _number(self, job: Job) -> None:
        if job.kind not in _opt.NUMBERED or job.run_number is not None:
            return
        project = _proc._derive_project(job)
        held = [
            o.run_number
            for o in self._jobs.values()
            if o.run_number is not None and _proc._derive_project(o) == project
        ]
        job.run_number = max([self._numbers.get(project, 0), *held]) + 1
        self._numbers[project] = job.run_number

    def _take_up(self, job: Job) -> bool:
        try:
            recorded = json.loads(
                (self.root / job.id / _proc.PROCESS_NAME).read_text(encoding="utf-8")
            )
            job.pid = int(recorded["pid"])
            job.started = str(recorded["started"])
            tasks = recorded.get("tasks")
            boot = recorded.get("boot_id")
            job.tasks = tasks if isinstance(tasks, str) else None
            job.boot = boot if isinstance(boot, str) and boot else None
        except (OSError, ValueError, KeyError, TypeError):
            return False
        if _proc._running(job):
            exit_file = job.exit_file or (self.root / job.id / _proc.EXIT_NAME)
            if job.pid is not None and _proc._is_runner(job.pid, job.id, exit_file):
                logger.info("job %s is still running (process %s); watching it", job.id, job.pid)
                return True
            logger.warning(
                (
                    "job %s: process %s is running but is not this job's runner, so it is "
                    "neither taken up nor signalled"
                ),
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
        _proc._remove_tasks(job.tasks, job.id)
        return False

    def _left_running(self, job: Job) -> bool:
        if job.pid is None or (job.boot and job.boot != _proc._boot_id()):
            return False
        return _proc._left_group(job.pid, job.id)

    def _exit_code(self, job: Job) -> int | None:
        try:
            return int((self.root / job.id / _proc.EXIT_NAME).read_text(encoding="utf-8").strip())
        except (OSError, ValueError):
            return None

    def _ended_at(self, job: Job) -> str:
        try:
            written = (self.root / job.id / _proc.EXIT_NAME).stat().st_mtime
        except OSError:
            return _opt._now()
        return datetime.fromtimestamp(written, UTC).isoformat(timespec="microseconds")

    def _runner_gone(self, job: Job, *, recorded: int | None, waited: int | None) -> None:
        group = job.process.pid if job.process is not None else job.pid
        if job.stopping:
            if group is not None and os.name == "posix":
                _proc._end_group(group, terminate=False)
                job.unended = not _proc._gone_after_kill(group)
            return
        linux = sys.platform.startswith("linux")
        left = group is not None and _proc._end_group(
            group, terminate=not (linux and recorded is None)
        )
        ended_too = "; what it had started was ended with it" if left else ""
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
                (
                    "The job's process was ended from outside Actuator by the signal "
                    f"{_proc._signal_name(-waited)} before its command finished{ended_too}."
                ),
            )
        elif recorded is None and waited is None:
            self._note(
                job,
                (
                    "The job's process ended without writing down how its command ended: it "
                    f"was ended from outside Actuator{ended_too}."
                ),
            )
        elif paused and recorded is not None and recorded < 0:
            if (Path(job.report) / "convert_manifest.json").is_file():
                self._note(
                    job,
                    (
                        "Paused in a check: Actuator asked it to stop (Pause) and it ended "
                        "at once. Nothing was lost: the model is saved and every check that "
                        "reported is kept, so Resume runs each check that has no report."
                    ),
                )
            else:
                self._note(
                    job,
                    (
                        "Paused while starting or resuming before the next step: Actuator "
                        "asked it to stop (Pause) and it ended at once. Any checkpoint saved "
                        "earlier is kept."
                    ),
                )
            if left:
                self._note(job, "What it had started was ended with it.")
        elif recorded is not None and recorded < 0:
            why = (
                (
                    ": the system sends it when this computer runs out of memory, and a "
                    "person or another program can send it too"
                )
                if -recorded == signal.SIGKILL
                else ", from outside Actuator"
            )
            self._note(
                job,
                (
                    f"Its command was ended by the signal {_proc._signal_name(-recorded)} "
                    f"before it finished{why}."
                ),
            )
            if left:
                self._note(job, "What it had started was ended with it.")
        elif left:
            self._note(job, "Actuator ended the processes it had left running.")

    def _watch(self, job: Job) -> None:
        while _proc._running(job):
            time.sleep(_proc.WATCH_EVERY)
        self._runner_gone(job, recorded=self._exit_code(job), waited=None)
        self._finish_taken_up(job)

    def _finish_taken_up(self, job: Job) -> None:
        code = self._exit_code(job)
        if job.unended:
            self._note(job, _proc._UNENDED)
        with self._lock:
            job.status, job.exit_code, job.finished_at = "finished", code, self._ended_at(job)
            job.cancelled = job.stopping and code != 0 and not job.unended
            job.lost = (code is None and not job.stopping) or job.unended
            self._mirror(job)
            shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        _proc._remove_tasks(job.tasks, job.id)

    def log_path(self, job_id: str) -> Path:
        return self.root / job_id / _proc.LOG_NAME

    def events_path(self, job_id: str) -> Path:
        return self.root / job_id / _proc.EVENTS_NAME

    def refusal_path(self, job_id: str) -> Path:
        return self.root / job_id / _proc.REFUSAL_NAME

    def jobs(self, project: str | None = None) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            summaries = [self._shown(job) for job in ordered]
        return (
            [item for item in summaries if item.get("project") == project]
            if project is not None
            else summaries
        )

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else self._shown(job)

    def _shown(self, job: Job) -> dict[str, Any]:
        return {**job.summary(), "project": _proc._derive_project(job)}

    def origin(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            reports = [
                (e.id, Path(e.report))
                for e in self._jobs.values()
                if isinstance(e.report, str) and Path(e.report).is_absolute()
            ]
            found = _proc._origin(job, self._jobs, reports)
            return None if found is None else self._shown(self._jobs[found])

    def projects(self) -> list[dict[str, Any]]:
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            groups: dict[str, list[Job]] = {}
            for job in ordered:
                groups.setdefault(_proc._derive_project(job), []).append(job)
            result = []
            for name, members in groups.items():
                runs = [j for j in members if j.kind in _opt.RUNS]
                result.append(
                    {
                        "name": name,
                        "job_ids": [j.id for j in members],
                        "run_count": len(runs),
                        "job_count": len(members),
                        "active": any(j.status != "finished" for j in members),
                        "latest_job_id": members[0].id,
                        "latest_finished": next(
                            (j.id for j in runs if j.status == "finished"), None
                        ),
                        "updated_at": members[0].created_at,
                        "examples": _proc._project_examples(members),
                    }
                )
            return result

    def rename_project(self, name: Any, to: Any) -> dict[str, Any] | None:
        if not isinstance(name, str):
            raise ActuatorRefusal("give name, the project to rename")
        new = _opt.project_name(to, what="to")
        if new is None:
            raise ActuatorRefusal("give to, the project's new name")
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            names = {job.id: _proc._derive_project(job) for job in ordered}
            members = [job for job in ordered if names[job.id] == name]
            if not members:
                return None
            if new != name and new in names.values():
                raise ActuatorRefusal(
                    f"A project named {new!r} already exists; projects are renamed, never merged."
                )
            prior_new = self._numbers.get(new, 0) if new != name else 0
            next_num = prior_new
            new_numbers: dict[str, int | None] = {}
            for job in sorted(members, key=lambda j: (j.run_number or 0, j.created_at)):
                if job.kind in _opt.NUMBERED and job.run_number is not None:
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
                    prev_project = job.project
                    prev_number = job.run_number
                    job.project = new
                    job.run_number = new_numbers[job.id]
                    target = self.root / job.id / "job.json"
                    tmp = target.with_suffix(".json.rename.tmp")
                    tmp.write_text(
                        json.dumps(job.summary(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
                    )
                    job.project = prev_project
                    job.run_number = prev_number
                    staged.append((job, tmp, target))
            except OSError as exc:
                for _, tmp, _ in staged:
                    tmp.unlink(missing_ok=True)
                raise ActuatorRefusal(f"Could not rename project {name!r}: {exc}") from None
            for job, tmp, target in staged:
                tmp.replace(target)
                job.project = new
                job.run_number = new_numbers[job.id]
            self._numbers[new] = max(
                self._numbers.get(new, 0),
                next_num,
                self._numbers.get(name, 0) if prior_new == 0 else 0,
            )
            self._write_projects()
        self.events.publish("project.renamed", {"from": name, "to": new})
        return {"name": new, "previous": name, "count": len(members)}

    def run_model(self, job_id: str) -> tuple[Path, bool]:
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
        found = kept(summary)
        if found is None and job.kind in ("compress-rotate", "compress-prune", "compress-recover"):
            report = Path(summary["report"])
            if (report / "config.json").is_file() or (report / "adapter_config.json").is_file():
                found = (report, False)
        if found is None and job.kind in ("pipeline", "resume"):
            found = _req._pipeline_kept_model(Path(summary["report"]))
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
        if (not isinstance(raw_path, str)) or (not raw_path.strip()):
            return
        convert_dir = _req._convert_folder_for(Path(raw_path))
        if convert_dir is None:
            return
        from actuator.server.summary import convert_outcome

        matched_summary = None
        matched_id = fallback_id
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
            raise _req._convert_export_refusal(kind, outcome, blocked_by, job_id=matched_id)

    def create(
        self, body: dict[str, Any], *, credentials: Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        from actuator.server.corpus import (
            collect_secret_values,
            sanitize_secret_text,
            strip_pull_credentials,
        )

        if isinstance(body, Mapping) and body.get("kind") == "corpus-pull":
            sanitized_body, inline_creds = strip_pull_credentials(body)
            merged_creds: dict[str, Any] = dict(inline_creds)
            if isinstance(credentials, Mapping):
                for ckey, cval in credentials.items():
                    if cval is not None and cval != "":
                        merged_creds[str(ckey)] = cval
            secret_values = collect_secret_values(merged_creds)
            ephemeral_creds = merged_creds or None
        else:
            sanitized_body = body
            secret_values = []
            ephemeral_creds = None
        try:
            return self._create_sanitized(sanitized_body, ephemeral_credentials=ephemeral_creds)
        except ActuatorRefusal as exc:
            if secret_values:
                raise ActuatorRefusal(
                    sanitize_secret_text(str(exc), secret_values),
                    code=exc.code,
                    facts=exc.facts,
                    remedies=exc.remedies,
                ) from None
            raise

    def _resolve_by_job(self, kind: str, resolved_body: dict[str, Any]) -> str | None:
        if kind not in _opt.BY_JOB or resolved_body.get("artifact") or not resolved_body.get("job"):
            return None
        by_job_id = str(resolved_body["job"])
        model, held = self.run_model(by_job_id)
        resolved_body["artifact"] = str(model)
        with self._lock:
            ref_job = self._jobs.get(by_job_id)
            ref_summary = ref_job.summary() if ref_job is not None else None
        if (
            kind in ("export", "push")
            and ref_summary is not None
            and ref_summary.get("kind") == "convert"
        ):
            from actuator.server.summary import convert_outcome

            outcome, blocked_by, _ = convert_outcome(Path(ref_summary["report"]), job=ref_summary)
            if outcome != "passed":
                raise _req._convert_export_refusal(kind, outcome, blocked_by, job_id=by_job_id)
        elif kind in ("export", "push") and held and not resolved_body.get("export_anyway"):
            raise ActuatorRefusal(
                f"The gate of job {resolved_body['job']} held its model back, so it is "
                f"{'exported' if kind == 'export' else 'uploaded'} only when you choose to "
                f"({'Export' if kind == 'export' else 'Push'} Anyway: export_anyway in the request). Nothing was started."
            )
        if kind == "eval" and not resolved_body.get("against"):
            from actuator.server.chat import _resolve_base_model

            original = _resolve_base_model(Path(resolved_body["artifact"]))
            if original is None:
                raise ActuatorRefusal(
                    f"Could not tell which model job {resolved_body['job']} started from, so there is nothing to judge it against: "
                    "give against, the original model (a model folder or owner/name). Nothing was started.",
                    code="no_original_model",
                )
            resolved_body["against"] = original
        return by_job_id

    def _validate_create_guards(
        self, kind: str, resolved_body: dict[str, Any], source: str | None, text: str | None
    ) -> None:
        import actuator.server.jobs as _jobs_pkg

        if kind in ("pipeline", "compress-rotate", "compress-prune", "compress-recover"):
            self._refuse_blocked_conversion_path(kind, resolved_body.get("model"))
            if kind == "compress-recover":
                self._refuse_blocked_conversion_path(kind, resolved_body.get("against"))
            if kind == "pipeline":
                doc = _req._recipe_doc(source, text)
                if isinstance(doc, dict):
                    self._refuse_blocked_conversion_path(kind, doc.get("model"))
        if kind in ("pipeline", "recipe") and _req._pipeline_uses_abliteration(source, text):
            from actuator.server import settings

            if not settings.abliteration_allowed():
                raise ActuatorRefusal(
                    settings.ABLITERATION_LOCKED_REASON, code="abliteration_locked"
                )
        if self._requests_vocab_trim(kind, resolved_body, source, text):
            _req._enforce_vocab_trim_allowed()
        _jobs_pkg.refuse_unequipped(kind, resolved_body, text)
        if kind == "pipeline" and _req._pipeline_needs_llmcompressor(source, text):
            _req.refuse_missing_llmcompressor("This pipeline")
        if kind == "pipeline" and _req._pipeline_checks_vllm(source, text):
            _req.refuse_unchecked_vllm(require_vllm=_req._pipeline_vllm_needs_fp8_kv(source, text))
        elif kind == "eval" and _req._eval_checks_vllm(resolved_body):
            _req.refuse_unchecked_vllm(
                require_vllm=str(resolved_body.get("kv_quant") or "").strip().lower() == "fp8"
            )

    def _reverify_under_lock(
        self,
        kind: str,
        resolved_body: dict[str, Any],
        source: str | None,
        text: str | None,
        by_job_id: str | None,
        referenced_existing: list[Path],
    ) -> None:
        if by_job_id is not None:
            current_model, _ = self.run_model(by_job_id)
            cp = Path(current_model)
            if not (
                cp.is_dir() or (kind == "eval" and cp.is_file() and cp.suffix.lower() == ".gguf")
            ):
                raise ActuatorRefusal(
                    f"artifact {str(current_model)!r} is not a directory this server can read",
                    code="no_model",
                )
        source_key = _opt.SOURCE_KEYS.get(kind)
        if source_key is not None and kind in _opt.FOLDER_SOURCES and source is not None:
            _req._validate_model_source(kind, source_key, source)
        elif (
            kind == "pipeline"
            and text is None
            and source is not None
            and not Path(source).is_file()
        ):
            raise ActuatorRefusal(
                (
                    "recipe "
                    f"{resolved_body.get('recipe') or resolved_body.get('source_path')!r} is "
                    "not a file this server can read"
                )
            )
        elif (
            kind == "generate"
            and resolved_body.get("documents") is not None
            and not Path(str(resolved_body["documents"])).expanduser().exists()
        ):
            raise ActuatorRefusal(
                f"documents {resolved_body['documents']!r} is not a path this server can read"
            )
        elif resolved_body.get("source_path") is not None and source is not None:
            if source.startswith("harbor:") and not Path(source.removeprefix("harbor:")).is_dir():
                raise ActuatorRefusal(
                    (
                        f"source_path {resolved_body['source_path']!r} is not a folder this "
                        "server can read"
                    )
                )
            if not source.startswith("harbor:") and not Path(source).is_file():
                raise ActuatorRefusal(
                    (
                        f"source_path {resolved_body['source_path']!r} is not a file this "
                        "server can read"
                    )
                )
        for ref_path in referenced_existing:
            if not ref_path.exists():
                raise ActuatorRefusal(
                    (
                        f"Referenced path {ref_path} was removed before this job could start; "
                        "nothing was started."
                    )
                )

    def _create_sanitized(
        self, body: dict[str, Any], *, ephemeral_credentials: dict[str, Any] | None = None
    ) -> dict[str, Any]:
        kind = body.get("kind")
        if kind not in _opt.COMMANDS:
            raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(_opt.COMMANDS)}")
        if kind == "abliterate" and _req._abliterate_requires_expert_unlock(body):
            from actuator.server import settings

            if not settings.abliteration_allowed():
                raise ActuatorRefusal(
                    settings.ABLITERATION_LOCKED_REASON, code="abliteration_locked"
                )
        if kind in (
            "export",
            "compress",
            "compress-rotate",
            "compress-prune",
            "compress-recover",
        ) and _req._is_trim_vocab_enabled(body.get("trim_vocab")):
            _req._enforce_vocab_trim_allowed()
        if kind == "train" and self._requests_vocab_trim("train", body, None, None):
            _req._enforce_vocab_trim_allowed()
        proj = _opt.project_name(body.get("project"))
        again_from = body.get("again_from")
        if again_from is not None and not isinstance(again_from, str):
            raise ActuatorRefusal("again_from must be a job id string")
        job_id = str(uuid.uuid4())
        directory = self.root / job_id
        resolved_body = dict(body)
        by_job_id = self._resolve_by_job(kind, resolved_body)
        if kind in ("export", "push"):
            self._refuse_blocked_conversion_path(
                kind, resolved_body.get("artifact"), fallback_id=by_job_id
            )
        if kind in ("pipeline", "recipe", "eval"):
            _opt.resolve_examples(resolved_body)
        source, text, opts = (
            (None, None, _opt.option_argv(kind, resolved_body))
            if kind == "resume"
            else _req.job_request(kind, resolved_body, directory)
        )
        doc = _req._recipe_doc(source, text) if kind in ("recipe", "pipeline") else None
        if kind == "recipe":
            from actuator.recipes import stages

            if stages.is_stages_pipeline_document(doc) or (
                isinstance(doc, Mapping)
                and isinstance(doc.get("steps"), list)
                and bool(doc.get("steps"))
            ):
                kind, resolved_body["kind"] = "pipeline", "pipeline"
                opts = _opt.option_argv("pipeline", resolved_body)
        self._validate_create_guards(kind, resolved_body, source, text)

        out = resolved_body.get("out")
        if out is not None:
            folder = Path(out).resolve()
            if any(
                os.path.exists(p) and os.path.samefile(p, self.root)
                for p in (folder, *folder.parents)
            ):
                raise ActuatorRefusal(
                    f"The report folder (out) {out} is inside {self.root}, the folder this server keeps its jobs in; "
                    "choose a folder outside it, or none, and the report is kept with the job."
                )
            report = folder / job_id
        else:
            report = directory / ("corpus" if kind in ("corpus-build", "corpus-pull") else "report")

        referenced_existing = _proc._collect_referenced_paths(
            kind, resolved_body, source, text, directory
        )
        request = {k: v for k, v in resolved_body.items() if k not in ("source_text", "spec_yaml")}
        if (kind == "pipeline") and ("model" not in request) and (isinstance(doc, Mapping)):
            m = doc.get("model")
            if (isinstance(m, str)) and (m.strip()):
                request["model"] = m.strip()
        made = False
        try:
            directory.mkdir()
            made = True
            if text is not None and source is not None:
                Path(source).write_text(text, encoding="utf-8")
            with self.admission_lock:
                self._reverify_under_lock(
                    kind, resolved_body, source, text, by_job_id, referenced_existing
                )
                with self._lock:
                    if kind == "resume":
                        source = self._resumed(resolved_body.get("job"))
                    command = [
                        sys.executable,
                        "-m",
                        "actuator.cli",
                        *_opt.command_words(kind, resolved_body),
                    ]
                    if source is not None:
                        command.append(source)
                    command.extend(opts)
                    report_flag = _opt.REPORT_FLAGS[kind]
                    if report_flag is not None:
                        command += [
                            report_flag,
                            str(report / _opt.FILTERED if kind == "data-filter" else report),
                        ]
                    _opt.parse_argv(command[3:])
                    job = Job(
                        job_id,
                        kind,
                        str(report),
                        source
                        or str(resolved_body.get("documents") or resolved_body.get("source") or ""),
                        command,
                        _opt._now(),
                        project=proj,
                        again_from=again_from,
                        request=request,
                        ephemeral_credentials=ephemeral_credentials,
                    )
                    job.exit_file = str(directory / _proc.EXIT_NAME)
                    if kind in _opt.NUMBERED:
                        self._number(job)
                        self._write_projects()
                    job.future = self._executor.submit(self._run, job)
                    self._jobs[job_id] = job
                    self._mirror(job)
                    shown = self._shown(job)
        except BaseException:
            if made and job_id not in self._jobs:
                shutil.rmtree(directory, ignore_errors=True)
            raise
        self.events.publish("job.created", {"job": shown})
        return shown

    def close(self) -> None:
        self._executor.shutdown(wait=False, cancel_futures=True)
        for summary in self.jobs():
            if summary["status"] != "finished":
                self.cancel(summary["id"])
        self._executor.shutdown()
        if _fcntl is None:
            import msvcrt

            with suppress(OSError):
                self._root_lock.seek(0)
                msvcrt.locking(self._root_lock.fileno(), msvcrt.LK_UNLCK, 1)
        self._root_lock.close()
