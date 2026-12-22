# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""JobStore lifecycle control (stop/pause/resume/cancel), safe removal, execution, and mirroring."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
from collections.abc import Mapping
from concurrent.futures import wait
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.server.jobs import _options as _opt
from actuator.server.jobs import _process as _proc
from actuator.server.jobs import _request as _req
from actuator.server.jobs._options import NotFinished
from actuator.server.jobs._process import Job, logger


def _request_stop_active_steps(report: Path) -> None:
    from actuator.cli.launch import request_stop

    steps_dir = report / "steps"
    if not steps_dir.is_dir():
        return
    for step_dir in sorted(steps_dir.iterdir()):
        if (
            step_dir.is_dir()
            and not step_dir.name.startswith(".")
            and not (step_dir / "receipt.json").is_file()
        ):
            with suppress(OSError):
                request_stop(step_dir)


class _JobStoreLifecycleMixin:
    """Lifecycle, removal, subprocess execution, and disk-mirroring methods for ``JobStore``."""

    def _resume_requests_vocab_trim(self: Any, earlier: Any) -> bool:
        with self._lock:
            job = self._jobs.get(earlier) if isinstance(earlier, str) else None
        if job is None:
            return False
        report_dir = Path(job.report)
        if any(
            (c := report_dir / n).is_file() and _req._yaml_file_requests_vocab_trim(c)
            for n in ("recipe.yaml", "recipe.toml", "pipeline.yaml")
        ):
            return True
        receipt_file = report_dir / "receipt.json"
        if receipt_file.is_file():
            with suppress(OSError, UnicodeDecodeError, ValueError):
                receipt = json.loads(receipt_file.read_text(encoding="utf-8"))
                if isinstance(receipt, Mapping):
                    if _req._doc_requests_vocab_trim(receipt.get("recipe")):
                        return True
                    run_source = (
                        (receipt.get("run") or {}).get("source")
                        if isinstance(receipt.get("run"), Mapping)
                        else None
                    )
                    if (isinstance(run_source, str)) and (run_source.strip()):
                        sp = Path(run_source).expanduser()
                        if (sp.is_file()) and (_req._yaml_file_requests_vocab_trim(sp)):
                            return True
        if (job.kind in ("recipe", "pipeline")) and (job.source):
            js = Path(job.source).expanduser()
            if js.is_file():
                return _req._yaml_file_requests_vocab_trim(js)
        return False

    def _requests_vocab_trim(
        self: Any, kind: str, resolved_body: Mapping[str, Any], source: str | None, text: str | None
    ) -> bool:
        if kind in ("export", "compress", "compress-rotate", "compress-prune", "compress-recover"):
            return _req._is_trim_vocab_enabled(resolved_body.get("trim_vocab"))
        if kind == "train":
            overrides = resolved_body.get("overrides")
            if isinstance(overrides, Mapping):
                if _req._is_trim_vocab_enabled(
                    overrides.get("export.trim_vocab")
                ) or _req._doc_requests_vocab_trim(overrides):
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
                return _req._doc_requests_vocab_trim(
                    _req._parse_recipe_doc(
                        text, suffix=Path(source).suffix if source is not None else ""
                    )
                )
            return (
                source is not None
                and (c := Path(source).expanduser()).is_file()
                and _req._yaml_file_requests_vocab_trim(c)
            )
        if kind == "resume":
            return self._resume_requests_vocab_trim(resolved_body.get("job"))
        return _req._search_requests_vocab_trim(source, text) if kind == "search" else False

    def _resumed(self: Any, earlier: Any) -> str:
        job = self._jobs.get(earlier) if isinstance(earlier, str) else None
        if job is None:
            raise ActuatorRefusal(
                (
                    f"give job, the id of the stopped job whose run to resume; {earlier!r} is "
                    "not a job on this server"
                )
            )
        if job.status != "finished":
            raise ActuatorRefusal(
                (
                    f"job {earlier} is {job.status}, so its run is not resumed; a run resumes "
                    "once its job has ended (cancel it first)"
                )
            )
        from actuator.cli._main import _is_pipeline_run_dir, pipeline_resume_point, resume_point

        report = Path(job.report)
        if job.kind == "pipeline" or _is_pipeline_run_dir(report):
            pipeline_file = pipeline_resume_point(report)
            if _req._pipeline_uses_abliteration(str(pipeline_file), None):
                from actuator.server import settings

                if not settings.abliteration_allowed():
                    raise ActuatorRefusal(
                        settings.ABLITERATION_LOCKED_REASON, code="abliteration_locked"
                    )
            if _req._pipeline_needs_llmcompressor(str(pipeline_file), None):
                _req.refuse_missing_llmcompressor("Resuming this pipeline")
            if _req._pipeline_checks_vllm(str(pipeline_file), None):
                _req.refuse_unchecked_vllm(
                    require_vllm=_req._pipeline_vllm_needs_fp8_kv(str(pipeline_file), None)
                )
        else:
            resume_point(report)
            ablit_candidates = [
                report / "recipe.yaml",
                report / "recipe.toml",
                *([Path(job.source).expanduser()] if job.source else []),
            ]
            if any(
                c.is_file() and _req._pipeline_uses_abliteration(str(c), None)
                for c in ablit_candidates
            ):
                from actuator.server import settings

                if not settings.abliteration_allowed():
                    raise ActuatorRefusal(
                        settings.ABLITERATION_LOCKED_REASON, code="abliteration_locked"
                    )
        return job.report

    def stop(self: Any, job_id: str) -> dict[str, Any] | None:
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
            if job.kind == "convert":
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
            report = Path(job.report)
            if job.kind not in _opt.KEEPS and not (
                job.kind == "pipeline"
                and ((report / "steps").is_dir() or (report / PIPELINE_STEPS_FILE).is_file())
            ):
                raise ActuatorRefusal(
                    (
                        f"A {job.kind} job trains no single model to keep, so it cannot be "
                        "stopped and kept; cancel it to end it."
                    )
                )
            if job.status != "running":
                raise ActuatorRefusal(
                    (
                        f"Only a running job can be stopped and kept: this one is {job.status}"
                        ". To drop a waiting job, cancel it."
                    )
                )
            has_step = report.is_dir() and progress(report)["step"] is not None
            if not report.is_dir() or (not has_step and not completed_pipeline_steps(report)):
                raise ActuatorRefusal(
                    (
                        "This run has not finished its first training steps yet, so there is "
                        "nothing to keep: cancel it to end it now, or stop and keep it once "
                        "its progress shows."
                    )
                )
            if training_ended(report):
                note = (
                    "Stop and Keep came after training had ended, so it changed nothing: the "
                    "run finishes checking and saving its model as planned."
                )
                if not job.stop_requested and not job.late_stop_noted:
                    job.late_stop_noted = True
                    already = False
                    lp = self.log_path(job.id)
                    if lp.is_file():
                        with suppress(OSError):
                            already = note in lp.read_text(encoding="utf-8", errors="replace")
                    if not already:
                        self._note(job, note)
                return self._shown(job)
            request_stop(job.report)
            if (report / "steps").is_dir() or (report / PIPELINE_STEPS_FILE).is_file():
                _request_stop_active_steps(report)
                if not job.stop_requested:
                    self._note(
                        job,
                        (
                            "Stop and Keep requested at step boundary: finishing the active "
                            "step cleanly and preserving completed step receipts."
                        ),
                    )
            job.stop_requested = True
            self._mirror(job)
            shown = self._shown(job)
        self.events.publish("job.updated", {"job": shown})
        return shown

    def _pause(self: Any, job: Job) -> bool:
        if job.status != "running" or job.stopping:
            raise ActuatorRefusal(
                (
                    "Only a running conversion can be paused: this one is "
                    f"{'being cancelled' if job.stopping else job.status}."
                )
            )
        if job.stop_requested:
            return False
        from actuator.server.summary import convert_place

        report = Path(job.report)
        if not (report / "progress.jsonl").is_file() and convert_place(report) is None:
            raise ActuatorRefusal(
                (
                    "This conversion has not started training yet, so it has no place to "
                    "save: cancel it to end it now, or pause it once its progress shows."
                )
            )
        if os.name != "posix":
            raise ActuatorRefusal(
                (
                    "Pausing a conversion is not available on Windows yet. Cancel it "
                    "instead: Resume carries on from the last place it saved, which it does "
                    "every 30 minutes."
                )
            )
        pid = (
            job.process.pid if job.process is not None else (job.pid if _proc._ours(job) else None)
        )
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

    def resume(self: Any, job_id: str) -> dict[str, Any] | None:
        import actuator.server.jobs as _jobs_pkg
        from actuator.server.summary import convert_resumable

        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind != "convert":
                raise ActuatorRefusal(
                    (
                        f"A {job.kind} job is not carried on in place; a training run resumes "
                        "as a new run (a job of kind resume naming it)."
                    )
                )
            if job.status != "finished":
                raise ActuatorRefusal(
                    f"This conversion is {job.status}; it carries on once it has ended."
                )
            if not convert_resumable(job.summary()):
                raise ActuatorRefusal(
                    (
                        "This conversion saved nothing to carry on from, or it has already "
                        "finished its checks. Start a new conversion instead."
                    )
                )
            _jobs_pkg.refuse_unequipped(job.kind, dict(job.request or {}), None)
            folder = self.root / job.id
            for stale in (_proc.EXIT_NAME, _proc.REFUSAL_NAME, _proc.PROCESS_NAME):
                with suppress(FileNotFoundError):
                    (folder / stale).unlink()
            job.status = "queued"
            job.exit_code = None
            job.cancelled = False
            job.lost = False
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

    def cancel(self: Any, job_id: str) -> dict[str, Any] | None:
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
                job.stopping = True
                stop = True
        if stop:
            accepted = self.get(job_id)
            if accepted is not None:
                self.events.publish("job.updated", {"job": accepted})
            unwatched = job.process is None and job.future is not None and job.future.cancel()
            _proc._stop(job)
            if unwatched:
                if job.pid is not None and os.name == "posix":
                    job.unended = not _proc._gone_after_kill(job.pid)
                self._finish_taken_up(job)
        if job.future is not None and not job.future.cancelled():
            wait([job.future], timeout=_proc.EXIT_WAIT)
        shown = self.get(job_id)
        if shown is not None:
            self.events.publish("job.updated", {"job": shown})
        return shown

    def _made_from(self: Any, job: Job) -> list[Job]:
        reports = [
            (e.id, Path(e.report))
            for e in self._jobs.values()
            if isinstance(e.report, str) and Path(e.report).is_absolute()
        ]
        origins = {e.id: _proc._origin(e, self._jobs, reports) for e in self._jobs.values()}
        going = [job]
        ids = {job.id}
        grew = True
        while grew:
            grew = False
            for other in self._jobs.values():
                if other.id not in ids and origins[other.id] in ids:
                    going.append(other)
                    ids.add(other.id)
                    grew = True
        return going

    def _active_dependent(
        self: Any, other: Job, going_ids: set[str], going_dirs: list[Path]
    ) -> bool:
        req = other.request or {}
        if isinstance(req.get("job"), str) and req["job"] in going_ids:
            return True
        candidates: list[str] = (
            [other.source] if isinstance(other.source, str) and other.source else []
        )
        for key, value in req.items():
            if key not in _proc._NON_PATH_REQUEST_KEYS:
                _proc._collect_strings(value, candidates)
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
        if any(_proc._path_in_dirs(raw, going_dirs) for raw in candidates):
            return True
        if other.kind not in _proc._YAML_SPEC_KINDS:
            return False
        yaml_paths = [
            Path(r).expanduser()
            for r in (other.source, req.get("source_path"))
            if isinstance(r, str) and r
        ]
        saved_yaml = self.root / other.id / "source.yaml"
        if (saved_yaml).exists() and saved_yaml not in yaml_paths:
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
            yaml_strings = _proc._scan_yaml_strings(resolved_yaml)
            if yaml_strings is None or any(
                _proc._path_in_dirs(raw, going_dirs, base=resolved_yaml.parent)
                for raw in yaml_strings
            ):
                return True
        return False

    def _keeps_inside(self: Any, going_ids: set[str], going_dirs: list[Path]) -> Job | None:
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
            kept_m = summary.pipeline_model(report)
            paths = ([made["path"]] if made else []) + ([str(kept_m[0])] if kept_m else [])
            if any(_proc._path_in_dirs(raw, going_dirs) for raw in paths):
                return other
        return None

    def _validate_remove_targets(self: Any, job: Job, job_id: str, going: list[Job]) -> None:
        going_ids = {e.id for e in going}
        if any(e.status != "finished" for e in going):
            raise NotFinished(
                (
                    "This run cannot be removed while it, or an export or check made from "
                    "it, is queued or running: let it finish, or cancel it first."
                )
            )
        going_dirs: list[Path] = []
        for each in going:
            going_dirs.append((self.root / each.id).resolve(strict=False))
            if isinstance(each.report, str):
                exp = Path(each.report).expanduser()
                if exp.is_absolute():
                    going_dirs.append(exp.resolve(strict=False))
        for other in self._jobs.values():
            if (
                other.id not in going_ids
                and other.status != "finished"
                and self._active_dependent(other, going_ids, going_dirs)
            ):
                raise NotFinished(
                    (
                        "This run cannot be removed while another queued or running job is "
                        "using its files: let that job finish, or cancel it first."
                    )
                )
        keeper = self._keeps_inside(going_ids, going_dirs)
        if keeper is not None:
            named_run = (
                f"Run {keeper.run_number}"
                if keeper.run_number is not None
                else "the run that resumed it"
            )
            raise ActuatorRefusal(
                f"Nothing was removed: {named_run} resumed this run, and what {named_run} made is kept in this run's folder, "
                f"so removing this run would remove it too. Remove {named_run} first if you no longer need it.",
                code="in_use",
                facts={"job": keeper.id},
            )
        for each in going:
            if not _proc._canonical_id(each.id):
                made = "" if each is job else f", made from {job_id},"
                raise ActuatorRefusal(
                    f"{self.root / each.id}{made} holds a job record this server did not write (its id {each.id!r} is not one the server makes), "
                    "so nothing is removed; delete the folder yourself if you do not need it."
                )
            link = self.root / each.id
            if link.is_symlink():
                raise ActuatorRefusal(
                    (
                        f"Nothing was removed: {link} is a link to {os.readlink(link)}, not a "
                        "folder this server made, so delete the link yourself if you do not "
                        "need this run, and the folder it points to stays as it is."
                    )
                )

    def _move_aside_jobs(self: Any, going: list[Job]) -> list[tuple[Path, Path]]:
        moved: list[tuple[Path, Path]] = []
        for each in going:
            directory = self.root / each.id
            aside = self.root / f"{_proc.REMOVING}{each.id}"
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
                    (
                        f" {', '.join(stuck)} could not be put back, so the server deletes "
                        f"{'it' if len(stuck) == 1 else 'them'} when it next starts."
                    )
                    if stuck
                    else ""
                )
                raise ActuatorRefusal(
                    f"{directory} could not be moved aside to be deleted ({exc.strerror or 'the system refused'}), "
                    f"so nothing is removed and {listed} still listed. Free it, then remove the job again.{left}"
                ) from None
            moved.append((directory, aside))
        return moved

    def remove(self: Any, job_id: str) -> bool:
        with self.admission_lock, self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return False
            going = self._made_from(job)
            self._validate_remove_targets(job, job_id, going)
            if self.before_remove is not None:
                self.before_remove([self.root / each.id for each in going])
            moved = self._move_aside_jobs(going)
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
                where = (
                    f" at {exc.filename}"
                    if exc.filename and str(exc.filename) != str(aside)
                    else ""
                )
                unfinished.append(f"{aside} ({exc.strerror or 'it could not be deleted'}{where})")
        for each in going:
            self.events.publish("job.removed", {"id": each.id})
        if unfinished:
            raise ActuatorRefusal(
                f"The {'job is' if len(going) == 1 else 'job and the jobs made from it are'} removed from the list, "
                f"but {'; '.join(unfinished)} could not be fully deleted; the server tries again when it next starts."
            )
        return True

    def _run(self: Any, job: Job) -> None:
        from actuator.server.corpus import (
            cleanup_ephemeral_credentials,
            collect_secret_values,
            sanitize_secret_text,
            write_ephemeral_credentials_file,
        )

        try:
            from actuator.cli.launch import TASKS_PARENT_ENV
        except (ImportError, OSError, AttributeError):
            TASKS_PARENT_ENV = "ACTUATOR_TASKS_PARENT"

        note = self.before_start() if self.before_start is not None else None
        cred_dir = cred_file = tasks = None
        secret_values: list[str] = []
        try:
            with self._lock:
                if job.status != "queued":
                    job.ephemeral_credentials = None
                    return
                job.status = "running"
                job.started_at = _opt._now()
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
                        extra_env.update(
                            {
                                "ACTUATOR_CREDENTIAL_FILE": str(cred_file),
                                "ACTUATOR_CREDENTIAL_EPHEMERAL": "1",
                            }
                        )
                    tasks = _proc._make_tasks_dir(job.id)
                    with self.log_path(job.id).open("ab") as log:
                        if note:
                            log.write(f"{note}\n".encode())
                            log.flush()
                        job.exit_file = str(self.root / job.id / _proc.EXIT_NAME)
                        job.process = subprocess.Popen(
                            [sys.executable, "-m", _proc.RUNNER, job.exit_file, *job.command],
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
                    job.pid = job.process.pid
                    job.tasks = str(tasks)
                    job.started = _proc._started(job.pid)
                    job.boot = _proc._boot_id() or None
                    self._record_process(job)
                except OSError as exc:
                    job.ephemeral_credentials = None
                    if tasks is not None:
                        _proc._remove_tasks(str(tasks), job.id)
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
                self._note(job, _proc._UNENDED)
            with self._lock:
                job.status = "finished"
                job.exit_code = code
                job.finished_at = _opt._now()
                job.cancelled = job.stopping and code != 0 and not job.unended
                job.lost = job.unended
                self._mirror(job)
                shown_finished = self._shown(job)
            self.events.publish("job.updated", {"job": shown_finished})
            if tasks is not None:
                _proc._remove_tasks(str(tasks), job.id)
        finally:
            cleanup_ephemeral_credentials(cred_dir, cred_file)

    def _record_process(self: Any, job: Job) -> None:
        target = self.root / job.id / _proc.PROCESS_NAME
        record: dict[str, Any] = {
            "pid": job.pid,
            "started": job.started,
            "tasks": job.tasks,
            **({"boot_id": job.boot} if job.boot else {}),
        }
        try:
            atomic_write_json(target, record, indent=None)
        except OSError as exc:
            logger.warning("could not record job %s's process in %s: %s", job.id, target, exc)

    def _not_started(self: Any, job: Job, reason: str) -> None:
        job.status = "finished"
        job.finished_at = _opt._now()
        self._note(job, reason)
        self._mirror(job)

    def _note(self: Any, job: Job, reason: str) -> None:
        with suppress(OSError):
            with self.log_path(job.id).open("a", encoding="utf-8") as log:
                log.write(" ".join(reason.split()) + "\n")

    def _mirror(self: Any, job: Job) -> None:
        target = self.root / job.id / "job.json"
        try:
            atomic_write_json(target, job.summary(), indent=2, sort_keys=True)
        except OSError as exc:
            logger.warning("could not record job %s in %s: %s", job.id, target, exc)
