"""Jobs: one subprocess of the installed CLI each, mirrored to ``job.json``.

A job is
``[sys.executable, "-m", "actuator.cli", <command>, ...]``
and nothing else (the server owns no training, evaluation or
acceptance logic). ``<root>/<id>/`` holds the job's ``job.json`` (rewritten on
every state change, so a restarted server lists the jobs run before it started),
``stdout.log`` (combined stdout and stderr) and, for a pasted source,
``source.yaml`` (for a ``train`` job's data rows ``source.jsonl``, or ``source`` with the
suffix of the request's ``source_name``; an ``export`` has none, its source is the model
folder its request names; a ``train`` job's ``source_hub`` is a Hub dataset id, passed
to ``train --data`` as typed).
Jobs run as tasks of a ``ThreadPoolExecutor`` with ``max_jobs`` workers; the rest
wait in ``queued``. The server chooses every job's report
directory (``<out>/<id>``, or ``<root>/<id>/report``; an ``out`` inside the root is refused,
so ``<root>/<id>`` holds only what the server makes) and passes it to the CLI
(``--out``, or ``--report`` for a workflow, overriding its ``report:``): no
other writer can name that fresh path, so the documents, events and explanation
the API serves for a job are its own run's, and a job that never started has
none. Every job's process is given ``ACTUATOR_REFUSAL_FILE=<root>/<id>/refusal.json``, where the
CLI writes its refusal record when it ends on a refusal or a failure it can name
(``errors.refusal_record``). A recorded job still ``queued`` or ``running`` when a server starts
belonged to a server that is gone: it is listed ``finished``, ``exit_code``
null, ``lost``. A ``resume`` job runs ``actuator resume`` on an ended job's run folder into a
report of its own. A finished job is removed with its folder while no job is queued or running
(:meth:`JobStore.remove`: the folder is renamed to ``<root>/.removing-<id>``, then deleted; one
a crash or a failed deletion left is deleted when a server starts). One server
owns a root at a time (an exclusive ``flock`` on
``<root>/.serve.lock``). A record keeps the keys of :data:`SUMMARY_KEYS`, each required but those of
:data:`LATER_KEYS`, which a record may lack and then reads as their default; a key of
:data:`OPTIONAL_KEYS` may be absent, and a record without it reads as the key's default.
"""

from __future__ import annotations

import fcntl
import json
import logging
import os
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

#: Job kind -> the CLI words before its source, and the flag that names its report
#: An ``export``'s source is the ``artifact`` its request names; a ``resume``'s, the run folder
#: of the earlier job its request names (:meth:`JobStore.create`).
COMMANDS = {
    "recipe": ["run"], "workflow": ["run-workflow"], "search": ["search"],
    "train": ["train", "--data"], "generate": ["data", "generate"], "export": ["export", "--gguf"],
    "resume": ["resume"],
}
REPORT_FLAGS = {kind: "--out" for kind in COMMANDS} | {"workflow": "--report"}
#: Request keys a kind passes on to its command, as flags. A key whose
#: flag is a table takes only the values it names, each its own flag (``"mode":
#: "fast"`` is ``--fast``), so a request cannot pass any other flag of the command. A
#: ``train`` job's tables are the named recipes' files: ``mode`` the ones that set
#: the step budget, ``recipe`` any; its ``overrides`` are checked by ``named.override_argv``
#: and its ``columns`` by :func:`columns_flag`. An ``export`` job's are the frozen flags of
#: ``actuator export``: ``--quant`` (llama-quantize's types, one or several comma-separated,
#: checked by the command) and ``--ollama NAME``, and ``--converter`` as the override of the
#: installer's toolchain. A train job takes every ``actuator train`` option (``--reward``,
#: ``--teacher``, ``--eval``, ``--gpus``, ``--dev``, ``--unseen`` here; the switches, lists and
#: further datasets in :data:`SWITCHES` and :func:`_train_options`; every recipe key, the engine
#: and the vLLM mode among them, through ``overrides``), each checked by the command, as
#: ``--model`` is. Only ``--out``, which the server chooses, and the dry run's ``--dry-run`` and
#: ``--json`` are not a job's (the train preview, ``server/api.py``, runs those). A ``generate``
#: job's ``documents`` is ``actuator data generate --documents PATH``: one path, a document or a
#: folder of them, read and checked by the command.
OPTIONS = {
    "train": {
        "model": "--model", "goal": "--goal",
        "mode": {name: f"--{name}" for name in named.modes()},
        "recipe": {name: f"--recipe={name}" for name in named.available()},
        "reward": "--reward", "teacher": "--teacher", "eval": "--eval", "gpus": "--gpus",
        "dev": "--dev", "unseen": "--unseen",
    },
    "export": {"converter": "--converter", "ollama": "--ollama", "quant": "--quant"},
    "generate": {"documents": "--documents"},
}
#: Request keys that are on-off flags of their command: true passes the flag, false or absent
#: leaves it out. A train job's ``full_finetuning`` trains every weight instead of a LoRA
#: adapter; an export job's ``export_anyway`` exports a model whose run's verdict held its export
#: back. Each command decides what its flag does and refuses what it cannot combine.
SWITCHES = {
    "train": {
        "fsdp_offload": "--fsdp-offload", "verbose": "--verbose",
        "full_finetuning": "--full-finetuning",
    },
    "export": {"imatrix": "--imatrix", "export_anyway": "--export-anyway"},
}
#: The suffixes a pasted ``train`` body may be saved under, from its ``source_name``: the
#: data step's text formats, read by suffix (``actuator/data/rows.py`` ``_read``). A pasted
#: body is text; a Parquet file is binary and reaches ``train`` by ``source_path``.
TRAIN_SUFFIXES = tuple(s for s in SUFFIXES if s != ".parquet")  # a pasted body is text; Parquet comes by source_path
SUMMARY_KEYS = (
    "id", "kind", "status", "exit_code", "cancelled", "report", "source",
    "command", "created_at", "started_at", "finished_at", "request",
)
#: The keys of :data:`SUMMARY_KEYS` a record may lack, each then read as the value given (every
#: summary still carries them): ``request``, the body the job was created from
#: (:meth:`JobStore.create`), which a record made without it has as null.
LATER_KEYS = {"request": None}
#: The optional keys, each with the value its absence means, and each in a summary only when it
#: is not that value:
#: ``stop_requested``, a running job asked to stop and keep its model (``JobStore.stop``).
OPTIONAL_KEYS = {"lost": False, "stop_requested": False}
LOG_NAME = "stdout.log"
#: The file in a job's folder its process writes its refusal record to (``ACTUATOR_REFUSAL_FILE``).
REFUSAL_NAME = "refusal.json"
LOCK_NAME = ".serve.lock"
#: The prefix a removed job's folder is renamed with before it is deleted (``JobStore.remove``).
REMOVING = ".removing-"
#: Seconds a command the server runs for a request gets after its SIGTERM before its group is
#: SIGKILLed (``api._stop_commands``), and the most a stop waits for a job's worker to record the
#: exit once the job's group has been SIGKILLed. Not a job's grace: a cancelled job gets the
#: command line's for its training stage, ``cli/launch.py`` ``STOP_GRACE`` (:func:`_stop`).
EXIT_WAIT = 5.0
#: The kinds whose one run trains into the job's report folder, and so can stop and keep it.
KEEPS = ("train", "recipe", "resume")
logger = logging.getLogger(__name__)


def _now() -> str:
    return datetime.now(timezone.utc).isoformat(timespec="microseconds")


def train_suffix(name: str | None) -> str:
    """The suffix pasted rows are saved under, from their ``source_name`` (its suffix only,
    never its path): what the data step reads them as. A ``train`` job and the data preview
    (``server/api.py``) save a paste the same way."""
    suffix = Path(name or "source.jsonl").suffix.lower()
    if suffix not in TRAIN_SUFFIXES:
        raise ActuatorRefusal(f"source_name {name!r} does not end in one of {list(TRAIN_SUFFIXES)}")
    return suffix


class RootInUse(ActuatorRefusal):
    """Another ``actuator serve`` holds this jobs root (its ``flock``)."""


class NotFinished(ActuatorRefusal):
    """A job is queued or running, so no job is removed (the API answers 409)."""


def columns_flag(columns: Any) -> str:
    """``--columns=SRC=DST,...`` (the frozen ``train`` flag) from a
    ``train`` job's ``columns``: the user's column name -> the data step's field. ``train``
    checks the fields; a name holding the form's own separators would be split elsewhere than
    the user meant, so it is refused here rather than mapped wrongly."""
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
                f"column mapping cannot pass on; rename that column in your file"
            )
    return "--columns=" + ",".join(f"{key}={value}" for key, value in columns.items())


def _train_options(body: dict[str, Any]) -> list[str]:
    """A train job's further datasets and their mixture as ``actuator train``'s flags:
    ``more_sources``, each another ``--data`` (a file this server can read or a Hub dataset id,
    which ``train`` reads as it reads DATA), and ``mix_weights``, ``--mix-weights=W1,W2,...``,
    one weight per dataset in order, checked by ``train``."""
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


def job_request(kind: str, body: dict[str, Any], folder: Path) -> tuple[str, str | None, list[str]]:
    """``(source, text, flags)`` of a request for a job of ``kind``, each checked as its command
    needs it: ``source``, what the command reads (the file a pasted body is saved as in
    ``folder``, which the caller writes; a train job's Hub dataset id, as typed; or the file or,
    for an export, the model folder the request names); ``text``, the pasted body, or ``None``;
    and ``flags``, the command's flags (:data:`OPTIONS`, :data:`SWITCHES`, and a train job's
    named recipes, overrides, columns and further datasets). A job (:meth:`JobStore.create`) and
    the train preview (``server/api.py``) both build their command from it, so a preview runs
    exactly the flags the job would."""
    export = kind == "export"  # its source is a model folder, never a pasted body
    key = "artifact" if export else "source_path"
    path, text = body.get(key), None if export else body.get("source_text")
    hub = body.get("source_hub") if kind == "train" else None  # a Hub dataset id, as typed
    if sum(given is not None for given in (path, text, hub)) != 1:
        sources = ("source_path, source_text and source_hub" if kind == "train"
                   else "source_path and source_text")
        raise ActuatorRefusal("give artifact, the model folder to export" if export
                              else f"give exactly one of {sources}")
    if path is not None and not (Path(path).is_dir() if export else Path(path).is_file()):
        shape = "directory" if export else "file"
        raise ActuatorRefusal(f"{key} {path!r} is not a {shape} this server can read")
    # A pasted recipe, workflow, search or generation spec is YAML; a train job's rows
    # are saved under their own name's suffix.
    suffix = train_suffix(body.get("source_name")) if kind == "train" else ".yaml"
    pasted = folder / f"source{suffix}"
    source = pasted if text is not None else hub if hub is not None else Path(path).resolve()
    options: list[str] = []
    for name, flag in OPTIONS.get(kind, {}).items():
        value = body.get(name)
        if isinstance(flag, dict) and value is not None:
            if value not in flag:
                raise ActuatorRefusal(f"{name} {value!r} is not one of {sorted(flag)}")
            options.append(flag[value])
        elif value is not None:
            options += [flag, str(value)]
    for name, flag in SWITCHES.get(kind, {}).items():
        value = body.get(name)
        if value not in (None, True, False):
            raise ActuatorRefusal(f"{name} is true or false, not {value!r}")
        if value:
            options.append(flag)
    if kind == "train":  # one length at most; each key and value checked by its field
        named.compose([name for name in (body.get("mode"), body.get("recipe")) if name])
        options += named.override_argv(body.get("overrides") or {})
        if body.get("columns"):
            options.append(columns_flag(body["columns"]))
        options += _train_options(body)
    return str(source), text, options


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
    request: dict[str, Any] | None = None
    process: subprocess.Popen | None = field(default=None, repr=False)
    future: Future | None = field(default=None, repr=False)
    stopping: bool = field(default=False, repr=False)  # a cancel has signalled its group

    def summary(self) -> dict[str, Any]:
        summary = {key: getattr(self, key) for key in SUMMARY_KEYS}
        for key, unset in OPTIONAL_KEYS.items():  # a JobSummary key only when set
            if getattr(self, key) != unset:
                summary[key] = getattr(self, key)
        if self.status == "running" and self.kind in KEEPS:
            from actuator.cli.launch import trains_to_end

            # Read from the run's recipe, not recorded: the page offers no stop and keep for
            # a run on the mlx engine, which `request_stop` refuses.
            if trains_to_end(self.report):
                summary["trains_to_end"] = True
        return summary


def _stop(job: Job) -> None:
    """SIGTERM the job's process group, wait for the group to end, and SIGKILL what is left of it
    after the command line's own grace for its training stage, ``cli/launch.py``
    ``STOP_GRACE`` seconds, so nothing in the group outlives the job. A group that ends sooner is
    not waited for. The grace covers what a run does on the signal: a child the job's command
    started in this group, such as a run's training stage or its vLLM server, may still be
    handling it after the command has exited, and a task set's run removes the task containers
    its training stage left (``cli/launch.after_playing``), which Docker gives 10 s to stop by
    default; what a SIGKILL leaves the job's end removes (:func:`_remove_tasks`). A workflow's
    stages and a search's trials run in groups of their own, which the workflow and the search
    stop themselves. A run on several GPUs starts its launcher in a session of its own
    (``cli/launch.py`` ``_call``): the job's ``actuator run`` sends it SIGTERM at once and waits
    for it, and its agent stops the workers within its own 30 s. A group that is gone (``ProcessLookupError``) or whose members are all
    zombies (Darwin answers EPERM for those) has nothing left to signal; ``killpg(pgid, 0)`` asks
    without sending. Only the worker waits on the ``Popen``; this waits on its future last, so the
    exit is recorded before the caller reads the summary."""
    from actuator.cli.launch import STOP_GRACE  # the CLI's import is too heavy for module level

    pgid = job.process.pid  # start_new_session: the leader's pid is the group's
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGTERM)
    deadline = time.monotonic() + STOP_GRACE
    while time.monotonic() < deadline:
        try:
            os.killpg(pgid, 0)
        except (ProcessLookupError, PermissionError):
            break
        time.sleep(0.05)
    with suppress(ProcessLookupError, PermissionError):
        os.killpg(pgid, signal.SIGKILL)
    wait([job.future], timeout=EXIT_WAIT)


def _remove_tasks(tasks: Path) -> None:
    """Once a job's process has ended, however it ended, remove the task containers a run of the
    job left in ``tasks``, the folder its runs make their task folders in
    (``cli/launch.TASKS_PARENT_ENV``), then the folder. A run's launcher removes its own task
    containers and task folder; one that did not reach its own end, as after the SIGKILL that
    ends a cancel's grace (:func:`_stop`), leaves its task folder here, and only then is Docker
    asked (``cli/launch.remove_task_containers``). A folder that cannot be removed is a warning
    in the server's log."""
    from actuator.cli.launch import remove_task_containers  # too heavy for module level (_stop)

    try:
        if any(tasks.iterdir()):
            remove_task_containers(tasks)
        shutil.rmtree(tasks)
    except OSError as exc:
        logger.warning("could not remove the job's task folder %s: %s", tasks, exc)


class JobStore:
    """In-memory job state, mirrored to disk, run on ``max_jobs`` executor workers."""

    def __init__(self, root: str | Path, *, max_jobs: int = 1) -> None:
        self.root = Path(root).resolve()
        self.root.mkdir(parents=True, exist_ok=True)
        # A second server on this root would list the first one's live jobs as lost.
        self._root_lock = open(self.root / LOCK_NAME, "a")  # noqa: SIM115 - held until close()
        try:
            fcntl.flock(self._root_lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        except BlockingIOError:
            self._root_lock.close()
            raise RootInUse(
                f"{self.root} is in use by another `actuator serve`; stop that server, or "
                f"pass another --root"
            ) from None
        # Model-resource admission is serialized before job-state access. The server shares
        # this lock with chat and cache deletion; every path that needs both takes this one
        # before ``_lock``, so a model cannot be deleted between admission and registration.
        self.admission_lock = threading.Lock()
        self._lock = threading.Lock()
        self._jobs: dict[str, Job] = {}
        # A job's folder moved aside by a removal (``remove``) that a crash interrupted, or whose
        # deletion failed, is no job: deleted here, and never listed.
        for leftover in self.root.glob(f"{REMOVING}*"):
            try:
                shutil.rmtree(leftover)
            except OSError as exc:
                logger.warning("could not delete %s, left by a removal (%s)", leftover, exc)
        # Recorded jobs are listed, never run. One still queued or running was
        # owned by a server that is gone (restart, crash, a lost terminal): its
        # process is not this server's child, so its outcome is unknown.
        for path in self.root.glob("*/job.json"):
            if path.parent.name.startswith(REMOVING):  # one that could not be deleted above
                continue
            try:  # only `_mirror` writes this file
                record = json.loads(path.read_text())
                job = Job(
                    **{key: record[key] for key in SUMMARY_KEYS if key not in LATER_KEYS},
                    **{key: record.get(key, unset) for key, unset in LATER_KEYS.items()},
                    **{key: record.get(key, unset) for key, unset in OPTIONAL_KEYS.items()},
                )
            except (OSError, ValueError, KeyError, TypeError) as exc:
                self._root_lock.close()
                raise ActuatorRefusal(
                    f"{path} is not a job record this server can read ({type(exc).__name__}: "
                    f"{exc}); move it aside, or pass another --root"
                ) from None
            if job.status != "finished":
                job.status, job.exit_code, job.lost = "finished", None, True
                if job.started_at is None:  # it never ran: say why where its log ends
                    self._note(job, "the server stopped while it was queued")
                self._mirror(job)
            self._jobs[job.id] = job
        self._executor = ThreadPoolExecutor(max_workers=max_jobs)
        #: Called as each job starts, before its process: frees what the job needs (``actuator
        #: serve`` closes its loaded chat model, ``server/api.py``) and returns a line for the
        #: job's log, or None. Every kind may train or load a model on the GPU (a search trains
        #: its trials, a workflow runs native trainers), so every job start calls it.
        self.before_start: Callable[[], str | None] | None = None

    def log_path(self, job_id: str) -> Path:
        return self.root / job_id / LOG_NAME

    def jobs(self) -> list[dict[str, Any]]:
        """Every job's summary, newest first."""
        with self._lock:
            ordered = sorted(self._jobs.values(), key=lambda j: j.created_at, reverse=True)
            return [job.summary() for job in ordered]

    def get(self, job_id: str) -> dict[str, Any] | None:
        with self._lock:
            job = self._jobs.get(job_id)
            return None if job is None else job.summary()

    def refusal_path(self, job_id: str) -> Path:
        return self.root / job_id / REFUSAL_NAME

    def create(self, body: dict[str, Any]) -> dict[str, Any]:
        kind = body.get("kind")
        if kind not in COMMANDS:
            raise ActuatorRefusal(f"unknown kind {kind!r}; a job is one of {sorted(COMMANDS)}")
        job_id = str(uuid.uuid4())
        directory = self.root / job_id
        if kind == "resume":  # its run folder is looked up where the job is registered, below
            source, text, options = None, None, []
        else:
            source, text, options = job_request(kind, body, directory)
        out = body.get("out")
        if out is not None:
            folder = Path(out).resolve()
            # The root itself or anything under it, by the file system's identity of each folder
            # on the path, so a symlink or another spelling of the root on a disk that ignores
            # case counts too: <root>/<id> then holds only what this server makes.
            if any(os.path.exists(p) and os.path.samefile(p, self.root)
                   for p in (folder, *folder.parents)):
                raise ActuatorRefusal(
                    f"The report folder (out) {out} is inside {self.root}, the folder this "
                    f"server keeps its jobs in; choose a folder outside it, or none, and the "
                    f"report is kept with the job."
                )
        # A fresh directory the server chose: no other writer can name it.
        report = folder / job_id if out is not None else directory / "report"
        # The request as accepted, kept so a later job can start again from the same inputs; a
        # pasted body is the file `source` names, so its text is not kept twice.
        request = {key: value for key, value in body.items() if key != "source_text"}
        try:
            directory.mkdir()
            if text is not None:
                Path(source).write_text(text)
            # Lock order is admission -> job state, matching JobAPIServer.chat and
            # delete_cached. Submission and registration stay under the existing state lock:
            # a worker cannot pass _run's state check before this queued job is visible.
            with self.admission_lock, self._lock:
                if kind == "resume":  # one section with its registration (see _resumed)
                    source = self._resumed(body.get("job"))
                command = [sys.executable, "-m", "actuator.cli", *COMMANDS[kind], source,
                           *options, REPORT_FLAGS[kind], str(report)]
                job = Job(job_id, kind, str(report), source, command, _now(), request=request)
                job.future = self._executor.submit(self._run, job)  # refused after close()
                self._jobs[job_id] = job
                self._mirror(job)
                return job.summary()
        except BaseException:
            if job_id not in self._jobs:  # a request that never became a job leaves nothing
                shutil.rmtree(directory, ignore_errors=True)
            raise

    def _resumed(self, earlier: Any) -> str:
        """The run folder a ``resume`` job resumes: the report of the job ``earlier`` names, once
        that job has ended, so no process of this server still writes the folder. Whether its run
        can be resumed is ``actuator resume``'s to say (a run interrupted after a checkpoint can
        be; one that finished with its receipt, one stopped and kept among them, or one with no
        checkpoint or no ``recipe.yaml`` is refused in its words), and its refusal ends the new
        job with its record, as any job's does. Called with the store's lock held, in the one
        section that also registers the resume job (:meth:`create`), so a removal of the earlier
        job is wholly before it (refused here: no such job) or after it (refused by
        :meth:`remove`: a job is queued)."""
        job = self._jobs.get(earlier) if isinstance(earlier, str) else None
        if job is None:
            raise ActuatorRefusal(
                f"give job, the id of the stopped job whose run to resume; {earlier!r} is not "
                f"a job on this server"
            )
        if job.status != "finished":
            raise ActuatorRefusal(
                f"job {earlier} is {job.status}, so its run is not resumed; a run resumes "
                f"once its job has ended (cancel it first)"
            )
        return job.report

    def stop(self, job_id: str) -> dict[str, Any] | None:
        """Stop and keep: ask a running ``train``, ``recipe`` or ``resume`` job's run to stop and
        keep its model (``actuator stop`` on the job's report folder, ``cli/launch.request_stop``),
        and record that it was asked (``stop_requested``). The run looks for the request every
        second and ends training when the step under way then ends; the job then ends as a
        finished run does, with its receipt. This returns at once. A run on the mlx engine is
        refused there, with its sentence: it trains to its end."""
        from actuator.cli.launch import request_stop

        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.kind not in KEEPS:
                raise ActuatorRefusal(
                    f"A {job.kind} job trains no single model to keep, so it cannot be stopped "
                    f"and kept; cancel it to end it."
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
            return job.summary()

    def cancel(self, job_id: str) -> dict[str, Any] | None:
        """Drop a queued job, or stop a running one's process group (``_stop``).

        A job is a process group (``start_new_session``), so a cancel stops what
        its command started in that group; a workflow stops its stages' own groups
        itself when the cancel's SIGTERM reaches it. The summary is
        returned once the job has finished; its ``exit_code`` is the signal
        that ended it (``-15``, or ``-9`` after the grace period). A finished
        job, or one whose process exited on its own first, is returned
        unchanged, not marked cancelled.
        """
        stop = False
        with self._lock:
            job = self._jobs.get(job_id)
            if job is None:
                return None
            if job.status == "queued":
                job.future.cancel()  # False once a worker holds it: `_run` then starts nothing
                job.cancelled = True
                self._not_started(job, "it was cancelled while queued")
            elif job.status == "running" and not job.stopping:
                job.stopping, stop = True, True
        if stop:
            _stop(job)
        if job.future is not None:  # a record loaded from disk has no worker to wait for
            wait([job.future], timeout=EXIT_WAIT)  # the worker records the exit
        return self.get(job_id)

    def remove(self, job_id: str) -> bool:
        """Remove a finished job and its folder ``<root>/<id>``: its record, its log, a pasted
        source and, when its report is the server's own (``<root>/<id>/report``), its report. A
        report folder the job was given (``out``, so ``<out>/<id>``) is not inside it and is kept.
        It is no longer listed. The terminal's way is deleting that folder. ``False`` when there
        is no such job. Refused (:class:`NotFinished`) while any job is queued or running: a run
        may read files in another run's folder that the server cannot see (a resume reads the
        run it resumes, a run trained again from another reads that one's split, a resume of a
        resume reads the first run's split), so nothing is removed while one runs. Refused too
        for a record whose id is not one this server makes (a ``uuid4``), whose folder it did
        not name. Under the store's lock the folder is renamed to ``<root>/.removing-<id>``, one
        step within one folder, and the job unlisted; the renamed folder is deleted after the lock
        is released. What the rename guarantees: at every moment the folder is whole at its name
        or gone from it, never there partly deleted, and a job created after it finds nothing
        there. It does not make a request's several reads one: a request reading two of the
        job's files can find the folder gone between them. A folder already gone is passed over;
        one that cannot be renamed is refused with the reason, and the job stays listed. A
        renamed folder that cannot be fully deleted is an :class:`ActuatorRefusal` too (a 400),
        whose sentence says the job is no longer listed, names the folder and the reason, and
        says the server tries again when it next starts; the server's log gets a warning. That
        folder, and one left by a removal a crash interrupted, is deleted when the server next
        starts, and is never listed."""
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
                    f"folder yourself if you do not need it."
                )
            directory = self.root / job.id  # an `out` is outside the root (create), never in here
            # Moved aside in one step (a rename within one folder): the folder is never at its name
            # partly deleted, and a job created after this finds nothing there. Deleted once the
            # lock is released.
            aside: Path | None = self.root / f"{REMOVING}{job.id}"
            try:
                os.rename(directory, aside)
            except FileNotFoundError:
                aside = None  # already gone: passed over
            except OSError as exc:
                raise ActuatorRefusal(
                    f"{directory} could not be deleted ({exc.strerror or exc}), so the job is "
                    f"still listed. Free it, then remove the job again."
                ) from None
            del self._jobs[job_id]  # finished: no worker or request changes it from here on
        if aside is not None:
            try:
                shutil.rmtree(aside)
            except OSError as exc:  # no longer listed, nor at its name, but its files are not freed
                logger.warning("%s was not wholly deleted (%s); the server deletes it when it "
                               "next starts", aside, exc)
                where = f" at {exc.filename}" if exc.filename else ""
                raise ActuatorRefusal(
                    f"The run is removed from the list, but its folder {aside} could not be fully "
                    f"deleted ({exc.strerror or exc}{where}); the server tries again when it next "
                    f"starts."
                ) from None
        return True

    def close(self) -> None:
        """Stop every job, so no ``job.json`` is left claiming a run that no
        server owns any more, then free the root. The executor is shut down
        first, so no queued job starts while the running ones stop and no new
        job is accepted."""
        self._executor.shutdown(wait=False, cancel_futures=True)
        for summary in self.jobs():
            if summary["status"] != "finished":
                self.cancel(summary["id"])
        self._executor.shutdown()  # every worker has recorded its job's exit
        self._root_lock.close()  # the root is free for the next server

    def _run(self, job: Job) -> None:
        """An executor task: start the job's process, wait for it, record its exit, then remove
        the task containers a run of the job left (:func:`_remove_tasks`)."""
        from actuator.cli.launch import TASKS_PARENT_ENV  # too heavy for module level (_stop)

        # Outside the lock: freeing may wait for a chat turn in progress to finish.
        note = self.before_start() if self.before_start is not None else None
        with self._lock:
            if job.status != "queued":  # cancelled after a worker took it, before it ran
                return
            # Recorded before the process exists: a server killed between the two
            # leaves a `running` record (read as lost, outcome unknown), never a
            # `queued` one for a process that is in fact running.
            job.status, job.started_at = "running", _now()
            self._mirror(job)
            tasks: Path | None = None
            try:
                # The folder the job's runs make their task folders in (TASKS_PARENT_ENV).
                tasks = Path(tempfile.mkdtemp(prefix="actuator-job-"))
                with open(self.log_path(job.id), "wb") as log:
                    if note:  # the log's first line, written before the process shares the file
                        log.write(f"{note}\n".encode())
                        log.flush()
                    job.process = subprocess.Popen(
                        job.command,
                        stdin=subprocess.DEVNULL,
                        stdout=log,
                        stderr=subprocess.STDOUT,
                        start_new_session=True,
                        # Block-buffered stdout to a file would hold the log back
                        # until the run ends; the log route is a live tail. The CLI writes
                        # its refusal record where ACTUATOR_REFUSAL_FILE names, never into the
                        # report (`train` deletes its --out on a refusal).
                        env={**os.environ, "PYTHONUNBUFFERED": "1",
                             "ACTUATOR_REFUSAL_FILE": str(self.refusal_path(job.id)),
                             TASKS_PARENT_ENV: str(tasks)},
                    )
            except OSError as exc:  # no interpreter, no process slot, no job directory
                if tasks is not None:
                    _remove_tasks(tasks)  # nothing ran in it
                job.started_at = None
                self._not_started(job, f"its process could not be started: {type(exc).__name__}: {exc}")
                return
        code = job.process.wait()
        with self._lock:
            job.status, job.exit_code, job.finished_at = "finished", code, _now()
            # Cancelled means ended by the stop's signal: a process that exited on
            # its own before the stop reached it is not marked cancelled.
            job.cancelled = job.stopping and code < 0
            self._mirror(job)
        _remove_tasks(tasks)

    def _not_started(self, job: Job, reason: str) -> None:  # caller holds the lock
        """A job that never ran: ``finished``, ``exit_code`` null, the reason as
        the last line of its log, which the web app shows."""
        job.status, job.finished_at = "finished", _now()
        self._note(job, reason)
        self._mirror(job)

    def _note(self, job: Job, reason: str) -> None:
        """Append ``reason`` to the job's log as one line; best effort, like ``_mirror``."""
        try:
            with open(self.log_path(job.id), "a") as log:
                log.write(" ".join(reason.split()) + "\n")
        except OSError:  # its directory was removed, or its log is not a file
            pass

    def _mirror(self, job: Job) -> None:  # caller holds the lock
        """Write ``job.json`` atomically, best effort: memory is the authority while
        this server runs, and a record left stale on disk is read as lost by the next."""
        target = self.root / job.id / "job.json"
        temporary = target.with_suffix(".json.tmp")
        try:
            temporary.write_text(json.dumps(job.summary(), indent=2, sort_keys=True) + "\n")
            os.replace(temporary, target)  # a restarted server never reads half a file
        except OSError as exc:  # its directory was removed, or the disk is full
            logger.warning("could not record job %s in %s: %s", job.id, target, exc)
