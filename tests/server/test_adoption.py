# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""What a server starting on an Actuator folder never does with a job record it reads: delete a
folder it did not make for that job, or take up and signal a process that is not that job's."""

from __future__ import annotations

import json
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import uuid
from contextlib import suppress
from pathlib import Path

from actuator.server.jobs import Job, JobStore, _started


def _recorded_running(root: Path, process: dict, command: list[str] | None = None) -> str:
    """A job record left running, with its process record (``process.json``) as given."""
    ident = str(uuid.uuid4())
    job = Job(
        ident,
        "train",
        str(root / ident / "report"),
        "data.jsonl",
        command or [sys.executable, "-m", "actuator.cli", "train"],
        "2026-01-01T00:00:00+00:00",
        status="running",
        started_at="2026-01-01T00:00:00+00:00",
    )
    (root / ident).mkdir(parents=True)
    (root / ident / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")
    (root / ident / "process.json").write_text(json.dumps(process), encoding="utf-8")
    return ident


def _gone_pid() -> int:
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    return ended.pid


def test_a_task_folder_the_server_did_not_make_for_the_job_is_never_deleted(tmp_path):
    person = tmp_path / "person-folder"
    person.mkdir()
    (person / "thesis.txt").write_text("four years of work\n", encoding="utf-8")
    root = tmp_path / "jobs"
    outside = _recorded_running(root, {"pid": _gone_pid(), "started": "1", "tasks": str(person)})
    (root / outside / "exit_code").write_text("0\n", encoding="utf-8")
    # A link in the temporary folder, under the server's own name for that job's task folder.
    ident = _recorded_running(root, {"pid": _gone_pid(), "started": "1", "tasks": None})
    temp = Path(tempfile.gettempdir())
    link = temp / f"actuator-job-{ident}-x"
    link.symlink_to(person)
    # A running job's live task folder, named by a record whose id is the start of that job's.
    live = Path(tempfile.mkdtemp(prefix=f"actuator-job-{uuid.uuid4()}-"))
    short = live.name.split("-")[2]
    (root / short).mkdir()
    record = json.loads((root / outside / "job.json").read_text(encoding="utf-8"))
    (root / short / "job.json").write_text(json.dumps({**record, "id": short}), encoding="utf-8")
    # A job's own task folder, named through another folder and "..".
    dotted = _recorded_running(root, {"pid": _gone_pid(), "started": "1", "tasks": None})
    own = Path(tempfile.mkdtemp(prefix=f"actuator-job-{dotted}-"))
    beside = Path(tempfile.mkdtemp(prefix="beside-"))
    try:
        for job, tasks in ((ident, link), (short, live), (dotted, f"{beside}/../{own.name}")):
            (root / job / "process.json").write_text(
                json.dumps({"pid": _gone_pid(), "started": "1", "tasks": str(tasks)}),
                encoding="utf-8",
            )
            (root / job / "exit_code").write_text("0\n", encoding="utf-8")
        store = JobStore(root)
        try:
            assert store.get(outside)["exit_code"] == 0  # the records were read and settled
        finally:
            store.close()
        assert (person / "thesis.txt").read_text(encoding="utf-8") == "four years of work\n"
        assert link.is_symlink() and live.is_dir() and own.is_dir()
    finally:
        link.unlink(missing_ok=True)
        for folder in (live, own, beside):
            shutil.rmtree(folder, ignore_errors=True)


def test_a_process_that_is_not_the_jobs_runner_is_never_taken_up_or_signalled(tmp_path):
    root = tmp_path / "jobs"
    spoof_id = str(uuid.uuid4())
    # Even a Python process whose argv mentions the runner module and exit_code path inside -c
    # must never be mistaken for the job's runner.
    other = subprocess.Popen(
        [
            sys.executable,
            "-c",
            "import time; time.sleep(120)",
            "-m",
            "actuator.server.runner",
            str(root / spoof_id / "exit_code"),
        ],
        start_new_session=True,
    )
    # A group whose leader has gone, its one process running the command the record names.
    leader = subprocess.Popen(
        ["sh", "-c", "sleep 120 & echo $!"],
        stdout=subprocess.PIPE,
        text=True,
        start_new_session=True,
    )
    member = int(leader.stdout.readline())
    leader.wait()
    try:
        started = _started(other.pid)
        assert started is not None
        ident = _recorded_running(root, {"pid": other.pid, "started": started, "tasks": None})
        # Also test a forged record using spoof_id itself so its exit_code path matches argv[-1].
        forged_job = Job(
            spoof_id,
            "train",
            str(root / spoof_id / "report"),
            "data.jsonl",
            [sys.executable, "-m", "actuator.cli", "train"],
            "2026-01-01T00:00:00+00:00",
            status="running",
            started_at="2026-01-01T00:00:00+00:00",
        )
        (root / spoof_id).mkdir(parents=True)
        (root / spoof_id / "job.json").write_text(
            json.dumps(forged_job.summary()), encoding="utf-8"
        )
        (root / spoof_id / "process.json").write_text(
            json.dumps({"pid": other.pid, "started": started, "tasks": None}),
            encoding="utf-8",
        )
        left = _recorded_running(
            root, {"pid": leader.pid, "started": "1", "tasks": None}, ["sleep", "120"]
        )
        store = JobStore(root)
        try:
            for each in (ident, spoof_id, left):
                shown = store.get(each)
                assert (shown["status"], shown.get("lost")) == ("finished", True)
                store.cancel(each)
        finally:
            store.close()
        assert other.poll() is None
        os.kill(member, 0)  # still running: never signalled
    finally:
        other.kill()
        other.wait()
        with suppress(ProcessLookupError):
            os.kill(member, signal.SIGKILL)
