# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""A server starting on an Actuator folder never deletes a foreign task folder or signals a non-runner PID."""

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
from typing import Any

from actuator.server.jobs import JobStore, _started


def _running(
    write_job_record: Any,
    root: Path,
    process: dict[str, Any],
    *,
    job_id: str | None = None,
    command: list[str] | None = None,
) -> str:
    ident, _ = write_job_record(
        root,
        "train",
        job_id=job_id,
        command=command or [sys.executable, "-m", "actuator.cli", "train"],
        status="running",
        exit_code=None,
        finished_at=None,
        process=process,
    )
    return ident


def _gone_pid() -> int:
    ended = subprocess.Popen([sys.executable, "-c", "pass"])
    ended.wait()
    return ended.pid


def test_a_task_folder_the_server_did_not_make_for_the_job_is_never_deleted(
    tmp_path: Path, write_job_record: Any
) -> None:
    person = tmp_path / "person-folder"
    person.mkdir()
    (person / "thesis.txt").write_text("four years of work\n", encoding="utf-8")
    root = tmp_path / "jobs"
    outside = _running(
        write_job_record, root, {"pid": _gone_pid(), "started": "1", "tasks": str(person)}
    )
    (root / outside / "exit_code").write_text("0\n", encoding="utf-8")

    ident = _running(write_job_record, root, {"pid": _gone_pid(), "started": "1", "tasks": None})
    link = Path(tempfile.gettempdir()) / f"actuator-job-{ident}-x"
    link.symlink_to(person)
    live = Path(tempfile.mkdtemp(prefix=f"actuator-job-{uuid.uuid4()}-"))
    short = live.name.split("-")[2]
    _running(
        write_job_record, root, {"pid": _gone_pid(), "started": "1", "tasks": None}, job_id=short
    )
    dotted = _running(write_job_record, root, {"pid": _gone_pid(), "started": "1", "tasks": None})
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
            assert store.get(outside)["exit_code"] == 0
        finally:
            store.close()
        assert (person / "thesis.txt").read_text(encoding="utf-8") == "four years of work\n"
        assert link.is_symlink() and live.is_dir() and own.is_dir()
    finally:
        link.unlink(missing_ok=True)
        for folder in (live, own, beside):
            shutil.rmtree(folder, ignore_errors=True)


def test_a_process_that_is_not_the_jobs_runner_is_never_taken_up_or_signalled(
    tmp_path: Path, write_job_record: Any
) -> None:
    root = tmp_path / "jobs"
    spoof_id = str(uuid.uuid4())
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
        ident = _running(
            write_job_record, root, {"pid": other.pid, "started": started, "tasks": None}
        )
        _running(
            write_job_record,
            root,
            {"pid": other.pid, "started": started, "tasks": None},
            job_id=spoof_id,
        )
        left = _running(
            write_job_record,
            root,
            {"pid": leader.pid, "started": "1", "tasks": None},
            command=["sleep", "120"],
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
        os.kill(member, 0)
    finally:
        other.kill()
        other.wait()
        with suppress(ProcessLookupError):
            os.kill(member, signal.SIGKILL)
