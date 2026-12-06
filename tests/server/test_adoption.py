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

from actuator.server.jobs import Job, JobStore, _runner_line, _started


def _recorded_running(root: Path, process: dict, command: list[str] | None = None) -> str:
    """A job record left running, with its process record (``process.json``) as given."""
    ident = str(uuid.uuid4())
    job = Job(ident, "train", str(root / ident / "report"), "data.jsonl",
              command or [sys.executable, "-m", "actuator.cli", "train"],
              "2026-01-01T00:00:00+00:00", status="running",
              started_at="2026-01-01T00:00:00+00:00")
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
            assert store.get(outside)["exit_code"] == 0  # finished with its code all the same
            assert store.get(short) is None  # set aside, as a broken record is
            assert [entry["id"] for entry in store.quarantined] == [short]
        finally:
            store.close()
        assert (person / "thesis.txt").read_text(encoding="utf-8") == "four years of work\n"
        assert link.is_symlink() and live.is_dir() and own.is_dir()
    finally:
        link.unlink(missing_ok=True)
        for folder in (live, own, beside):
            shutil.rmtree(folder, ignore_errors=True)


def test_a_runner_is_known_by_its_job_id_however_the_system_prints_its_folder():
    """The rule the desktop shell applies too: ``actuator.server.runner`` and ``<id>/exit_code``
    (or ``<id>\\exit_code``), nothing else of the path, which macOS ``ps`` in the C locale prints
    with every byte outside ASCII escaped."""
    ident = "3f3a7822-0b4e-4c55-9d1e-3c2f8a9b7d10"
    printed = (
        f"/usr/bin/python3 -m actuator.server.runner /tmp/DonnM-CM-)es/{ident}/exit_code "
        f"/usr/bin/python3 -m actuator.cli train --out /tmp/DonnM-CM-)es/{ident}/report"
    )
    assert _runner_line(printed, ident)
    assert _runner_line(f"python.exe -m actuator.server.runner C:\\Users\\Ren?\\{ident}\\exit_code", ident)
    assert not _runner_line(printed, ident[:8])
    assert not _runner_line(printed.replace("actuator.server.runner", "other.module"), ident)


def test_a_process_that_is_not_the_jobs_runner_is_never_taken_up_or_signalled(tmp_path):
    other = subprocess.Popen(
        [sys.executable, "-c", "import time; time.sleep(120)"], start_new_session=True
    )
    # A group whose leader has gone, its one process running the command the record names.
    leader = subprocess.Popen(
        ["sh", "-c", "sleep 120 & echo $!"], stdout=subprocess.PIPE, text=True,
        start_new_session=True,
    )
    member = int(leader.stdout.readline())
    leader.wait()
    try:
        started = _started(other.pid)
        assert started is not None
        root = tmp_path / "jobs"
        ident = _recorded_running(root, {"pid": other.pid, "started": started, "tasks": None})
        left = _recorded_running(
            root, {"pid": leader.pid, "started": "1", "tasks": None}, ["sleep", "120"]
        )
        store = JobStore(root)
        try:
            for each in (ident, left):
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
