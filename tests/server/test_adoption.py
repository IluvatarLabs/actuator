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
    """Runner identity requires exact ``<python> -m actuator.server.runner <exit_file>`` arguments,
    handling macOS C-locale ``ps`` escaping and spaces in paths while rejecting substring spoofs."""
    from actuator.server.runner import is_cli_argv, is_cli_line, is_runner_argv

    ident = "3f3a7822-0b4e-4c55-9d1e-3c2f8a9b7d10"
    printed = (
        f"/usr/bin/python3 -m actuator.server.runner /tmp/DonnM-CM-)es/{ident}/exit_code "
        f"/usr/bin/python3 -m actuator.cli train --out /tmp/DonnM-CM-)es/{ident}/report"
    )
    assert _runner_line(printed, ident)
    assert _runner_line(printed, ident, Path(f"/tmp/Données/{ident}/exit_code"))
    assert not _runner_line(printed, ident, Path(f"/other/Données/{ident}/exit_code"))
    assert _runner_line(
        f"/Applications/Actuator.app/Contents/MacOS/python3 -m actuator.server.runner "
        f"/var/My Name/Actuator/{ident}/exit_code /usr/bin/python3 -m actuator.cli train",
        ident,
        Path(f"/var/My Name/Actuator/{ident}/exit_code"),
    )
    assert _runner_line(
        f"python.exe -m actuator.server.runner C:\\Users\\Ren?\\{ident}\\exit_code", ident
    )
    assert not _runner_line(printed, ident[:8])
    assert not _runner_line(printed.replace("actuator.server.runner", "other.module"), ident)
    # Substring spoofs and non-runner invocations must be rejected.
    assert not _runner_line(f"grep actuator.server.runner /tmp/{ident}/exit_code", ident)
    assert not _runner_line(
        f"/usr/bin/python3 -c 'print(\"actuator.server.runner\", \"/tmp/{ident}/exit_code\")'",
        ident,
    )
    assert not _runner_line(
        f"sh -c 'echo -m actuator.server.runner /tmp/{ident}/exit_code'",
        ident,
    )
    assert not _runner_line(
        f"/usr/bin/python3 -m actuator.server.runner /tmp/{ident}/exit_code.bak",
        ident,
    )
    assert is_runner_argv(
        ["/usr/bin/python3", "-m", "actuator.server.runner", f"/tmp/{ident}/exit_code", "cmd"],
        ident,
        Path(f"/tmp/{ident}/exit_code"),
    )
    assert not is_runner_argv(
        ["/usr/bin/python3", "-c", f"actuator.server.runner /tmp/{ident}/exit_code"],
        ident,
        Path(f"/tmp/{ident}/exit_code"),
    )
    assert not is_runner_argv(
        ["/usr/bin/python3", "-m", "actuator.server.runner", f"/other/{ident}/exit_code"],
        ident,
        Path(f"/tmp/{ident}/exit_code"),
    )
    assert is_cli_argv(
        ["/usr/bin/python3", "-m", "actuator.cli", "train", "--out", f"/tmp/{ident}/report"],
        ident,
    )
    assert not is_cli_argv(
        ["/usr/bin/python3", "-c", f"actuator.cli --out /tmp/{ident}/report"],
        ident,
    )
    assert is_cli_line(f"/usr/bin/python3 -m actuator.cli train --out /tmp/{ident}/report", ident)
    assert not is_cli_line(f"grep actuator.cli /tmp/{ident}/report", ident)


def test_runner_identity_handles_unicode_apostrophes_dashes_nfd_and_rejects_path_spoofs(monkeypatch):
    """Cover macOS M-'/M-\" ps escapes (François/Château), apostrophe & ' - ' paths on both argv
    and line, NFC/NFD normalization, Windows UTF-8 paths and PowerShell encoding, and spoofed
    multi-path prefixes such as '/usr/bin/cat /tmp/fake/python3'."""
    import unicodedata

    from actuator.server import jobs as jobs_mod
    from actuator.server.runner import _mac_ps_escape, is_cli_argv, is_cli_line, is_runner_argv

    ident = "3f3a7822-0b4e-4c55-9d1e-3c2f8a9b7d10"

    # macOS ps VIS_META M-' (ç -> M-CM-') and M-" (â -> M-CM-") in both executable and exit_file.
    francois_py = _mac_ps_escape("/opt/François/.venv/bin/python3")
    francois_exit_raw = f"/tmp/François/{ident}/exit_code"
    francois_exit_ps = _mac_ps_escape(francois_exit_raw)
    assert "M-'" in francois_py and "M-'" in francois_exit_ps
    francois_line = f"{francois_py} -m actuator.server.runner {francois_exit_ps} cmd"
    assert _runner_line(francois_line, ident)
    assert _runner_line(francois_line, ident, Path(francois_exit_raw))

    chateau_py = _mac_ps_escape("/opt/Château/.venv/bin/python3")
    chateau_exit_raw = f"/tmp/Château/{ident}/exit_code"
    chateau_exit_ps = _mac_ps_escape(chateau_exit_raw)
    assert 'M-"' in chateau_py and 'M-"' in chateau_exit_ps
    chateau_line = f"{chateau_py} -m actuator.server.runner {chateau_exit_ps} cmd"
    assert _runner_line(chateau_line, ident)
    assert _runner_line(chateau_line, ident, Path(chateau_exit_raw))

    # Apostrophe and " - " folder names on both NUL-separated argv and flat ps lines.
    for py_path, exit_path in (
        ("/opt/O'Brien/.venv/bin/python3", f"/opt/O'Brien/jobs/{ident}/exit_code"),
        ("/opt/O'Brien Lab/.venv/bin/python3", f"/opt/O'Brien Lab/jobs/{ident}/exit_code"),
        ("/opt/My - App/.venv/bin/python3", f"/opt/My - App/jobs/{ident}/exit_code"),
    ):
        assert is_runner_argv(
            [py_path, "-m", "actuator.server.runner", exit_path, "cmd"], ident, Path(exit_path)
        )
        assert is_cli_argv(
            [py_path, "-m", "actuator.cli", "train", "--out", f"/tmp/{ident}/report"], ident
        )
        line = f"{py_path} -m actuator.server.runner {exit_path} cmd"
        assert _runner_line(line, ident)
        assert _runner_line(line, ident, Path(exit_path))
        assert is_cli_line(f"{py_path} -m actuator.cli train --out /tmp/{ident}/report", ident)

    # NFC vs NFD normalization match for macOS APFS paths (both raw UTF-8 and macOS ps-escaped).
    nfc_exit = unicodedata.normalize("NFC", f"/tmp/Données/{ident}/exit_code")
    nfd_exit = unicodedata.normalize("NFD", f"/tmp/Données/{ident}/exit_code")
    assert nfc_exit != nfd_exit
    assert _runner_line(f"/usr/bin/python3 -m actuator.server.runner {nfd_exit}", ident, nfc_exit)
    assert _runner_line(f"/usr/bin/python3 -m actuator.server.runner {nfc_exit}", ident, nfd_exit)
    assert _runner_line(
        f"/usr/bin/python3 -m actuator.server.runner {_mac_ps_escape(nfd_exit)}", ident, nfc_exit
    )
    assert _runner_line(
        f"/usr/bin/python3 -m actuator.server.runner {_mac_ps_escape(nfc_exit)}", ident, nfd_exit
    )
    assert is_runner_argv(
        ["/usr/bin/python3", "-m", "actuator.server.runner", nfd_exit], ident, nfc_exit
    )

    # Windows UTF-8 path with exit_file passed, and PowerShell UTF-8 output encoding check.
    win_exit = f"C:\\Users\\René\\Actuator\\{ident}\\exit_code"
    win_line = f'C:\\Users\\René\\.venv\\Scripts\\python.exe -m actuator.server.runner {win_exit}'
    assert _runner_line(win_line, ident, win_exit)
    captured: dict[str, object] = {}

    def _fake_ps_run(cmd, **kwargs):
        captured["cmd"] = cmd
        captured["kwargs"] = kwargs
        return subprocess.CompletedProcess(cmd, 0, stdout=win_line + "\r\n", stderr="")

    with monkeypatch.context() as m:
        m.setattr(jobs_mod.sys, "platform", "win32")
        m.setattr(jobs_mod.os, "name", "nt")
        m.setattr(jobs_mod.subprocess, "run", _fake_ps_run)
        assert jobs_mod._command_line(4321) == win_line
    assert "[Console]::OutputEncoding = [Text.UTF8Encoding]::new($false)" in " ".join(captured["cmd"])
    assert captured["kwargs"].get("encoding") == "utf-8"

    # Spoofed multi-path prefixes must be rejected on both runner and cli line checks.
    for spoof in (
        f"/usr/bin/cat /tmp/fake/python3 -m actuator.server.runner /tmp/{ident}/exit_code cmd",
        f"/bin/sh /tmp/x/python3 -m actuator.server.runner /tmp/{ident}/exit_code cmd",
        f"/usr/bin/env -S /usr/bin/python3 -m actuator.server.runner /tmp/{ident}/exit_code cmd",
        f"C:\\Windows\\System32\\cmd.exe C:\\fake\\python.exe -m actuator.server.runner C:\\tmp\\{ident}\\exit_code",
    ):
        assert not _runner_line(spoof, ident), spoof
        assert not _runner_line(spoof, ident, f"/tmp/{ident}/exit_code"), spoof
    assert not is_cli_line(
        f"/usr/bin/cat /tmp/fake/python3 -m actuator.cli train --out /tmp/{ident}/report", ident
    )
    assert not is_cli_line(
        f"/bin/sh /tmp/x/python3 -m actuator.cli train --out /tmp/{ident}/report", ident
    )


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
        ["sh", "-c", "sleep 120 & echo $!"], stdout=subprocess.PIPE, text=True,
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
