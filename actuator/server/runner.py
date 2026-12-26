# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

"""Run one job's command, manage process-group shutdown, locks, and task folders."""

from __future__ import annotations

import logging
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
import uuid
from contextlib import suppress
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_text, file_lock
from actuator.runtime import launch

logger = logging.getLogger(__name__)
RUNNER_MODULE = "actuator.server.runner"
CLI_MODULE = "actuator.cli"
EXIT_NAME = "exit_code"
LOCK_NAME = "runner.lock"
SERVE_LOCK = ".serve.lock"
TASKS_PREFIX = "actuator-job-"


def canonical_uuid(value: Any) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def held(lock: Path) -> bool:
    """Whether a live process holds ``lock``; the system frees it however that process ends."""
    if not lock.is_file():
        return False
    try:
        with file_lock(lock, timeout=0):
            return False
    except ActuatorRefusal as exc:
        return exc.code == "in_use"


def end_group(pgid: int | None, *, asked: bool = False) -> bool:
    from actuator.runtime._process import pgid_alive, terminate_process_group

    if os.name != "posix" or not pgid or not pgid_alive(pgid):
        return True
    deadline = time.monotonic() + launch.STOP_GRACE
    while asked and pgid_alive(pgid) and time.monotonic() < deadline:
        time.sleep(0.05)
    try:
        if pgid_alive(pgid):
            grace = 0.0 if asked else launch.STOP_GRACE
            terminate_process_group(None, pgid, grace_s=grace, label="Job")
    except PermissionError:
        return True
    except RuntimeError:
        return False
    return True


def remove_tasks(tasks: str | None, job_id: str) -> None:
    if not tasks:
        return
    parent, name = os.path.split(tasks)
    temp = tempfile.gettempdir()
    ours = canonical_uuid(job_id) and name.startswith(f"{TASKS_PREFIX}{job_id}-")
    if not ours or parent not in (temp, os.path.realpath(temp)) or os.path.islink(tasks):
        logger.warning("job %s names non-server task folder %s; leaving it alone", job_id, tasks)
        return
    with suppress(FileNotFoundError):
        if os.listdir(tasks):
            with suppress(OSError, RuntimeError, ValueError):
                launch.remove_task_containers(Path(tasks))
        shutil.rmtree(tasks, ignore_errors=True)


def delete_aside(aside: Path) -> str | None:
    try:
        aside.unlink() if aside.is_symlink() else shutil.rmtree(aside)
    except OSError as exc:
        logger.warning("%s was not wholly deleted (%s); retrying next start", aside, exc)
        return f"{aside} ({exc.strerror or 'could not be deleted'})"
    return None


def _wait_for_command(_signum: int, _frame: object) -> None:
    """The command gets the same signal through the group; stay to record how it ended."""


def _record(exit_file: Path, code: int) -> int:
    try:
        atomic_write_text(exit_file, f"{code}\n")
    except OSError as exc:
        print(f"actuator: could not record exit code in {exit_file}: {exc}", file=sys.stderr)
    return code


def main(argv: list[str]) -> int:
    exit_file = Path(argv[0])
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        num = getattr(signal, name, None)
        if num is not None:
            signal.signal(num, _wait_for_command)
    with file_lock(exit_file.with_name(LOCK_NAME)) as lock:
        shared = {"pass_fds": (lock.fileno(),)} if os.name == "posix" else {}
        try:
            code = subprocess.Popen(argv[1:], **shared).wait()
        except (OSError, subprocess.SubprocessError) as exc:
            print(f"actuator: command could not start: {exc}", file=sys.stderr)
            return _record(exit_file, 127)
        _record(exit_file, code)
    if code < 0 and os.name == "posix":
        with suppress(OSError, ValueError):
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
