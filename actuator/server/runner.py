"""What a job's process runs: its command, as a child, and how that command ended, written down.

``python -m actuator.server.runner EXIT_FILE COMMAND...`` starts ``COMMAND`` (the job's
``actuator`` command, ``server/jobs.py``) with this process's own standard streams and
environment, waits for it, writes its exit code to ``EXIT_FILE`` (atomically: the file is whole or
absent) and ends the way it ended: with its code, or by the same signal (SIGKILL included, which
no process can catch: it is sent again, never set). A server reads the code from its own child
(``Popen.wait``); a server that started after the one that started the job cannot wait on a
process it did not start, so it reads the code from the file when the process has gone
(``JobStore``'s adoption), and the job's record is finished as it ended.

The server stops a job by signalling its process group (``jobs._stop``), which this process
leads and the command shares, so the command receives the signal itself. This process outlives
it to write down how it ended: SIGTERM, SIGINT and SIGHUP run a handler that does nothing here,
and an ``exec`` gives the command the default actions back (a signal set to be ignored would stay
ignored in it). SIGKILL ends both, and nothing is written: the server that sent it knows.

The command never outlives this process unseen. On Linux it asks the kernel, before it starts, to
send it SIGTERM when this process ends (``prctl(PR_SET_PDEATHSIG)``, ``prctl(2)``; kept across
``exec``), so a runner killed from outside ends its command as a cancel does: the command stops
what it started on SIGTERM (``cli/launch.stops_on_sigterm``). Elsewhere the server ends the job's
process group when it finds this process gone and the group still running (``jobs._end_group``).
Stdlib only."""

from __future__ import annotations

import os
import signal
import subprocess
import sys
from collections.abc import Callable
from contextlib import suppress
from pathlib import Path

__all__ = ["main"]

PR_SET_PDEATHSIG = 1
"""``prctl``'s option that names the signal a process receives when its parent ends
(``<linux/prctl.h>``)."""


def _record(exit_file: Path, code: int) -> None:
    temporary = exit_file.with_name(exit_file.name + ".tmp")
    try:
        temporary.write_text(f"{code}\n", encoding="utf-8")
        os.replace(temporary, exit_file)
    except OSError as exc:
        print(f"actuator: could not record the exit code in {exit_file}: {exc}", file=sys.stderr)


def _ends_with_this_process() -> Callable[[], None] | None:
    """On Linux, what the command runs before it starts (``Popen``'s ``preexec_fn``; this process
    has one thread, so that is safe): it asks for SIGTERM when this process ends, and ends at
    once where this process has already ended (its parent is then another). ``None`` elsewhere,
    and where the C library cannot be loaded."""
    if not sys.platform.startswith("linux"):
        return None
    try:
        import ctypes

        prctl = ctypes.CDLL(None, use_errno=True).prctl
    except (OSError, AttributeError):
        return None
    parent = os.getpid()

    def ask() -> None:
        prctl(PR_SET_PDEATHSIG, int(signal.SIGTERM), 0, 0, 0)
        if os.getppid() != parent:
            os._exit(128 + int(signal.SIGTERM))

    return ask


def main(argv: list[str]) -> int:
    exit_file, command = Path(argv[0]), argv[1:]
    for name in ("SIGTERM", "SIGINT", "SIGHUP"):
        number = getattr(signal, name, None)
        if number is not None:
            signal.signal(number, lambda _signum, _frame: None)
    try:
        # One thread here, so preexec_fn is safe (_ends_with_this_process).
        child = subprocess.Popen(command, preexec_fn=_ends_with_this_process())  # noqa: PLW1509
    except (OSError, subprocess.SubprocessError) as exc:
        print(f"actuator: the job's command could not be started: {exc}", file=sys.stderr)
        _record(exit_file, 127)
        return 127
    code = child.wait()
    _record(exit_file, code)
    if code < 0 and os.name == "posix":  # end by the same signal, as the command did
        # SIGKILL cannot be set (OSError) and needs no setting: it ends this process as it is.
        with suppress(OSError, ValueError):
            signal.signal(-code, signal.SIG_DFL)
        os.kill(os.getpid(), -code)
        return 128 - code
    return code


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
