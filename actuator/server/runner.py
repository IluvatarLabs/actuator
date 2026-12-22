# SPDX-License-Identifier: AGPL-3.0-only
# Copyright 2026 Iluvatar Labs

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
import re
import signal
import subprocess
import sys
import unicodedata
import uuid
from collections.abc import Callable, Sequence
from contextlib import suppress
from pathlib import Path

__all__ = [
    "CLI_MODULE",
    "EXIT_NAME",
    "RUNNER_MODULE",
    "is_cli_argv",
    "is_cli_line",
    "is_runner_argv",
    "is_runner_line",
    "main",
]

RUNNER_MODULE = "actuator.server.runner"
CLI_MODULE = "actuator.cli"
EXIT_NAME = "exit_code"
_PYTHON_EXE = re.compile(r"^(?:python(?:\d+(?:\.\d+)*)?w?|pypy\d*)(?:\.exe)?$", re.IGNORECASE)

PR_SET_PDEATHSIG = 1
"""``prctl``'s option that names the signal a process receives when its parent ends
(``<linux/prctl.h>``)."""


def _canonical_uuid(value: str) -> bool:
    try:
        return isinstance(value, str) and str(uuid.UUID(value)) == value
    except ValueError:
        return False


def _mac_ps_escape(text: str) -> str:
    """Encode non-ASCII UTF-8 bytes the way macOS ``ps`` in ``LC_ALL=C`` prints them
    (BSD ``strvis`` ``VIS_META``: ``M-`` plus the printable low 7 bits, or ``M-^`` for controls)."""
    out: list[str] = []
    for byte in text.encode("utf-8"):
        if 0x20 <= byte < 0x7F:
            out.append(chr(byte))
        elif byte >= 0x80:
            low = byte & 0x7F
            if low < 0x20:
                out.append(f"M-^{chr(low + 0x40)}")
            elif low == 0x7F:
                out.append("M-^?")
            else:
                out.append(f"M-{chr(low)}")
        elif byte < 0x20:
            out.append(f"^{chr(byte + 0x40)}")
        else:
            out.append("^?")
    return "".join(out)


def _unwrap_quotes(token: str) -> str | None:
    if len(token) >= 2 and token[0] == token[-1] and token[0] in ('"', "'"):
        inner = token[1:-1]
        if token[0] in inner:
            return None
        return inner
    return token


def _is_abs_path(token: str) -> bool:
    return token.startswith(("/", "\\")) or (
        len(token) >= 3 and token[0].isalpha() and token[1] == ":" and token[2] in ("/", "\\")
    )


def _expected_path_variants(raw: str) -> tuple[str, ...]:
    """Every encoding a platform may print for ``raw``: literal and ``realpath``, NFC and NFD
    Unicode normalizations (macOS APFS), and macOS C-locale ``ps`` byte-escaped forms."""
    roots = [raw]
    with suppress(OSError):
        real = os.path.realpath(raw)
        if real not in roots:
            roots.append(real)
    normalized: list[str] = []
    for item in roots:
        for form in (item, unicodedata.normalize("NFC", item), unicodedata.normalize("NFD", item)):
            if form not in normalized:
                normalized.append(form)
    expanded: list[str] = []
    for item in normalized:
        if item not in expanded:
            expanded.append(item)
        escaped = _mac_ps_escape(item)
        if escaped not in expanded:
            expanded.append(escaped)
    return tuple(expanded)


def _strip_mac_ps_quote_escapes(text: str) -> str:
    """Remove macOS ``ps`` VIS_META byte-escapes that end in quote characters (``M-'`` for 0xA7
    and ``M-\"`` for 0xA2) before checking for literal shell quote delimiters."""
    return text.replace("M-'", "").replace('M-"', "")


def _is_python_exe_argv(argv0: str) -> bool:
    """Whether an exact ``argv[0]`` entry (already NUL-separated in Linux ``/proc/<pid>/cmdline``)
    names a Python executable, allowing apostrophes or `` - `` inside parent folder names."""
    if not argv0:
        return False
    base = argv0.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_PYTHON_EXE.fullmatch(base))


def _is_python_exe_line(prefix: str) -> bool:
    """Whether ``prefix`` (before ``-m <module>`` in a flat ``ps`` or PowerShell line) is a single
    Python executable path rather than a shell/command wrapper with arguments."""
    stripped = prefix.strip()
    if not stripped:
        return False
    quoted = len(stripped) >= 2 and stripped[0] == stripped[-1] and stripped[0] in ('"', "'")
    path = _unwrap_quotes(stripped)
    if path is None:
        return False
    if sys.executable:
        expected_py = _expected_path_variants(sys.executable)
        if path in expected_py:
            return True
        if os.name == "nt":
            folded = path.replace("/", "\\").lower()
            if any(item.replace("/", "\\").lower() == folded for item in expected_py):
                return True
    if not quoted:
        cleaned = _strip_mac_ps_quote_escapes(path)
        if '"' in cleaned:
            return False
        parts = path.split()
        if len(parts) > 1:
            if not _is_abs_path(path):
                return False
            # Reject flag-like tokens (-c, -S, --eval) while allowing standalone "-" inside
            # folder names such as "/opt/My - App/.venv/bin/python3".
            if any(len(part) > 1 and part.startswith("-") for part in parts):
                return False
            # Reject multi-token prefixes where a later token begins a new path, blocking
            # "/usr/bin/cat /tmp/fake/python3 ..." and "/bin/sh /tmp/x/python3 ..." spoofs.
            if any(_is_abs_path(part) for part in parts[1:]):
                return False
            cleaned_parts = cleaned.split()
            if any(part.startswith("'") or part.endswith("'") for part in cleaned_parts):
                return False
        elif cleaned.startswith("'") or cleaned.endswith("'"):
            return False
    base = path.replace("\\", "/").rsplit("/", 1)[-1]
    return bool(_PYTHON_EXE.fullmatch(base))


def _expected_exit_paths(exit_file: str | Path) -> tuple[str, ...]:
    return _expected_path_variants(str(exit_file))


def _matches_exit_arg(arg: str, job_id: str, exit_file: str | Path | None = None) -> bool:
    unwrapped = _unwrap_quotes(arg.strip())
    if unwrapped is None:
        return False
    suffixes = (f"/{job_id}/{EXIT_NAME}", f"\\{job_id}\\{EXIT_NAME}")
    if not any(unwrapped.endswith(suffix) for suffix in suffixes):
        return False
    if exit_file is None:
        return True
    expected = _expected_exit_paths(exit_file)
    if unwrapped in expected:
        return True
    if os.name == "nt":
        folded = unwrapped.replace("/", "\\").lower()
        return any(item.replace("/", "\\").lower() == folded for item in expected)
    return False


def is_runner_argv(
    argv: Sequence[str],
    job_id: str,
    exit_file: str | Path | None = None,
) -> bool:
    """Whether exact process ``argv`` is the runner of job ``job_id``:
    ``<python> -m actuator.server.runner <exit_file> [...]``."""
    if not _canonical_uuid(job_id) or len(argv) < 4:
        return False
    if not _is_python_exe_argv(argv[0]):
        return False
    if argv[1] != "-m" or argv[2] != RUNNER_MODULE:
        return False
    return _matches_exit_arg(argv[3], job_id, exit_file)


def _split_first_arg(
    rest: str, job_id: str, exit_file: str | Path | None
) -> tuple[str, str] | None:
    """Extract the first argument (the runner's ``EXIT_FILE``) from the text following
    ``-m actuator.server.runner ``, handling quoted paths and unquoted paths with spaces."""
    text = rest.lstrip()
    if not text:
        return None
    if text[0] in ('"', "'"):
        quote = text[0]
        end = text.find(quote, 1)
        if end == -1:
            return None
        after = text[end + 1 :]
        if after and not after[0].isspace():
            return None
        return text[: end + 1], after
    if exit_file is not None:
        for exp in _expected_exit_paths(exit_file):
            if text == exp or (text.startswith(exp) and text[len(exp) : len(exp) + 1].isspace()):
                return exp, text[len(exp) :]
            if os.name == "nt":
                folded_exp = exp.replace("/", "\\").lower()
                head = text[: len(exp)]
                if head.replace("/", "\\").lower() == folded_exp and (
                    len(text) == len(exp) or text[len(exp)].isspace()
                ):
                    return head, text[len(exp) :]
        return None
    for sep in ("/", "\\"):
        suffix = f"{sep}{job_id}{sep}{EXIT_NAME}"
        at = text.find(suffix)
        if at == -1:
            continue
        end = at + len(suffix)
        after = text[end:]
        if after and not after[0].isspace():
            continue
        arg = text[:end]
        cleaned_arg = _strip_mac_ps_quote_escapes(arg)
        if '"' in cleaned_arg:
            continue
        # Ensure nothing resembling an earlier argument sits inside an unquoted path with spaces.
        parts = arg.split()
        if len(parts) > 1:
            if not _is_abs_path(arg):
                continue
            if any(len(part) > 1 and part.startswith("-") for part in parts):
                continue
            if any(part.endswith((f"/{EXIT_NAME}", f"\\{EXIT_NAME}")) for part in parts[:-1]):
                continue
            if any(_is_abs_path(part) for part in parts[1:]):
                continue
            cleaned_parts = cleaned_arg.split()
            if any(part.startswith("'") or part.endswith("'") for part in cleaned_parts):
                continue
        elif cleaned_arg.startswith("'") or cleaned_arg.endswith("'"):
            continue
        return arg, after
    return None


def is_runner_line(
    line: str,
    job_id: str,
    exit_file: str | Path | None = None,
) -> bool:
    """Whether command line ``line`` is the runner of job ``job_id``: exact
    ``<python> -m actuator.server.runner <exit_file> [...]``, never a substring mention inside
    another command."""
    if not _canonical_uuid(job_id) or not line:
        return False
    marker = f" -m {RUNNER_MODULE} "
    idx = line.find(marker)
    if idx == -1:
        return False
    prefix = line[:idx]
    if not _is_python_exe_line(prefix):
        return False
    extracted = _split_first_arg(line[idx + len(marker) :], job_id, exit_file)
    if extracted is None:
        return False
    exit_arg, _after = extracted
    return _matches_exit_arg(exit_arg, job_id, exit_file)


def is_cli_argv(argv: Sequence[str], job_id: str) -> bool:
    """Whether exact process ``argv`` runs job ``job_id``'s own ``actuator.cli`` command."""
    if not _canonical_uuid(job_id) or len(argv) < 4:
        return False
    if not _is_python_exe_argv(argv[0]) or argv[1] != "-m" or argv[2] != CLI_MODULE:
        return False
    needles = (f"/{job_id}/", f"\\{job_id}\\", f"/{job_id}", f"\\{job_id}")
    return any(
        arg.endswith(needles[2:]) or needles[0] in arg or needles[1] in arg for arg in argv[3:]
    )


def is_cli_line(line: str, job_id: str) -> bool:
    """Whether command line ``line`` runs job ``job_id``'s own ``actuator.cli`` command."""
    if not _canonical_uuid(job_id) or not line:
        return False
    marker = f" -m {CLI_MODULE} "
    idx = line.find(marker)
    if idx == -1:
        return False
    if not _is_python_exe_line(line[:idx]):
        return False
    rest = line[idx + len(marker) :]
    return re.search(rf"[\\/]{re.escape(job_id)}(?:[\\/]|$|\s|[\"'])", rest) is not None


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
    exit_file = Path(argv[0])
    command = argv[1:]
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
