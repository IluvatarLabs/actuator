"""Shared pure-stdlib test helpers for Invariant-5 security and data-loss tests."""

from __future__ import annotations

import json
import sys
import uuid
from pathlib import Path
from typing import Any

import pytest

EPOCH_TS = "1999-01-01T00:00:00Z"


@pytest.fixture
def isolate_home(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    """Point HOME/XDG/Windows profile env vars at isolated subdirs under ``tmp_path``."""
    for var, sub in (
        ("HOME", "home"),
        ("USERPROFILE", "home"),
        ("XDG_DATA_HOME", "home/data"),
        ("XDG_CONFIG_HOME", "home/config"),
        ("LOCALAPPDATA", "home/local"),
        ("APPDATA", "home/roaming"),
    ):
        monkeypatch.setenv(var, str(tmp_path / sub))


@pytest.fixture
def write_job_record() -> Any:
    """Factory that writes ``job.json`` (and optional ``process.json``) under a job root."""

    def _write(root: Path, kind: str, **kw: Any) -> tuple[str, Path]:
        from actuator.server.jobs import Job

        ident = kw.pop("job_id", None) or str(uuid.uuid4())
        rep = kw.pop("report", None) or (root / ident / "report")
        process = kw.pop("process", None)
        job = Job(
            ident,
            kind,
            str(rep),
            kw.pop("source", "data.jsonl"),
            kw.pop("command", None) or [],
            kw.pop("created_at", EPOCH_TS),
            status=kw.pop("status", "finished"),
            exit_code=kw.pop("exit_code", 0),
            started_at=kw.pop("started_at", EPOCH_TS),
            finished_at=kw.pop("finished_at", EPOCH_TS),
            **kw,
        )
        job_dir = root / ident
        job_dir.mkdir(parents=True, exist_ok=True)
        (job_dir / "job.json").write_text(json.dumps(job.summary()), encoding="utf-8")
        if process is not None:
            (job_dir / "process.json").write_text(json.dumps(process), encoding="utf-8")
        return ident, rep

    return _write


@pytest.fixture
def write_docker_shim(tmp_path: Path) -> Any:
    """Factory that writes an executable POSIX stand-in ``docker`` logging argv JSONL."""

    def _make(*, mode_file: Path | None = None) -> tuple[Path, Path]:
        log_file = tmp_path / "docker_calls.jsonl"
        shim = tmp_path / "docker"
        mode_expr = f"open({str(mode_file)!r}).read().strip()" if mode_file is not None else "'run'"
        shim.write_text(
            f"#!{sys.executable}\n"
            "import json, subprocess, sys\n"
            f"log = {str(log_file)!r}\n"
            f"mode = {mode_expr}\n"
            "argv = sys.argv[1:]\n"
            "with open(log, 'a') as fh:\n"
            "    fh.write(json.dumps(argv) + '\\n')\n"
            "if argv[:1] == ['info']:\n"
            "    sys.exit(0 if mode != 'daemon_down' else 1)\n"
            "if argv[:2] == ['image', 'inspect']:\n"
            "    sys.exit(0 if mode == 'run' else 1)\n"
            "if argv[:2] == ['rm', '-f']:\n"
            "    sys.exit(0)\n"
            "if mode == 'daemon_down':\n"
            "    sys.stderr.write('Cannot connect to the Docker daemon\\n')\n"
            "    sys.exit(125)\n"
            "idx = argv.index('python3')\n"
            "sys.exit(subprocess.run([sys.executable, *argv[idx + 1:]]).returncode)\n",
            encoding="utf-8",
        )
        shim.chmod(0o755)
        return shim, log_file

    return _make
