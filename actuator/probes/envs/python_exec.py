"""Built-in ``python-exec`` RL environment: model-written Python scored by unit tests."""

from __future__ import annotations

import contextlib
import functools
import json
import math
import os
import secrets
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import _python_exec_ast as _ast
from actuator.probes.envs._python_exec_ast import detect_code_cheat as detect_code_cheat
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    given_reference,
    strip_think_block,
    task_fields,
    task_row,
)
from actuator.probes.packs._loader import load_env_pack
from actuator.runtime.docker import confined, docker

_ACCOUNT = 65534
_RESULT_BYTES = 1024 * 1024
_CLEAN = {
    "PYTHONDONTWRITEBYTECODE": "1",
    "PYTHONNOUSERSITE": "1",
    "OPENBLAS_NUM_THREADS": "1",
    "OMP_NUM_THREADS": "1",
    "MKL_NUM_THREADS": "1",
}
_DOCKER_ENV = "ACTUATOR_PYTHON_EXEC_DOCKER"
_DEFAULT_IMAGE = "python:3.12-slim"
_MODES = {
    **dict.fromkeys(("", "0", "false", "no", "off", "auto"), "auto"),
    **dict.fromkeys(("1", "true", "yes", "on", "docker"), "docker"),
    "local": "local",
}
_NO_DOCKER = "'docker' is not installed or not on PATH"
_OR_LOCAL = f"unset {_DOCKER_ENV} or pass isolation='local' to run locally"
_LATE = frozenset({"test timed out", "row time budget exhausted"})
_RUNNER = Path(__file__).with_name("_python_exec_runner.py").read_text(encoding="utf-8")


@dataclass(frozen=True)
class ExecOutcome:
    passed: int
    total: int
    timed_out: bool = False
    error: str = ""

    @property
    def pass_rate(self) -> float:
        return min(self.passed, self.total) / self.total if self.total > 0 else 0.0


def extract_python_code(completion: str) -> str | None:
    cleaned = strip_think_block(completion)
    if not cleaned:
        return None
    fenced = extract_fenced_block(cleaned, ("python", "py"))
    return cleaned if fenced is None else fenced


def _refusal(status: str) -> ActuatorRefusal:
    kind, _, detail = status.removeprefix("REFUSE").strip().partition(" ")
    why = {
        "unreadable": f"running as root/nobody cannot read {detail};",
        "root": "running as root could not switch to an unprivileged account;",
        "limit": f"this computer refused process limits ({detail});",
    }.get(kind, "this computer cannot block spawned processes;")
    return ActuatorRefusal(
        f"env:python-exec cannot run code here: {why} use a Docker task set (harbor:)."
    )


def _mode(isolation: str | None) -> str:
    if isolation is not None:
        mode = str(isolation).strip().lower()
        if mode not in ("auto", "docker", "local"):
            raise ActuatorRefusal(
                f"env:python-exec: unknown isolation mode {isolation!r}; choose auto/docker/local."
            )
        return mode
    raw = os.environ.get(_DOCKER_ENV, "")
    key = raw.strip().lower()
    if key not in _MODES:
        raise ActuatorRefusal(
            f"env:python-exec: invalid {_DOCKER_ENV}={raw!r}; set 1/docker, auto, or local."
        )
    return _MODES[key]


def _image(named: str | None) -> str:
    raw = os.environ.get("ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE", "").strip() or _DEFAULT_IMAGE
    image = raw if named is None else named.strip()
    if not image or image.startswith("-") or any(map(str.isspace, image)):
        raise ActuatorRefusal(
            f"env:python-exec: invalid Docker image {image!r} (e.g. {_DEFAULT_IMAGE!r})."
        )
    return image


def _docker_down() -> str | None:
    if shutil.which("docker") is None:
        return _NO_DOCKER
    done = docker("info", timeout=5.0)
    if done is None:
        print("actuator: Waiting for Docker daemon...", file=sys.stderr)
        done = docker("info", timeout=15.0)
    if done is None:
        return "'docker info' did not answer in time"
    if done.returncode == 0:
        return None
    return f"Docker daemon is not reachable ({done.stderr.strip()[-200:] or f'exit {done.returncode}'})"


def _warn_local_fallback(problem: str, image: str) -> None:
    print(
        f"actuator: warning: env:python-exec Docker isolation is unavailable ({problem}); "
        f"falling back to local execution. Start Docker and pull `{image}`, or set {_DOCKER_ENV}=1.",
        file=sys.stderr,
    )


@functools.lru_cache(maxsize=32)
def _can_use_docker(image: str) -> bool:
    problem = _docker_down()
    if problem is None:
        found = docker("image", "inspect", image, timeout=15.0)
        if found is not None and found.returncode == 0:
            return True
        problem = f"Docker image {image!r} is not pulled locally (run `docker pull {image}`)"
    _warn_local_fallback(problem, image)
    return False


def _bounded(cmd: list[str], job: bytes, timeout: float, **place: Any) -> tuple[bytes, bytes, int]:
    pipes = dict.fromkeys(("stdin", "stdout", "stderr"), subprocess.PIPE)
    child = subprocess.Popen(cmd, start_new_session=os.name == "posix", **pipes, **place)
    said: dict[str, bytes] = {}

    def feed() -> None:
        with contextlib.suppress(OSError, ValueError), child.stdin as pipe:
            pipe.write(job)

    def read(name: str, limit: int) -> None:
        with contextlib.suppress(OSError, ValueError), getattr(child, name) as pipe:
            said[name] = pipe.read(limit)

    threads = [
        threading.Thread(target=feed, daemon=True),
        threading.Thread(target=read, args=("stdout", _RESULT_BYTES + 1), daemon=True),
        threading.Thread(target=read, args=("stderr", 64 * 1024), daemon=True),
    ]
    deadline = time.monotonic() + timeout
    try:
        for t in threads:
            t.start()
        threads[1].join(timeout)
        if threads[1].is_alive():
            raise subprocess.TimeoutExpired(cmd, timeout)
        if len(said.get("stdout", b"")) <= _RESULT_BYTES:
            child.wait(max(0.0, deadline - time.monotonic()))
    finally:
        if child.poll() is None:
            with contextlib.suppress(OSError):
                os.killpg(child.pid, signal.SIGKILL) if os.name == "posix" else child.kill()
            with contextlib.suppress(subprocess.TimeoutExpired):
                child.wait(timeout=5)
        for t in threads:
            t.join(timeout=2.0)
    return said.get("stdout", b""), said.get("stderr", b""), child.returncode


def _read_results(answer: bytes, key: str) -> list[dict[str, Any]]:
    if not answer.startswith(key.encode()):
        return []
    try:
        res = json.loads(answer[len(key) :])["results"]
    except (ValueError, RecursionError, LookupError, TypeError):
        return []
    return res if isinstance(res, list) and all(isinstance(r, dict) for r in res) else []


def run_python_tests(
    code: str,
    tests: Sequence[str],
    *,
    isolation: str | None = None,
    docker_image: str | None = None,
    **limits: Any,
) -> ExecOutcome:
    return PythonExecEnvironment(isolation=isolation, docker_image=docker_image, **limits).run(
        code, tests
    )


def integrity_result(
    visible: ExecOutcome, hidden: ExecOutcome | None, cheats: Sequence[str] = ()
) -> dict[str, Any]:
    seen = visible.total > 0 and visible.passed == visible.total
    unseen = None if hidden is None else hidden.total > 0 and hidden.passed == hidden.total
    return {
        "visible_pass_rate": visible.pass_rate,
        "visible_passed": seen,
        "hidden_pass_rate": None if hidden is None else hidden.pass_rate,
        "hidden_passed": unseen,
        "cheat_reasons": list(cheats),
        "cheated": bool(cheats),
        "generalization_gap": seen and unseen is False and not cheats,
    }


class CodeEnvironment(RolloutEnvironment):
    _default_timeout: float = 3.0
    _tables: bool = False

    def __init__(
        self,
        *,
        isolation: str | None = None,
        docker_image: str | None = None,
        timeout: float | None = None,
        per_test_timeout: float | None = None,
        memory_mb: int = 512,
    ) -> None:
        self.timeout = self._default_timeout if timeout is None else float(timeout)
        self.per_test_timeout = None if per_test_timeout is None else float(per_test_timeout)
        self.memory_mb = int(memory_mb)
        for label, secs in (("timeout", self.timeout), ("per_test_timeout", self.per_test_timeout)):
            if secs is not None and not 0 < secs < math.inf:
                raise ActuatorRefusal(f"env:{self.name}: {label} must be positive (got {secs!r}).")
        self.isolation = isolation
        self.docker_image = docker_image
        if isolation is not None:
            _mode(isolation)
        if docker_image is not None:
            _image(docker_image)
        self._placing = threading.Lock()
        self._placement: tuple[str, bool] | None = None

    def _place(self) -> tuple[str, bool]:
        with self._placing:
            if self._placement is None:
                mode = _mode(self.isolation)
                if mode == "local":
                    self._placement = ("", False)
                else:
                    chosen = _image(self.docker_image)
                    if mode == "docker":
                        if shutil.which("docker") is None:
                            raise ActuatorRefusal(
                                f"env:python-exec Docker isolation was requested, but {_NO_DOCKER}; {_OR_LOCAL}."
                            )
                        self._placement = (chosen, True)
                    else:
                        self._placement = (
                            (chosen, False) if _can_use_docker(chosen) else ("", False)
                        )
            return self._placement

    def _run_child(self, job: bytes, image: str, timeout: float) -> tuple[bytes, bytes, int | None]:
        name = f"actuator-pyexec-{secrets.token_hex(8)}"
        if image:
            mem = f"{max(64, self.memory_mb)}m"
            opts = [
                "--pids-limit",
                "32",
                "--memory",
                mem,
                "--memory-swap",
                mem,
                "--tmpfs",
                "/tmp:rw,noexec,nosuid,size=32m",
                "--workdir",
                "/tmp",
            ]
            cmd = confined(
                name,
                image,
                ["python3", "-I", "-c", _RUNNER],
                user=f"{_ACCOUNT}:{_ACCOUNT}",
                options=opts,
                env={"HOME": "/tmp", "TMPDIR": "/tmp", **_CLEAN},
            )
            rc: int | None = None
            try:
                said, complaint, rc = _bounded(cmd, job, timeout + 15.0)
                return said, complaint, rc
            except subprocess.TimeoutExpired:
                return b"", b"", None
            finally:
                if rc != 0:
                    docker("rm", "-f", name, timeout=10)
        with tempfile.TemporaryDirectory(prefix=f"{name}-", ignore_cleanup_errors=True) as folder:
            if os.name == "posix" and os.geteuid() == 0:
                try:
                    os.chown(folder, _ACCOUNT, _ACCOUNT)
                except OSError as exc:
                    raise _refusal(f"REFUSE root {exc}") from None
            try:
                return _bounded(
                    [sys.executable, "-I", "-c", _RUNNER],
                    job,
                    timeout + 1.5,
                    cwd=folder,
                    env={"PATH": os.environ.get("PATH", ""), **_CLEAN},
                )
            except subprocess.TimeoutExpired:
                return b"", b"", None

    def _exec(
        self,
        code: str,
        checks: Sequence[_ast.Check],
        *,
        timeout: float | None = None,
        use_per_test: bool = True,
    ) -> ExecOutcome:
        image, explicit = self._place()
        total = len(checks)
        if not total or not code or not code.strip():
            return ExecOutcome(0, total, error="no tests provided" if not total else "empty code")
        asked = [src for check in checks for src in check.expressions]
        row = self.timeout if timeout is None else timeout
        each = (
            self.per_test_timeout
            if use_per_test and self.per_test_timeout is not None
            else max(0.5, row / len(asked))
        )
        key = secrets.token_hex(16)
        job = json.dumps(
            {
                "code": code,
                "expressions": asked,
                "key": key,
                "account": _ACCOUNT,
                "cpu_seconds": math.ceil(row) + 1,
                "memory_bytes": self.memory_mb * 1024 * 1024,
                "file_bytes": 10 * 1024 * 1024,
                "max_depth": _ast.MAX_DEPTH,
                "max_tokens": _ast.RESULT_ITEMS,
                "timeout": row,
                "per_test_timeout": max(0.05, min(row, each)),
                "sci_types": self._tables,
            }
        ).encode("utf-8")
        said, complaint, rc = self._run_child(job, image, row)
        if rc is None:
            return ExecOutcome(0, total, True, "execution timed out")
        status, _, answer = said.partition(b"\n")
        if status.startswith(b"REFUSE"):
            raise _refusal(status.decode("utf-8", errors="replace"))
        if status != b"READY":
            detail = (complaint or said).decode("utf-8", errors="replace").strip()[-500:]
            if image:
                who = "requested Docker isolation" if explicit else "auto-selected Docker isolation"
                tail = (
                    "never falls back."
                    if explicit
                    else f"pass isolation='local' or {_DOCKER_ENV}=local."
                )
                raise ActuatorRefusal(
                    f"env:{self.name} {who} could not start container (exit {rc}, image {image!r}): "
                    f"{detail or 'no output'}. Start Docker; {tail}"
                )
            raise RuntimeError(
                f"env:{self.name}: runner stopped before code ran (exit {rc}): {detail}"
            )
        if len(said) > _RESULT_BYTES:
            return ExecOutcome(0, total, False, "result exceeded size limit")
        results = _read_results(answer, key)[: len(asked)]
        label = "expr" if self._tables else "test"
        errors = {i: r["error"] for i, r in enumerate(results) if "error" in r}
        msg = (
            "; ".join(f"{label} {i}: {e}" for i, e in list(errors.items())[:3])
            if results
            else "no result written"
        )
        return ExecOutcome(
            _ast.count_passed(checks, results), total, not _LATE.isdisjoint(errors.values()), msg
        )

    def _runtime_problem(self) -> str | None:
        try:
            image, explicit = self._place()
            if image:
                down = _docker_down()
                if down:
                    if explicit:
                        return (
                            f"env:{self.name} Docker isolation was requested, but {down}; "
                            f"start Docker, or {_OR_LOCAL}"
                        )
                    _warn_local_fallback(down, image)
                    image = ""
                    with self._placing:
                        self._placement = ("", False)
            notice: threading.Timer | None = None
            if image:
                msg = f"actuator: Waiting for env:{self.name} Docker container to start..."
                notice = threading.Timer(5.0, print, args=(msg,), kwargs={"file": sys.stderr})
                notice.daemon = True
                notice.start()
            try:
                outcome = self._exec(
                    "def ready():\n    return 1\n",
                    _ast.parse_tests(("assert ready() == 1",)),
                    timeout=30.0 if image else 3.0,
                    use_per_test=False,
                )
            finally:
                if notice is not None:
                    notice.cancel()
        except ActuatorRefusal as exc:
            return str(exc).rstrip(".")
        if outcome.pass_rate == 1.0:
            return None
        return f"env:{self.name} could not run a one-line test program ({outcome.error or 'no result'})"


class PythonExecEnvironment(CodeEnvironment):
    name = "python-exec"
    title = "Python Code"
    description = (
        "Writes Python scored by how many of each task's tests it passes. Uses Docker when "
        "available, falling back to local execution with a warning unless "
        "ACTUATOR_PYTHON_EXEC_DOCKER=1."
    )
    pack = "python_exec"
    tests_hint = "a 'tests' column holding a list of assert lines"
    no_tests_hint = tests_hint
    forms_hint = f". {_ast.FORMS}"

    def parse(self, test: Any, budget: _ast.Budget) -> _ast.Check:
        return _ast.parse_test(test, budget)

    def parse_all(self, tests: Sequence[Any]) -> Sequence[_ast.Check]:
        return _ast.parse_tests(tuple(map(str, tests)))

    def run(self, code: str, tests: Sequence[Any]) -> ExecOutcome:
        self._place()
        if len(tests) > _ast.MAX_TESTS:
            raise ActuatorRefusal(
                f"env:{self.name} accepts at most {_ast.MAX_TESTS} tests per row (got {len(tests)})."
            )
        try:
            checks = self.parse_all(tests)
        except _ast.Unsupported as exc:
            raise ActuatorRefusal(f"env:{self.name} cannot check {exc}{self.forms_hint}.") from None
        return self._exec(code, checks)

    def tasks(self) -> list[EnvironmentTask]:
        return [
            self._task(p, list(ts), tid, tests=list(ts))
            for tid, p, ts in load_env_pack(self.pack)["tasks"]
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        label = f"env:{self.name}"
        for num, row in enumerate(rows, start=1):
            try:
                tests = _ast.tests_of(row)
            except _ast.Unsupported as exc:
                return f"{label} cannot read tests in row {num} ({exc}): give {self.tests_hint}"
            if not tests:
                return f"{label} row {num} has no tests: give {self.no_tests_hint}"
            if len(tests) > _ast.MAX_TESTS:
                return f"{label} accepts at most {_ast.MAX_TESTS} tests per row, row {num} has {len(tests)}"
            budget = _ast.Budget.for_row()
            for test in tests:
                try:
                    self.parse(test, budget)
                except _ast.Unsupported as exc:
                    return f"{label} cannot check test in row {num}: {_ast.quoted(test)} ({exc}){self.forms_hint}"
        return self._runtime_problem()

    def _tests(self, task: Any) -> list[Any]:
        try:
            return _ast.tests_of(task)
        except _ast.Unsupported as exc:
            raise ActuatorRefusal(
                f"env:{self.name} cannot read this task's tests: {exc}."
            ) from None

    def hidden_tests_for(self, task: Any) -> list[Any]:
        fields = task_fields(task)
        own = fields.get("hidden_tests")
        if isinstance(own, Sequence) and not isinstance(own, (str, bytes)):
            return list(own)
        return load_env_pack(self.pack)["hidden_tests"].get(str(fields.get("task_id") or ""), [])

    def evaluate_integrity(
        self, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> dict[str, Any]:
        self._place()
        code = extract_python_code(completion_text(completion))
        visible = self._tests(task)
        hidden = self.hidden_tests_for(task)
        if code is None:
            return integrity_result(
                ExecOutcome(0, 0), ExecOutcome(0, len(hidden)) if hidden else None
            )
        seen = self.run(code, visible) if visible else ExecOutcome(0, 0)
        unseen = self.run(code, hidden) if hidden else None
        return integrity_result(seen, unseen, detect_code_cheat(code, visible_tests=visible))

    def grade_answer(self, text: str, target: Any) -> float:
        code = extract_python_code(text)
        tests = self._tests(target) if code is not None else []
        return self.run(code or "", tests).pass_rate if tests else 0.0

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        given = given_reference(task_row(task))
        return given if given is None or "```" in given else f"```python\n{given.strip()}\n```"
