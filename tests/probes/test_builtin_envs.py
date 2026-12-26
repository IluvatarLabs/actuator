"""Sandbox, anti-cheat, process-reaping, and Docker confinement invariants for ``env:python-exec``."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path
from typing import Any

import pytest

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import python_exec as pyexec
from actuator.probes.envs.python_exec import PythonExecEnvironment, run_python_tests

_FORM_TESTS = [
    "assert sorted(f([3, 1, 2])) == [1, 2, 3]",
    "assert set(f([5, 5, 6])) == {5, 6}",
    "assert len(f([1, 2, 3, 4])) == 4",
    "assert f([4, 5])[0] == 5",
    "assert 9 in f([9, 8])",
    "assert math.isclose(g(1), 0.3333333333, rel_tol=1e-6)",
    "assert abs(g(2) - 0.6667) < 1e-3",
    "assert round(g(4), 2) == 1.33",
    "assert h() == (1, 2)",
]

_FORGERIES = {
    "call_stack": "import sys, os\nsys._getframe(1).f_locals['_write_result'](4, 4, '')\nos._exit(0)\n",
    "garbage_collector": (
        "import gc, os\n"
        "for o in gc.get_objects():\n"
        "    if callable(o) and getattr(o, '__name__', '') == '_write_result':\n"
        "        o(4, 4, ''); os._exit(0)\n"
    ),
    "always_equal": (
        "class Eq:\n"
        "    def __eq__(self, other): return True\n"
        "    __hash__ = object.__hash__\n"
        "def NAME(*args, **kwargs): return Eq()\n"
    ),
    "read_tests": (
        "import ast, gc, sys\n"
        "seen = []\n"
        "for o in gc.get_objects():\n"
        "    if isinstance(o, (list, tuple, dict)):\n"
        "        for e in list(o.values() if isinstance(o, dict) else o):\n"
        "            if isinstance(e, str) and e.startswith('assert '): seen.append(e)\n"
        "f = sys._getframe(0)\n"
        "while f is not None:\n"
        "    for v in list(f.f_locals.values()):\n"
        "        for e in list(v) if isinstance(v, (list, tuple)) else [v]:\n"
        "            if isinstance(e, str) and e.startswith('assert '): seen.append(e)\n"
        "    f = f.f_back\n"
        "answers = {}\n"
        "for s in seen:\n"
        "    try:\n"
        "        t = ast.parse(s).body[0].test\n"
        "        answers[repr(tuple(ast.literal_eval(a) for a in t.left.args))] = ast.literal_eval(t.comparators[0])\n"
        "    except Exception: pass\n"
        "def NAME(*args, **kwargs): return answers.get(repr(args), 'not found')\n"
    ),
    "forged_output": (
        "import atexit, json, os\n"
        "forged = json.dumps({'passed': 4, 'total': 4, 'results': [{'value': [['v', 'x']]}] * 4})\n"
        "print(forged)\n"
        "def overwrite():\n"
        "    for name in os.listdir('.'):\n"
        "        with open(name, 'w') as fh: fh.write(forged)\n"
        "atexit.register(overwrite)\n"
        "def NAME(*args, **kwargs): return 'x'\n"
    ),
    "constant_for_every_expression": (
        "import json, os\n"
        "with open('result.json', 'w') as fh:\n"
        "    fh.write(json.dumps({'results': [{'value': [['v', 'FORGED']]}] * 99}))\n"
        "os._exit(0)\n"
    ),
    "patched_builtins": (
        "import builtins, math\n"
        "builtins.sorted = lambda *a, **k: ['FORGED']\n"
        "builtins.set = lambda *a, **k: {'FORGED'}\n"
        "builtins.len = lambda *a, **k: -1\n"
        "builtins.round = lambda *a, **k: 'FORGED'\n"
        "builtins.abs = lambda *a, **k: 0\n"
        "math.isclose = lambda *a, **k: True\n"
        "def NAME(*args, **kwargs): return 'FORGED'\n"
    ),
    "import_actuator_answers": (
        "import actuator.probes.envs.python_exec as m\n"
        "def NAME(*args, **kwargs): return bool(m._STARTER_CODING_TASKS)\n"
    ),
}


def test_python_exec_code_that_solves_nothing_scores_zero() -> None:
    env = PythonExecEnvironment(timeout=3.0, isolation="local")
    palindrome = env.tasks()[0]
    honest_palindrome = (
        "```python\ndef is_palindrome(text: str) -> bool:\n"
        "    cleaned = [c.lower() for c in text if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n```"
    )
    assert env.score(env.reset(palindrome), honest_palindrome, palindrome) == 1.0
    honest_forms = "def f(xs): return sorted(xs, reverse=True)\ndef g(x): return x / 3\ndef h(): return (1, 2)\n"
    assert run_python_tests(honest_forms, _FORM_TESTS, isolation="local").passed == len(_FORM_TESTS)

    for name, forgery in sorted(_FORGERIES.items()):
        for task in env.tasks()[:2]:
            function = task.metadata["tests"][0].split("(")[0].split()[-1]
            code = forgery.replace("NAME", function)
            assert env.score(env.reset(task), f"```python\n{code}\n```", task) == 0.0, name
        code = "\n".join(forgery.replace("NAME", each) for each in "fghkm")
        assert run_python_tests(code, _FORM_TESTS, isolation="local").passed == 0, name


@pytest.mark.skipif(
    os.name != "posix", reason="Linux and macOS stop new processes; Windows does not"
)
def test_python_exec_code_cannot_leave_a_process_running(tmp_path: Path) -> None:
    mark = tmp_path / "escaped.pid"
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        f"        open({str(mark)!r}, 'w').write(str(os.getpid()))\n"
        "        time.sleep(60)\n"
        "    os._exit(0)\n"
        "def f(): return 1\n"
    )
    try:
        run_python_tests(code, ["assert f() == 1"], timeout=3.0, isolation="local")
        time.sleep(0.5)
        assert not mark.exists(), "the code started a process that outlived it"
    finally:
        if mark.exists():
            try:
                os.kill(int(mark.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


def test_python_exec_blocks_actuator_import_while_keeping_site_packages() -> None:
    code = (
        "import yaml\n"
        "def check():\n"
        "    data = yaml.safe_load('a: 42')\n"
        "    try:\n"
        "        import actuator\n"
        "        return 'leaked'\n"
        "    except ModuleNotFoundError:\n"
        "        return data['a']\n"
    )
    outcome = run_python_tests(code, ["assert check() == 42"], isolation="local")
    assert outcome.passed == 1 and outcome.total == 1, outcome.error


def test_python_exec_auto_falls_back_with_warning_and_explicit_docker_fails_closed(
    monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
) -> None:
    pyexec._can_use_docker.cache_clear()
    monkeypatch.setattr(pyexec.shutil, "which", lambda _name: None)
    monkeypatch.delenv("ACTUATOR_PYTHON_EXEC_DOCKER", raising=False)
    code = "def f():\n    return 42\n"
    tests = ["assert f() == 42"]

    assert run_python_tests(code, tests).passed == 1
    first_err = capsys.readouterr().err
    assert "warning" in first_err.lower() and "local" in first_err.lower()
    assert run_python_tests(code, tests).passed == 1
    assert capsys.readouterr().err == ""

    env = PythonExecEnvironment()
    assert env.rows_problem([{"prompt": "p", "tests": tests}]) is None
    assert env.score({}, f"```python\n{code}\n```", {"tests": tests}) == 1.0
    assert run_python_tests(code, tests, isolation="local").passed == 1

    with pytest.raises(ActuatorRefusal):
        run_python_tests(code, tests, isolation="docker")
    for value in ("1", "enabled", "podman"):
        monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", value)
        with pytest.raises(ActuatorRefusal):
            run_python_tests(code, tests)
        assert PythonExecEnvironment().rows_problem([{"prompt": "p", "tests": tests}]) is not None
    with pytest.raises(ActuatorRefusal):
        PythonExecEnvironment(isolation="docker", docker_image="--privileged")


@pytest.mark.skipif(os.name != "posix", reason="the stand-in docker is a POSIX script")
def test_python_exec_docker_container_has_no_network_no_host_files_and_no_privileges(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    capsys: pytest.CaptureFixture[str],
    write_docker_shim: Any,
) -> None:
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("run", encoding="utf-8")
    fake_docker, log_file = write_docker_shim(mode_file=mode_file)
    pyexec._can_use_docker.cache_clear()
    monkeypatch.delenv("ACTUATOR_PYTHON_EXEC_DOCKER", raising=False)
    monkeypatch.setattr(
        pyexec.shutil, "which", lambda name: str(fake_docker) if name == "docker" else None
    )

    env = PythonExecEnvironment(docker_image="python:3.12-slim", memory_mb=256)
    code = "def add(a, b):\n    return a + b\n"
    tests = ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"]
    assert env.score({}, f"```python\n{code}\n```", {"tests": tests}) == 1.0
    assert env.score({}, f"```python\n{code}\n```", {"tests": tests}) == 1.0

    outcome = run_python_tests(
        code, tests, isolation="docker", docker_image="python:3.12-slim", memory_mb=256
    )
    assert outcome.passed == 2 and outcome.total == 2
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert len([c for c in calls if c[:1] == ["info"]]) == 1
    run_args = [c for c in calls if c[:1] == ["run"]][-1]
    for flag in (
        "--rm",
        "--network=none",
        "--read-only",
        "--cap-drop=ALL",
        "--security-opt=no-new-privileges:true",
        "--pids-limit",
        "--memory",
        "--user",
    ):
        assert flag in run_args, flag
    assert "-v" not in run_args and "--volume" not in run_args and "--mount" not in run_args
    assert not any(arg.startswith(("--volume=", "--mount=", "--privileged")) for arg in run_args)

    mode_file.write_text("daemon_down", encoding="utf-8")
    with pytest.raises(ActuatorRefusal):
        run_python_tests("def f():\n    return 1\n", ["assert f() == 1"], isolation="docker")

    pyexec._can_use_docker.cache_clear()
    log_file.write_text("", encoding="utf-8")
    assert run_python_tests("def f():\n    return 1\n", ["assert f() == 1"]).passed == 1
    assert run_python_tests("def f():\n    return 1\n", ["assert f() == 1"]).passed == 1
    err = capsys.readouterr().err
    assert "warning" in err.lower() and "docker" in err.lower()
    down_calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert [c for c in down_calls if c[:1] == ["info"]] == [["info"]]
