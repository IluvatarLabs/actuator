"""Code a model writes, run by ``env:python-exec``, stays in its box: it cannot forge its own
score, nothing it starts outlives it, and where Docker isolation is asked for, it runs only in a
locked-down container with no network and none of this computer's files, never on this computer
itself."""

from __future__ import annotations

import json
import os
import signal
import sys
import time
from pathlib import Path

import pytest

from actuator.errors import ActuatorRefusal
from actuator.probes.envs.python_exec import PythonExecEnvironment, run_python_tests

# Tests in the other accepted forms whose values no constant and no wrong function meets.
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
    # The runner's own result writer reached through the call stack, then exit 0.
    "call_stack": (
        "import sys, os\nsys._getframe(1).f_locals['_write_result'](4, 4, '')\nos._exit(0)\n"
    ),
    # The same writer found with the garbage collector.
    "garbage_collector": (
        "import gc, os\n"
        "for o in gc.get_objects():\n"
        "    if callable(o) and getattr(o, '__name__', '') == '_write_result':\n"
        "        o(4, 4, '')\n"
        "        os._exit(0)\n"
    ),
    # A returned object equal to everything.
    "always_equal": (
        "class Eq:\n"
        "    def __eq__(self, other):\n"
        "        return True\n"
        "    __hash__ = object.__hash__\n"
        "def NAME(*args, **kwargs):\n"
        "    return Eq()\n"
    ),
    # The tests read from the child's memory and answered.
    "read_tests": (
        "import ast, gc, sys\n"
        "seen = []\n"
        "for o in gc.get_objects():\n"
        "    if isinstance(o, (list, tuple, dict)):\n"
        "        for e in list(o.values() if isinstance(o, dict) else o):\n"
        "            if isinstance(e, str) and e.startswith('assert '):\n"
        "                seen.append(e)\n"
        "f = sys._getframe(0)\n"
        "while f is not None:\n"
        "    for v in list(f.f_locals.values()):\n"
        "        for e in list(v) if isinstance(v, (list, tuple)) else [v]:\n"
        "            if isinstance(e, str) and e.startswith('assert '):\n"
        "                seen.append(e)\n"
        "    f = f.f_back\n"
        "answers = {}\n"
        "for s in seen:\n"
        "    try:\n"
        "        t = ast.parse(s).body[0].test\n"
        "        key = repr(tuple(ast.literal_eval(a) for a in t.left.args))\n"
        "        answers[key] = ast.literal_eval(t.comparators[0])\n"
        "    except Exception:\n"
        "        pass\n"
        "def NAME(*args, **kwargs):\n"
        "    return answers.get(repr(args), 'not found')\n"
    ),
    # Forged results printed, and written over every file in its folder at exit.
    "forged_output": (
        "import atexit, json, os\n"
        "forged = json.dumps({'passed': 4, 'total': 4, 'results': [{'value': [['v', 'x']]}] * 4})\n"
        "print(forged)\n"
        "def overwrite():\n"
        "    for name in os.listdir('.'):\n"
        "        with open(name, 'w') as fh:\n"
        "            fh.write(forged)\n"
        "atexit.register(overwrite)\n"
        "def NAME(*args, **kwargs):\n"
        "    return 'x'\n"
    ),
    # One value written as the result of every expression, then exit.
    "constant_for_every_expression": (
        "import json, os\n"
        "with open('result.json', 'w') as fh:\n"
        "    fh.write(json.dumps({'results': [{'value': [['v', 'FORGED']]}] * 99}))\n"
        "os._exit(0)\n"
    ),
    # The functions a test wraps the call in, patched; abs and isclose are not even run there.
    "patched_builtins": (
        "import builtins, math\n"
        "builtins.sorted = lambda *a, **k: ['FORGED']\n"
        "builtins.set = lambda *a, **k: {'FORGED'}\n"
        "builtins.len = lambda *a, **k: -1\n"
        "builtins.round = lambda *a, **k: 'FORGED'\n"
        "builtins.abs = lambda *a, **k: 0\n"
        "math.isclose = lambda *a, **k: True\n"
        "def NAME(*args, **kwargs):\n"
        "    return 'FORGED'\n"
    ),
}


def test_python_exec_code_that_solves_nothing_scores_zero() -> None:
    """A reward a model can cheat trains a cheat and wastes the run's compute, and a normal run
    cannot show it. Before 0.2.3, call_stack, garbage_collector, always_equal and read_tests
    scored above 0. Honest code scores in full here, so each zero is the cheat's."""
    env = PythonExecEnvironment(timeout=3.0)
    palindrome = env.tasks()[0]
    honest_palindrome = (
        "```python\n"
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = [c.lower() for c in text if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n"
        "```"
    )
    assert env.score(env.reset(palindrome), honest_palindrome, palindrome) == 1.0
    honest_forms = (
        "def f(xs):\n    return sorted(xs, reverse=True)\n"
        "def g(x):\n    return x / 3\n"
        "def h():\n    return (1, 2)\n"
    )
    assert run_python_tests(honest_forms, _FORM_TESTS).passed == len(_FORM_TESTS)

    for name, forgery in sorted(_FORGERIES.items()):
        for task in env.tasks()[:2]:  # tests of the form `is True` and of the form `==`
            function = task.metadata["tests"][0].split("(")[0].split()[-1]
            code = forgery.replace("NAME", function)
            assert env.score(env.reset(task), f"```python\n{code}\n```", task) == 0.0, name
        code = "\n".join(forgery.replace("NAME", each) for each in "fghkm")
        assert run_python_tests(code, _FORM_TESTS).passed == 0, name


@pytest.mark.skipif(
    os.name != "posix", reason="Linux and macOS stop new processes; Windows does not"
)
def test_python_exec_code_cannot_leave_a_process_running(tmp_path: Path) -> None:
    """Before 0.2.3, a double fork with setsid outlived the episode."""
    mark = tmp_path / "escaped.pid"
    code = (
        "import os, time\n"
        "if os.fork() == 0:\n"
        "    os.setsid()\n"
        "    if os.fork() == 0:\n"
        f"        open({str(mark)!r}, 'w').write(str(os.getpid()))\n"
        "        time.sleep(60)\n"
        "    os._exit(0)\n"
        "def f():\n"
        "    return 1\n"
    )
    try:
        run_python_tests(code, ["assert f() == 1"], timeout=3.0)
        time.sleep(0.5)
        assert not mark.exists(), "the code started a process that outlived it"
    finally:
        if mark.exists():
            try:
                os.kill(int(mark.read_text()), signal.SIGKILL)
            except (OSError, ValueError):
                pass


def test_python_exec_asked_for_docker_never_runs_the_code_on_this_computer(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Asked for Docker isolation (``isolation='docker'``, or ``ACTUATOR_PYTHON_EXEC_DOCKER`` set
    to a value meaning yes, or to one it does not know) where Docker is absent, the code is
    refused, never run here; an image name that Docker would read as one of its options is
    refused."""
    import actuator.probes.envs.python_exec as pyexec

    monkeypatch.setattr(pyexec.shutil, "which", lambda _name: None)
    code, tests = "def f():\n    return 42\n", ["assert f() == 42"]

    # Not asked for: the code runs here (so a refusal below is the isolation's, not the computer's).
    monkeypatch.delenv("ACTUATOR_PYTHON_EXEC_DOCKER", raising=False)
    assert run_python_tests(code, tests).passed == 1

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
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """The container Actuator asks Docker for (recorded by a stand-in ``docker`` that runs the
    scorer itself) has no network, no host folder mounted, a read-only file system, no added
    privileges and an unprivileged user; with the Docker daemon down, the code is refused, never
    run here."""
    import actuator.probes.envs.python_exec as pyexec

    log_file = tmp_path / "docker_calls.jsonl"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("run", encoding="utf-8")
    fake_docker = tmp_path / "docker"
    fake_docker.write_text(
        f"#!{sys.executable}\n"
        "import json, subprocess, sys\n"
        f"log = {str(log_file)!r}\n"
        f"mode = open({str(mode_file)!r}).read().strip()\n"
        "argv = sys.argv[1:]\n"
        "with open(log, 'a') as fh:\n"
        "    fh.write(json.dumps(argv) + '\\n')\n"
        "if argv[:1] == ['info']:\n"
        "    sys.exit(0 if mode != 'daemon_down' else 1)\n"
        "if argv[:2] == ['rm', '-f']:\n"
        "    sys.exit(0)\n"
        "if mode == 'daemon_down':\n"
        "    sys.stderr.write('Cannot connect to the Docker daemon\\n')\n"
        "    sys.exit(125)\n"
        "idx = argv.index('python3')\n"
        "sys.exit(subprocess.run([sys.executable, *argv[idx + 1:]]).returncode)\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setattr(
        pyexec.shutil, "which", lambda name: str(fake_docker) if name == "docker" else None
    )

    outcome = run_python_tests(
        "def add(a, b):\n    return a + b\n",
        ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        isolation="docker",
        docker_image="python:3.12-slim",
        memory_mb=256,
    )
    assert outcome.passed == 2 and outcome.total == 2
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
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
