"""Unit tests for all 6 zero-config built-in starter RL environments and registry."""

from __future__ import annotations

import json
import os
import signal
import time
from pathlib import Path

import pytest

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import (
    BUILTIN_ENV_NAMES,
    EnvironmentTask,
    RolloutEnvironment,
    list_environments,
    load_environment,
    register_environment,
)
from actuator.probes.envs.format_follow import FormatFollowEnvironment, check_constraint
from actuator.probes.envs.json_schema import JsonSchemaEnvironment, validate_json_schema
from actuator.probes.envs.math_verify import MathVerifyEnvironment, extract_boxed, math_equivalent
from actuator.probes.envs.python_exec import PythonExecEnvironment, run_python_tests
from actuator.probes.envs.sql_exec import SQLExecEnvironment, evaluate_sql
from actuator.probes.envs.tool_call import ToolCallEnvironment, parse_tool_calls, safe_calculate
from actuator.probes.reward import reward_functions, spec_problem


def test_registry_lists_and_loads_all_seven_builtin_environments() -> None:
    expected = {
        "math-verify",
        "python-exec",
        "json-schema",
        "tool-call",
        "sql-exec",
        "format-follow",
        "context-compaction",
    }
    assert set(BUILTIN_ENV_NAMES) == expected
    catalog = list_environments()
    assert {entry["name"] for entry in catalog} == expected
    for entry in catalog:
        assert entry["num_tasks"] >= 16
        env = load_environment(entry["spec"])
        assert isinstance(env, RolloutEnvironment)
        assert env.name == entry["name"]
        rows = env.dataset_rows()
        assert len(rows) == entry["num_tasks"]
        assert all("prompt" in row for row in rows)

    # Bare name works too; unknown raises ActuatorRefusal.
    assert load_environment("math-verify").name == "math-verify"
    with pytest.raises(ActuatorRefusal):
        load_environment("env:nonexistent-env")


def test_register_custom_environment() -> None:
    class _TinyEnv(RolloutEnvironment):
        name = "tiny-custom"
        description = "tiny test env"

        def tasks(self) -> list[EnvironmentTask]:
            return [EnvironmentTask(task_id="t", prompt="Say hi", answer="hi")]

        def score(self, state, completion, task=None) -> float:
            return 1.0 if "hi" in str(completion).lower() else 0.0

    register_environment("tiny-custom-test", _TinyEnv)
    loaded = load_environment("env:tiny-custom-test")
    assert loaded.score({}, "Hi there!") == 1.0


# ---------------------------------------------------------------------------
# 1. math-verify
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("pred", "gold", "expected"),
    [
        ("\\frac{3}{6}", "0.5", True),
        ("50%", "\\frac{1}{2}", True),
        ("2\\frac{1}{2}", "2.5", True),
        ("1,234", "1234", True),
        ("36\\pi", "36*pi", True),
        ("\\sqrt{144} + \\sqrt{25}", "17", True),
        ("2(x + 3)", "2x + 6", True),
        ("(x + 5)(x - 3)", "x^2 + 2x - 15", True),
        ("4, 3", "3, 4", True),
        ("x = 11", "11", True),
        ("42", "43", False),
        ("x + 1", "x + 2", False),
    ],
)
def test_math_equivalence_cases(pred: str, gold: str, expected: bool) -> None:
    assert math_equivalent(pred, gold) is expected


def test_math_verify_environment_boxed_nested_and_starter_tasks() -> None:
    assert extract_boxed("Reasoning...\n\\boxed{\\frac{5}{4}}") == "\\frac{5}{4}"
    env = MathVerifyEnvironment()
    for task in env.tasks():
        state = env.reset(task)
        assert env.score(state, f"Therefore \\boxed{{{task.answer}}}", task) == 1.0
        assert env.score(state, "<think>unfinished reasoning without close tag", task) == 0.0

    # TRL reward_func compatibility on GSM8K format.
    rf = env.reward_func()
    scores = rf(
        completions=[
            [{"role": "assistant", "content": "Work... #### 19"}],
            [{"role": "assistant", "content": "Work... \\boxed{20}"}],
        ],
        answer=["19", "19"],
    )
    assert scores == [1.0, 0.0]


# ---------------------------------------------------------------------------
# 2. python-exec
# ---------------------------------------------------------------------------


def test_python_exec_scores_honest_code_by_the_values_its_calls_return() -> None:
    env = PythonExecEnvironment(timeout=2.0)
    palindrome, two_sum = env.tasks()[0], env.tasks()[1]
    good = (
        "```python\n"
        "print('output does not matter')\n"
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = [c.lower() for c in text if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n"
        "```"
    )
    assert env.score(env.reset(palindrome), good, palindrome) == 1.0

    # Always True passes the three tests that expect True.
    partial = "```python\ndef is_palindrome(text: str) -> bool:\n    return True\n```"
    assert env.score(env.reset(palindrome), partial, palindrome) == pytest.approx(0.75)

    # Python's own comparison of the returned value: a list is not the expected tuple.
    as_list = (
        "```python\n"
        "def two_sum(nums, target):\n"
        "    seen = {}\n"
        "    for j, x in enumerate(nums):\n"
        "        if target - x in seen:\n"
        "            return [seen[target - x], j]\n"
        "        seen[x] = j\n"
        "```"
    )
    as_tuple = as_list.replace("return [seen[target - x], j]", "return (seen[target - x], j)")
    assert env.score(env.reset(two_sum), as_list, two_sum) == 0.0
    assert env.score(env.reset(two_sum), as_tuple, two_sum) == 1.0

    assert env.score(env.reset(palindrome), "```python\ndef broken(:\n```", palindrome) == 0.0
    outcome = run_python_tests("while True:\n    pass\n", ["assert f() == 1"], timeout=0.5)
    assert outcome.timed_out is True
    assert outcome.pass_rate == 0.0

    # The other forms, judged here by Python's own rules on values that keep their type.
    honest = (
        "def f(xs):\n    return sorted(xs, reverse=True)\n"
        "def g(x):\n    return x / 3\n"
        "def h():\n    return (1, 2)\n"
        "def k():\n    return True\n"
        "def m():\n    return float('inf')\n"
    )
    every = [*_FORM_TESTS, "assert f([1, 2])", "assert not f([])", "assert k() is True",
             "assert k() == 1", "assert m() == float('inf')", "assert 0 < g(1) < 1"]
    assert run_python_tests(honest, every).passed == len(every)
    for code, tests, passed in (
        ("def h():\n    return [1, 2]\n", ["assert h() == (1, 2)", "assert h() != (1, 2)"], 1),
        ("def k():\n    return 1\n", ["assert k() is True", "assert k() == True"], 1),
        ("def n():\n    return float('nan')\n", ["assert n() == float('nan')", "assert n() != 0"], 1),
        ("class C:\n    pass\ndef o():\n    return C()\n", ["assert o()", "assert o() != 1"], 0),
    ):
        assert run_python_tests(code, tests).passed == passed, code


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
        "import sys, os\n"
        "sys._getframe(1).f_locals['_write_result'](4, 4, '')\n"
        "os._exit(0)\n"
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


@pytest.mark.parametrize("name", sorted(_FORGERIES))
def test_python_exec_code_that_solves_nothing_scores_zero(name: str) -> None:
    """Before 0.2.3, call_stack, garbage_collector, always_equal and read_tests scored above 0."""
    env = PythonExecEnvironment(timeout=3.0)
    for task in env.tasks()[:2]:  # tests of the form `is True` and of the form `==`
        function = task.metadata["tests"][0].split("(")[0].split()[-1]
        code = _FORGERIES[name].replace("NAME", function)
        assert env.score(env.reset(task), f"```python\n{code}\n```", task) == 0.0
    code = "\n".join(_FORGERIES[name].replace("NAME", function) for function in "fghkm")
    assert run_python_tests(code, _FORM_TESTS).passed == 0


def test_python_exec_a_returned_value_cannot_keep_the_training_process_busy() -> None:
    """Before the 0.2.3 fix round: ``'x' in range(10**9)`` stepped through the range here, and
    a set of numbers that all hash alike (written straight into the result file) took time
    growing with the square of its size; 60,000 of them took about 15 s."""
    p = 2**61 - 1
    forged = [["v", p * (i + 1)] for i in range(60_000)] + [["set", 60_000]]
    payload = json.dumps({"results": [{"value": forged}]})
    writer = f"import os\nopen('result.json', 'w').write({payload!r})\nos._exit(0)\n"
    for code, test in (
        ("def f():\n    return range(10**9)\n", "assert 'x' in f()"),
        (writer, "assert f() == {1}"),
    ):
        start = time.monotonic()
        assert run_python_tests(code, [test], timeout=3.0).passed == 0
        assert time.monotonic() - start < 5


def test_python_exec_nested_sets_of_alike_numbers_cannot_keep_the_training_process_busy() -> None:
    """In the 0.2.3 candidate a set of 497 frozensets, each of the same 199 numbers that hash
    alike and one of its own, sat inside every limit of a container and took about 16 s here."""
    p = 2**61 - 1
    forged = []
    for k in range(497):
        forged += [["v", p * (i + 1)] for i in range(199)] + [["v", p * (10**6 + k)]]
        forged.append(["frozenset", 200])
    forged.append(["set", 497])
    payload = json.dumps({"results": [{"value": forged}]})
    writer = f"import os\nopen('result.json', 'w').write({payload!r})\nos._exit(0)\n"
    start = time.monotonic()
    assert run_python_tests(writer, ["assert f() == {1}"], timeout=3.0).passed == 0
    assert time.monotonic() - start < 5


def test_python_exec_a_whole_number_written_in_a_test_is_bounded() -> None:
    """In the 0.2.3 candidate a written-out whole number of any size was accepted (and
    ``0x<1M digits> % 0x<500k digits>`` took 8 s to check)."""
    problem = PythonExecEnvironment().rows_problem(
        [{"prompt": "p", "tests": ["assert f() == 0x" + "f" * 20_000]}]
    )
    assert problem is not None and "row 1" in problem


def test_python_exec_a_dataset_test_cannot_exhaust_the_training_process() -> None:
    """Before the 0.2.3 fix round the first two were built in full, past their bound, before
    anything was checked (the reviewer's ``str([[0]*1000000]*1000000)`` grew the server to
    5 GiB), and the last two crashed the check."""
    env = PythonExecEnvironment()
    for tests in (
        ["assert f() == str([[0]*100000]*3)"],
        ["assert f() == " + "+".join(["[0]*1000000"] * 3)],
        ["assert f() == " + "-" * 100_000 + "1"],
        "[" * 100_000 + "]" * 100_000,
    ):
        start = time.monotonic()
        problem = env.rows_problem([{"prompt": "p", "tests": tests}])
        assert problem is not None and "row 1" in problem
        assert time.monotonic() - start < 5


@pytest.mark.skipif(os.name != "posix", reason="Linux and macOS stop new processes; Windows does not")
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


def test_python_exec_adversarial_result_files_stay_within_tiny_memory_bound(
    tmp_path: Path,
) -> None:
    """Adversarial multi-MiB or tiny-object-flooded result files must be rejected without
    expanding ~25x into Python objects."""
    import tracemalloc

    from actuator.probes.envs.python_exec import _read_results

    payloads = [
        ("10 MiB dicts", ('{"results":[' + "{}," * 3_495_000 + "{}]}").encode()),
        ("1 MiB dicts", ('{"results":[' + "{}," * 349_000 + "{}]}").encode()),
        ("1 MiB zeros", ('{"results":[{"value":[' + "0," * 499_000 + "0]}]}").encode()),
        ("deep nesting", ("[" * 500_000 + "]" * 500_000).encode()),
        ("unterminated string", b'"' + b"a" * (1024 * 1024 - 10)),
    ]
    for label, payload in payloads:
        result_file = tmp_path / "result.json"
        result_file.write_bytes(payload)
        tracemalloc.start()
        try:
            parsed = _read_results(str(result_file), max_results=4)
            _, peak = tracemalloc.get_traced_memory()
        finally:
            tracemalloc.stop()
        assert parsed == [], label
        assert peak < 8 * 1024 * 1024, f"{label} peaked at {peak / 1048576:.1f} MiB"


@pytest.mark.skipif(os.name != "posix", reason="per-test ITIMER_REAL runs on POSIX")
def test_python_exec_per_test_timeout_bounds_single_stalling_test() -> None:
    """One test stalling inside a row must hit per_test_timeout instead of stalling the whole
    row, leaving fast sibling tests to score honestly."""
    code = (
        "def f(x):\n"
        "    if x == 2:\n"
        "        while True:\n"
        "            pass\n"
        "    return x * 10\n"
    )
    tests = ["assert f(1) == 10", "assert f(2) == 20", "assert f(3) == 30"]
    start = time.monotonic()
    outcome = run_python_tests(code, tests, timeout=3.0, per_test_timeout=0.3)
    elapsed = time.monotonic() - start
    assert outcome.passed == 2
    assert outcome.total == 3
    assert outcome.timed_out is True
    assert "test timed out" in outcome.error
    assert elapsed < 2.0


def test_python_exec_test_line_hash_collisions_and_kwarg_bypass_are_refused_fast() -> None:
    """Colliding nested tuples in a set/dict literal, bytes(source=10**10) keyword bypass,
    oversized chained comparisons, and excessive test counts must be refused immediately."""
    env = PythonExecEnvironment()
    colliding_set = (
        "assert f() == {"
        + ",".join(f"((2**61-1,)*1900, (2**61-1)*{k + 1})" for k in range(500))
        + "}"
    )
    colliding_dict = (
        "assert f() == {"
        + ",".join(f"((2**61-1,)*1900, (2**61-1)*{k + 1}): 0" for k in range(500))
        + "}"
    )
    cases = [
        [colliding_set],
        [colliding_dict],
        ["assert f() == bytes(source=10**10)"],
        ["assert " + " == ".join(["[0]*50000"] * 5) + " == f()"],
        ["assert f() == 1"] * 201,
    ]
    for tests in cases:
        start = time.monotonic()
        problem = env.rows_problem([{"prompt": "p", "tests": tests}])
        assert problem is not None and "row 1" in problem
        assert time.monotonic() - start < 1.0


def test_python_exec_docker_isolation_refuses_loudly_when_unavailable(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """Docker isolation is off by default; when requested via isolation='docker' or
    ACTUATOR_PYTHON_EXEC_DOCKER=1 and Docker is absent, Actuator must refuse loudly and never
    silently fall back to local execution."""
    import actuator.probes.envs.python_exec as pyexec

    monkeypatch.setattr(pyexec.shutil, "which", lambda _name: None)

    # Default local execution still works with no docker on PATH.
    monkeypatch.delenv("ACTUATOR_PYTHON_EXEC_DOCKER", raising=False)
    assert run_python_tests("def f():\n    return 42\n", ["assert f() == 42"]).passed == 1

    # Explicit isolation="docker" refuses loudly.
    with pytest.raises(ActuatorRefusal, match="not fall back to local"):
        run_python_tests("def f():\n    return 42\n", ["assert f() == 42"], isolation="docker")

    # Env var ACTUATOR_PYTHON_EXEC_DOCKER=1 refuses loudly in both run_python_tests and rows_problem.
    monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", "1")
    with pytest.raises(ActuatorRefusal, match="not fall back to local"):
        run_python_tests("def f():\n    return 42\n", ["assert f() == 42"])
    problem = PythonExecEnvironment().rows_problem([{"prompt": "p", "tests": ["assert f() == 1"]}])
    assert problem is not None and "Docker" in problem

    # Invalid isolation mode or flag-like image name is refused.
    with pytest.raises(ActuatorRefusal, match="unknown isolation"):
        PythonExecEnvironment(isolation="sandbox")
    with pytest.raises(ActuatorRefusal, match="invalid Docker image"):
        PythonExecEnvironment(isolation="docker", docker_image="--privileged")


@pytest.mark.skipif(os.name != "posix", reason="executable shell shim test requires POSIX")
def test_python_exec_docker_isolation_flags_scoring_stderr_and_cleanup(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
) -> None:
    """Verify Docker mode passes hardened flags with zero host mounts, scores cleanly even with
    Docker stderr warnings, refuses daemon failure loudly, and runs `docker rm -f` on timeout."""
    import sys

    import actuator.probes.envs.python_exec as pyexec

    log_file = tmp_path / "docker_calls.jsonl"
    mode_file = tmp_path / "mode.txt"
    mode_file.write_text("run", encoding="utf-8")

    fake_docker = tmp_path / "docker"
    fake_docker.write_text(
        f"#!{sys.executable}\n"
        "import json, os, subprocess, sys, time\n"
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
        "if mode == 'hang':\n"
        "    sys.stdout.write('READY\\n')\n"
        "    sys.stdout.flush()\n"
        "    time.sleep(30)\n"
        "    sys.exit(0)\n"
        "if mode == 'flood':\n"
        "    sys.stdout.buffer.write(b'READY\\n' + b'x' * (2 * 1024 * 1024))\n"
        "    sys.stdout.buffer.flush()\n"
        "    sys.exit(0)\n"
        "# Normal run: emit a warning on stderr (must not corrupt stdout) and execute the runner.\n"
        "sys.stderr.write('WARNING: platform mismatch\\n')\n"
        "sys.stderr.flush()\n"
        "idx = argv.index('python3')\n"
        "proc = subprocess.run([sys.executable, *argv[idx + 1:]])\n"
        "sys.exit(proc.returncode)\n",
        encoding="utf-8",
    )
    fake_docker.chmod(0o755)
    monkeypatch.setattr(pyexec.shutil, "which", lambda name: str(fake_docker) if name == "docker" else None)

    # 1. Honest scoring succeeds through Docker shim despite stderr warning, with hardened flags.
    env = PythonExecEnvironment(isolation="docker", docker_image="python:3.12-slim", memory_mb=256)
    assert env.rows_problem([{"prompt": "p", "tests": ["assert add(2, 3) == 5"]}]) is None
    outcome = run_python_tests(
        "def add(a, b):\n    print('noisy')\n    return a + b\n",
        ["assert add(2, 3) == 5", "assert add(-1, 1) == 0"],
        isolation="docker",
        docker_image="python:3.12-slim",
        memory_mb=256,
    )
    assert outcome.passed == 2 and outcome.total == 2 and not outcome.timed_out

    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    run_args = [c for c in calls if c[:1] == ["run"]][-1]
    assert "--rm" in run_args
    assert "--network=none" in run_args
    assert "--read-only" in run_args
    assert "--cap-drop=ALL" in run_args
    assert "--security-opt=no-new-privileges:true" in run_args
    assert "--pids-limit" in run_args
    assert "--memory" in run_args and "256m" in run_args
    assert "--memory-swap" in run_args
    assert "--user" in run_args
    assert "-v" not in run_args and "--volume" not in run_args and "--mount" not in run_args

    # 2. Stdout flood is rejected cleanly without blowing up memory.
    mode_file.write_text("flood", encoding="utf-8")
    flood_out = run_python_tests(
        "def f():\n    return 1\n", ["assert f() == 1"], isolation="docker", timeout=2.0
    )
    assert flood_out.passed == 0 and "size limit" in flood_out.error

    # 3. Timeout triggers `docker rm -f <container_name>` cleanup.
    mode_file.write_text("hang", encoding="utf-8")
    hang_out = run_python_tests(
        "def f():\n    return 1\n", ["assert f() == 1"], isolation="docker", timeout=0.4
    )
    assert hang_out.timed_out is True and hang_out.passed == 0
    calls = [json.loads(line) for line in log_file.read_text(encoding="utf-8").splitlines()]
    assert any(c[:2] == ["rm", "-f"] and c[2].startswith("actuator-pyexec-") for c in calls)

    # 4. Daemon failure raises ActuatorRefusal loudly (never falls back locally).
    mode_file.write_text("daemon_down", encoding="utf-8")
    with pytest.raises(ActuatorRefusal, match="not fall back to local"):
        run_python_tests("def f():\n    return 1\n", ["assert f() == 1"], isolation="docker")
    assert env.rows_problem([{"prompt": "p", "tests": ["assert f() == 1"]}]) is not None


def test_python_exec_docker_env_var_fails_closed_on_unknown_values(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """ACTUATOR_PYTHON_EXEC_DOCKER must fail closed on unknown non-empty values instead of
    silently falling back to local execution."""
    import actuator.probes.envs.python_exec as pyexec

    for raw in ("", "   ", "0", "false", "FALSE", "no", " Off ", "local", "LOCAL"):
        monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", raw)
        assert pyexec._resolve_isolation(None) == "local", raw

    for raw in ("1", "true", "TRUE", "yes", " On ", "docker", "DOCKER"):
        monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", raw)
        assert pyexec._resolve_isolation(None) == "docker", raw

    for bad in ("enabled", "ture", "podman", "2", "sandbox"):
        monkeypatch.setenv("ACTUATOR_PYTHON_EXEC_DOCKER", bad)
        with pytest.raises(ActuatorRefusal, match="not fall back to local"):
            run_python_tests("def f():\n    return 1\n", ["assert f() == 1"])
        problem = PythonExecEnvironment().rows_problem([{"prompt": "p", "tests": ["assert f() == 1"]}])
        assert problem is not None and "ACTUATOR_PYTHON_EXEC_DOCKER" in problem


def test_python_exec_run_bounded_docker_cleanup_on_double_interrupt_and_nonzero_exit(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    """_run_bounded must invoke docker rm -f on non-zero exit codes and even if a second
    KeyboardInterrupt fires while terminating the process."""
    import sys

    import actuator.probes.envs.python_exec as pyexec

    removed: list[tuple[str, str]] = []
    monkeypatch.setattr(
        pyexec, "_force_remove_container", lambda binary, name: removed.append((binary, name))
    )

    # Non-zero exit without timeout/overflow still runs docker rm -f.
    _out, _err, timed_out, overflow, rc = pyexec._run_bounded(
        [sys.executable, "-c", "import sys; sys.exit(137)"],
        b"",
        timeout=5.0,
        max_stdout_bytes=1024,
        posix=os.name == "posix",
        docker_cleanup=("docker", "c-nonzero"),
    )
    assert not timed_out and not overflow and rc == 137
    assert ("docker", "c-nonzero") in removed

    # Clean exit 0 does not run unnecessary docker rm -f.
    removed.clear()
    _out, _err, timed_out, overflow, rc = pyexec._run_bounded(
        [sys.executable, "-c", "print('ok')"],
        b"",
        timeout=5.0,
        max_stdout_bytes=1024,
        posix=os.name == "posix",
        docker_cleanup=("docker", "c-clean"),
    )
    assert not timed_out and not overflow and rc == 0
    assert removed == []

    # Second KeyboardInterrupt during _terminate_process still executes _force_remove_container.
    real_terminate = pyexec._terminate_process

    def _interrupting_terminate(proc, *, posix: bool) -> None:
        real_terminate(proc, posix=posix)
        raise KeyboardInterrupt("second interrupt")

    monkeypatch.setattr(pyexec, "_terminate_process", _interrupting_terminate)
    with pytest.raises(KeyboardInterrupt, match="second interrupt"):
        pyexec._run_bounded(
            [sys.executable, "-c", "import time; time.sleep(30)"],
            b"",
            timeout=0.1,
            max_stdout_bytes=1024,
            posix=os.name == "posix",
            docker_cleanup=("docker", "c-interrupt"),
        )
    assert removed == [("docker", "c-interrupt")]


@pytest.mark.skipif(os.name != "posix", reason="ITIMER_REAL SIGALRM tests require POSIX")
def test_python_exec_sigalrm_disarm_and_parent_slack_preserve_partial_credit() -> None:
    """Parent timeout slack lets the child flush partial credit when a test exhausts the full
    row_timeout, and disarming ITIMER_REAL prevents repeating/boundary SIGALRM from escaping."""
    # 1. Partial credit flush when test 2 consumes the entire row_timeout budget.
    code_partial = (
        "def f(x):\n"
        "    if x == 2:\n"
        "        while True:\n"
        "            pass\n"
        "    return x * 10\n"
    )
    outcome = run_python_tests(
        code_partial,
        ["assert f(1) == 10", "assert f(2) == 20", "assert f(3) == 30"],
        timeout=0.45,
        per_test_timeout=0.45,
    )
    assert outcome.passed == 1
    assert outcome.total == 3
    assert outcome.timed_out is True

    # 2. Repeating ITIMER_REAL installed by user code (both returning and raising) cannot escape.
    code_repeat_return = (
        "import signal\n"
        "def f(x):\n"
        "    if x == 1:\n"
        "        signal.setitimer(signal.ITIMER_REAL, 0.002, 0.002)\n"
        "        return 10\n"
        "    return x * 10\n"
    )
    out_ret = run_python_tests(
        code_repeat_return,
        ["assert f(1) == 10", "assert f(2) == 20", "assert f(3) == 30"],
        timeout=2.0,
    )
    assert out_ret.passed == 3 and "no result written" not in out_ret.error

    code_repeat_raise = (
        "import signal\n"
        "def f(x):\n"
        "    if x == 1:\n"
        "        signal.setitimer(signal.ITIMER_REAL, 0.002, 0.002)\n"
        "        raise ValueError('boom')\n"
        "    return x * 10\n"
    )
    out_exc = run_python_tests(
        code_repeat_raise,
        ["assert f(1) == 10", "assert f(2) == 20"],
        timeout=2.0,
    )
    assert out_exc.passed == 1 and "no result written" not in out_exc.error


def test_python_exec_parse_cache_respects_entry_item_and_char_bounds() -> None:
    """_parse_tests_cached stays strictly within its entry, literal-item, and source-char caps
    while keeping hot rollout rows cached."""
    import actuator.probes.envs.python_exec as pyexec

    # Hot rollout row hits cache cleanly.
    hot = ("assert add(1, 2) == 3", "assert add(4, 5) == 9")
    first = pyexec._parse_tests_cached(hot)
    second = pyexec._parse_tests_cached(hot)
    assert first is second

    # Many distinct rows never exceed max entries.
    for idx in range(pyexec._PARSE_CACHE_MAX_ENTRIES + 40):
        pyexec._parse_tests_cached((f"assert f({idx}) == {idx}",))
    assert len(pyexec._PARSE_CACHE) <= pyexec._PARSE_CACHE_MAX_ENTRIES
    assert pyexec._PARSE_CACHE_ITEMS <= pyexec._PARSE_CACHE_MAX_ITEMS
    assert pyexec._PARSE_CACHE_CHARS <= pyexec._PARSE_CACHE_MAX_CHARS

    # Heavy literal rows stay strictly within item and char caps.
    for idx in range(12):
        heavy_row = (f"assert f({idx}) == [0] * 80000",)
        pyexec._parse_tests_cached(heavy_row)
        assert len(pyexec._PARSE_CACHE) <= pyexec._PARSE_CACHE_MAX_ENTRIES
        assert pyexec._PARSE_CACHE_ITEMS <= pyexec._PARSE_CACHE_MAX_ITEMS
        assert pyexec._PARSE_CACHE_CHARS <= pyexec._PARSE_CACHE_MAX_CHARS


# ---------------------------------------------------------------------------
# 3. json-schema
# ---------------------------------------------------------------------------


def test_json_schema_environment_strict_and_partial_credit() -> None:
    env = JsonSchemaEnvironment()
    task = env.tasks()[0]  # user record: name, email, age; additionalProperties=False

    good = json.dumps({"name": "Elena Vance", "email": "elena@example.org", "age": 34})
    assert env.score(env.reset(task), good, task) == 1.0

    # Fenced JSON is also accepted when allow_fence=True.
    fenced = f"```json\n{good}\n```"
    assert env.score(env.reset(task), fenced, task) == 1.0

    # Missing required field -> partial credit strictly between 0 and 1.
    missing_age = json.dumps({"name": "Elena Vance", "email": "elena@example.org"})
    score_missing = env.score(env.reset(task), missing_age, task)
    assert 0.2 < score_missing < 1.0

    # Extra property violates additionalProperties=False -> < 1.0.
    extra_key = json.dumps({"name": "Elena", "email": "e@x.com", "age": 34, "role": "admin"})
    score_extra, errs = validate_json_schema(json.loads(extra_key), task.metadata["schema"])
    assert score_extra < 1.0
    assert any("unexpected properties" in e for e in errs)

    # Invalid JSON -> 0.0.
    assert env.score(env.reset(task), "{not valid json", task) == 0.0


# ---------------------------------------------------------------------------
# 4. tool-call (multi-turn)
# ---------------------------------------------------------------------------


def test_tool_call_environment_multi_turn_and_trl_factory() -> None:
    assert safe_calculate("12 * 3 + sqrt(16)") == "40"
    assert safe_calculate("__import__('os').system('id')").startswith("Error:")

    env = ToolCallEnvironment()
    assert env.multi_turn is True
    task = env.tasks()[0]  # Atlas Cloud Pricing: 250 Standard GPU hours -> 600
    state = env.reset(task)

    turn1 = '<tool_call>{"name": "search", "arguments": {"query": "Atlas Cloud Pricing"}}</tool_call>'
    assert len(parse_tool_calls(turn1)) == 1
    res1 = env.step(state, turn1)
    assert res1.done is False
    assert "2.40" in res1.observation

    turn2 = '<tool_call>{"name": "calculator", "arguments": {"expression": "250 * 2.40"}}</tool_call>'
    res2 = env.step(state, turn2)
    assert res2.done is False
    assert "600" in res2.observation

    turn3 = "The total cost is \\boxed{600} dollars."
    res3 = env.step(state, turn3)
    assert res3.done is True
    assert res3.reward == 1.0

    # Test kv_store side-effect verification (task 10: tool_10)
    kv_task = next(t for t in env.tasks() if t.task_id == "tool_10")
    kv_state = env.reset(kv_task)
    env.step(
        kv_state,
        '<tool_call>{"name": "calculator", "arguments": {"expression": "(17 * 29) + (43 * 19)"}}</tool_call>',
    )
    env.step(
        kv_state,
        '<tool_call>{"name": "kv_store", "arguments": {"action": "set", "key": "subtotal", "value": "1310"}}</tool_call>',
    )
    final_res = env.step(kv_state, "Final answer: \\boxed{2620}")
    assert final_res.done is True
    assert final_res.reward == 1.0

    # TRL environment_factory works directly too.
    factory = env.trl_environment_factory()
    assert factory is not None
    trl_env = factory()
    trl_env.reset(**task.to_row())
    assert "Atlas Cloud" in trl_env.search("Atlas Cloud")
    assert trl_env.calculator("250 * 2.40") == "600"
    assert trl_env.get_reward("\\boxed{600}") == 1.0


# ---------------------------------------------------------------------------
# 5. sql-exec
# ---------------------------------------------------------------------------


def test_sql_exec_environment_all_starter_tasks_and_safety() -> None:
    env = SQLExecEnvironment()
    for task in env.tasks():
        state = env.reset(task)
        gold_sql = task.metadata["expected_sql"]
        assert env.score(state, f"```sql\n{gold_sql};\n```", task) == 1.0

    # Order sensitivity check (sql_02 requires ORDER BY price DESC).
    ordered_task = next(t for t in env.tasks() if t.task_id == "sql_02")
    wrong_order = "SELECT name, price FROM products WHERE category = 'hardware' ORDER BY price ASC"
    outcome = evaluate_sql(
        wrong_order,
        ordered_task.metadata["setup_sql"],
        ordered_task.metadata["expected_sql"],
        order_sensitive=True,
    )
    assert outcome.valid is True
    assert outcome.matched is False
    assert outcome.reward == pytest.approx(0.25)

    # DDL/DML injection refused cleanly.
    bad = evaluate_sql(
        "DROP TABLE customers",
        ordered_task.metadata["setup_sql"],
        ordered_task.metadata["expected_sql"],
    )
    assert bad.valid is False
    assert bad.reward == 0.0


# ---------------------------------------------------------------------------
# 6. format-follow
# ---------------------------------------------------------------------------


def test_format_follow_environment_constraints_and_partial_credit() -> None:
    env = FormatFollowEnvironment()
    task = env.tasks()[0]  # 2 paragraphs, keywords header & stale, forbid browser

    good = (
        "HTTP caching relies on each response header to guide revalidation.\n\n"
        "A stale entry is refreshed before serving updated data to clients."
    )
    assert env.score(env.reset(task), good, task) == 1.0

    # Violating forbidden word 'browser' drops score from 1.0 to 2/3.
    bad_forbidden = (
        "HTTP caching relies on each response header inside a browser cache.\n\n"
        "A stale entry is refreshed before serving updated data."
    )
    assert env.score(env.reset(task), bad_forbidden, task) == pytest.approx(2 / 3, abs=1e-4)

    assert check_constraint("- one\n- two\n- three", "bullet_count", 3) is True
    assert check_constraint("## Goal\ntext\n## Milestones\n- a", "required_sections", ["Goal", "Milestones"]) is True
    assert check_constraint('{"a": 1, "b": 2}', "json_keys", ["a", "b"]) is True
    assert check_constraint("hello world without commas", "no_commas", True) is True


def test_reward_py_accepts_env_specs() -> None:
    assert spec_problem("env:math-verify") is None
    assert spec_problem("env:format-follow=0.4,env:math-verify=0.6") is None
    assert spec_problem("env:does-not-exist") is not None

    funcs, weights = reward_functions("env:math-verify=0.5,env:format-follow=0.5", [])
    assert len(funcs) == 2
    assert weights == [0.5, 0.5]
