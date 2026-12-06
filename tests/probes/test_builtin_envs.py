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


def test_registry_lists_and_loads_all_six_builtin_environments() -> None:
    expected = {
        "math-verify",
        "python-exec",
        "json-schema",
        "tool-call",
        "sql-exec",
        "format-follow",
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
