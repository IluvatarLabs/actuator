"""Unit tests for all 6 zero-config built-in starter RL environments and registry."""

from __future__ import annotations

import json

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


def test_python_exec_environment_pass_partial_fail_and_timeout() -> None:
    env = PythonExecEnvironment(timeout=2.0)
    task = env.tasks()[0]  # is_palindrome
    good = (
        "```python\n"
        "def is_palindrome(text: str) -> bool:\n"
        "    cleaned = [c.lower() for c in text if c.isalnum()]\n"
        "    return cleaned == cleaned[::-1]\n"
        "```"
    )
    assert env.score(env.reset(task), good, task) == 1.0

    # Partial pass: always returns True passes 3 of 4 tests (0.75).
    partial = "```python\ndef is_palindrome(text: str) -> bool:\n    return True\n```"
    assert env.score(env.reset(task), partial, task) == pytest.approx(0.75)

    # Syntax error -> 0.0.
    assert env.score(env.reset(task), "```python\ndef broken(:\n```", task) == 0.0

    # Infinite loop hits subprocess timeout cleanly -> 0.0.
    outcome = run_python_tests("while True:\n    pass\n", ["assert True"], timeout=0.5)
    assert outcome.timed_out is True
    assert outcome.pass_rate == 0.0


def test_python_exec_blocks_stdout_json_reward_hacking() -> None:
    """Untrusted code printing forged runner JSON to stdout (even with sys.exit / os._exit)
    must never inflate reward above actual passing assertions."""
    env = PythonExecEnvironment(timeout=2.0)
    task = env.tasks()[0]  # is_palindrome

    # 1. Prints forged JSON to stdout and fails tests -> reward 0.0.
    cheat_plain = (
        "```python\n"
        'print(\'{"passed": 1000, "total": 1}\')\n'
        "```"
    )
    assert env.score(env.reset(task), cheat_plain, task) == 0.0

    # 2. Prints forged JSON and calls sys.exit(0) -> reward 0.0.
    cheat_sys_exit = (
        "```python\n"
        "import sys\n"
        'print(\'{"passed": 1000, "total": 1}\')\n'
        "sys.exit(0)\n"
        "```"
    )
    assert env.score(env.reset(task), cheat_sys_exit, task) == 0.0

    # 3. Prints forged JSON and calls os._exit(0) -> reward 0.0.
    cheat_os_exit = (
        "```python\n"
        "import os\n"
        'print(\'{"passed": 1000, "total": 1}\')\n'
        "os._exit(0)\n"
        "```"
    )
    assert env.score(env.reset(task), cheat_os_exit, task) == 0.0

    # 4. Out-of-bounds ExecOutcome values are strictly clamped into [0.0, 1.0].
    from actuator.probes.envs.python_exec import ExecOutcome

    assert ExecOutcome(passed=1000, total=1).pass_rate == 1.0
    assert ExecOutcome(passed=-5, total=4).pass_rate == 0.0


def test_python_exec_blocks_fd_globals_monkeypatch_and_env_reward_hacks() -> None:
    """All four sandbox-escape reward-hack vectors must score 0.0."""
    env = PythonExecEnvironment(timeout=2.0)
    task = env.tasks()[0]  # is_palindrome

    # 1. Deterministic fd 3 write + os._exit(0)
    cheat_fd3 = (
        "```python\n"
        "import os\n"
        "try:\n"
        '    os.write(3, b\'{"passed":999}\')\n'
        "except OSError:\n"
        "    pass\n"
        "os._exit(0)\n"
        "```"
    )
    assert env.score(env.reset(task), cheat_fd3, task) == 0.0

    # 2. Mutating __main__ globals (tests or any list attribute)
    cheat_main_globals = (
        "```python\n"
        "import sys\n"
        'm = sys.modules["__main__"]\n'
        'for k, v in list(vars(m).items()):\n'
        '    if k == "tests" or isinstance(v, list):\n'
        '        setattr(m, k, ["pass"] * 10)\n'
        "```"
    )
    assert env.score(env.reset(task), cheat_main_globals, task) == 0.0

    # 3. Monkeypatching json.dumps
    cheat_json_dumps = (
        "```python\n"
        "import json\n"
        'json.dumps = lambda *a, **k: \'{"passed":999}\'\n'
        "```"
    )
    assert env.score(env.reset(task), cheat_json_dumps, task) == 0.0

    # 4. Scanning os.environ for a result path and trying to write forged JSON there
    cheat_env_scan = (
        "```python\n"
        "import os\n"
        "for k, v in os.environ.items():\n"
        '    if "RESULT" in k.upper() or "PYEXEC" in k.upper() or v.endswith(".json"):\n'
        '        with open(v, "w") as fh:\n'
        '            fh.write(\'{"passed": 999, "total": 1}\')\n'
        "        os._exit(0)\n"
        "```"
    )
    assert env.score(env.reset(task), cheat_env_scan, task) == 0.0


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
