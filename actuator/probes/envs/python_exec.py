"""Built-in ``python-exec`` RL environment: sandboxed Python execution + unit-test pass rate.

Runs extracted Python code against per-task assertion unit tests in an isolated subprocess
with strict timeout, stripped environment variables, and POSIX resource caps. Reward is
the fraction of passing unit tests in ``[0.0, 1.0]``.
"""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
)

__all__ = [
    "ExecOutcome",
    "PythonExecEnvironment",
    "extract_python_code",
    "run_python_tests",
]

_RUNNER_SCRIPT = """
import json
import sys
import traceback

code_path, tests_path = sys.argv[1], sys.argv[2]
with open(code_path, "r", encoding="utf-8") as fh:
    source = fh.read()
with open(tests_path, "r", encoding="utf-8") as fh:
    tests = json.load(fh)

namespace = {}
try:
    exec(compile(source, "<solution>", "exec"), namespace)
except Exception as exc:
    print(json.dumps({"passed": 0, "total": len(tests), "error": f"{type(exc).__name__}: {exc}"}))
    sys.exit(0)

passed = 0
errors = []
for idx, test_stmt in enumerate(tests):
    try:
        exec(compile(test_stmt, f"<test_{idx}>", "exec"), namespace)
        passed += 1
    except Exception as exc:
        errors.append(f"test {idx}: {type(exc).__name__}: {exc}")

print(json.dumps({"passed": passed, "total": len(tests), "error": "; ".join(errors[:3])}))
""".strip()


@dataclass(frozen=True)
class ExecOutcome:
    """Result of executing a candidate Python solution against its unit tests."""

    passed: int
    total: int
    timed_out: bool = False
    error: str = ""

    @property
    def pass_rate(self) -> float:
        return (self.passed / self.total) if self.total > 0 else 0.0


def extract_python_code(completion: str) -> str | None:
    """Extract Python code from a completion (preferring ``python`` fenced blocks)."""
    cleaned = strip_think_block(completion)
    if cleaned is None or not cleaned:
        return None
    fenced = extract_fenced_block(cleaned, languages=("python", "py"))
    if fenced is not None:
        return fenced
    any_fenced = extract_fenced_block(cleaned)
    if any_fenced is not None:
        return any_fenced
    return cleaned


def _make_preexec(memory_mb: int, cpu_seconds: int) -> Any:
    if os.name != "posix":
        return None

    def _limit() -> None:
        import resource

        cpu = max(1, int(cpu_seconds))
        try:
            resource.setrlimit(resource.RLIMIT_CPU, (cpu, cpu))
        except (OSError, ValueError):
            pass
        # RLIMIT_AS can fail to launch Python on macOS due to shared dyld cache mapping;
        # enforce strictly on Linux where virtual address space limits are predictable.
        if sys.platform.startswith("linux") and memory_mb > 0:
            limit_bytes = int(memory_mb) * 1024 * 1024
            try:
                resource.setrlimit(resource.RLIMIT_AS, (limit_bytes, limit_bytes))
            except (OSError, ValueError):
                pass
        try:
            resource.setrlimit(resource.RLIMIT_FSIZE, (10 * 1024 * 1024, 10 * 1024 * 1024))
        except (OSError, ValueError):
            pass

    return _limit


def run_python_tests(
    code: str,
    tests: Sequence[str],
    *,
    timeout: float = 3.0,
    memory_mb: int = 512,
) -> ExecOutcome:
    """Run ``code`` against ``tests`` in an isolated temporary subprocess."""
    test_list = list(tests)
    if not test_list:
        return ExecOutcome(passed=0, total=0, error="no tests provided")
    if not code or not code.strip():
        return ExecOutcome(passed=0, total=len(test_list), error="empty code")

    with tempfile.TemporaryDirectory(prefix="actuator-pyexec-") as tmpdir:
        runner_path = os.path.join(tmpdir, "runner.py")
        code_path = os.path.join(tmpdir, "solution.py")
        tests_path = os.path.join(tmpdir, "tests.json")
        with open(runner_path, "w", encoding="utf-8") as fh:
            fh.write(_RUNNER_SCRIPT)
        with open(code_path, "w", encoding="utf-8") as fh:
            fh.write(code)
        with open(tests_path, "w", encoding="utf-8") as fh:
            json.dump(test_list, fh)

        clean_env = {
            "PATH": os.environ.get("PATH", ""),
            "PYTHONNOUSERSITE": "1",
            "PYTHONDONTWRITEBYTECODE": "1",
        }
        try:
            proc = subprocess.run(
                [sys.executable, "-I", runner_path, code_path, tests_path],
                cwd=tmpdir,
                env=clean_env,
                capture_output=True,
                text=True,
                timeout=timeout,
                preexec_fn=_make_preexec(memory_mb, max(1, int(timeout) + 1)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return ExecOutcome(
                passed=0, total=len(test_list), timed_out=True, error="execution timed out"
            )
        except OSError as exc:
            return ExecOutcome(passed=0, total=len(test_list), error=f"launch failed: {exc}")

        stdout = (proc.stdout or "").strip()
        if not stdout:
            err = (proc.stderr or "").strip().splitlines()[-1:] or ["no output"]
            return ExecOutcome(passed=0, total=len(test_list), error=err[0])
        last_line = stdout.splitlines()[-1]
        try:
            payload = json.loads(last_line)
        except ValueError:
            return ExecOutcome(passed=0, total=len(test_list), error="unparseable test output")
        return ExecOutcome(
            passed=int(payload.get("passed", 0)),
            total=int(payload.get("total", len(test_list))),
            error=str(payload.get("error", "")),
        )


_SYSTEM_PROMPT = (
    "Write clean, self-contained Python 3 code solving the task. "
    "Return your solution inside a ```python ... ``` code block."
)

_STARTER_CODING_TASKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    (
        "py_01",
        "Write a function `is_palindrome(text: str) -> bool` that returns True if `text` reads the same forwards and backwards after ignoring case and non-alphanumeric characters.",
        (
            "assert is_palindrome('A man, a plan, a canal: Panama') is True",
            "assert is_palindrome('race a car') is False",
            "assert is_palindrome('') is True",
            "assert is_palindrome('No lemon, no melon!') is True",
        ),
    ),
    (
        "py_02",
        "Write a function `two_sum(nums: list[int], target: int) -> tuple[int, int]` that returns the pair of distinct indices `(i, j)` with `i < j` such that `nums[i] + nums[j] == target`.",
        (
            "assert two_sum([2, 7, 11, 15], 9) == (0, 1)",
            "assert two_sum([3, 2, 4], 6) == (1, 2)",
            "assert two_sum([3, 3], 6) == (0, 1)",
            "assert two_sum([-1, -2, -3, -4, -5], -8) == (2, 4)",
        ),
    ),
    (
        "py_03",
        "Write a function `flatten(items: list) -> list` that recursively flattens arbitrarily nested lists into a single flat list while preserving order.",
        (
            "assert flatten([1, [2, [3, 4], 5], 6]) == [1, 2, 3, 4, 5, 6]",
            "assert flatten([]) == []",
            "assert flatten([[[[]]]]) == []",
            "assert flatten(['a', ['b', ['c']]]) == ['a', 'b', 'c']",
        ),
    ),
    (
        "py_04",
        "Write a function `run_length_encode(s: str) -> list[tuple[str, int]]` that encodes consecutive identical characters into `(char, count)` tuples.",
        (
            "assert run_length_encode('aaabbc') == [('a', 3), ('b', 2), ('c', 1)]",
            "assert run_length_encode('') == []",
            "assert run_length_encode('x') == [('x', 1)]",
            "assert run_length_encode('aabaa') == [('a', 2), ('b', 1), ('a', 2)]",
        ),
    ),
    (
        "py_05",
        "Write a function `merge_intervals(intervals: list[tuple[int, int]]) -> list[tuple[int, int]]` that merges all overlapping closed intervals and returns them sorted by start.",
        (
            "assert merge_intervals([(1, 3), (2, 6), (8, 10), (15, 18)]) == [(1, 6), (8, 10), (15, 18)]",
            "assert merge_intervals([(4, 5), (1, 4)]) == [(1, 5)]",
            "assert merge_intervals([]) == []",
            "assert merge_intervals([(5, 7), (1, 2), (2, 6)]) == [(1, 7)]",
        ),
    ),
    (
        "py_06",
        "Write a function `valid_brackets(s: str) -> bool` that returns True if all brackets `()`, `[]`, `{}` in `s` are balanced and properly nested (ignoring non-bracket characters).",
        (
            "assert valid_brackets('({[]})') is True",
            "assert valid_brackets('([)]') is False",
            "assert valid_brackets('def f(x): return [x + (1)]') is True",
            "assert valid_brackets('(((') is False",
        ),
    ),
    (
        "py_07",
        "Write a function `top_k_frequent(items: list[str], k: int) -> list[str]` returning the `k` most frequent strings ordered by descending frequency, breaking ties alphabetically.",
        (
            "assert top_k_frequent(['b', 'a', 'b', 'c', 'a', 'b'], 2) == ['b', 'a']",
            "assert top_k_frequent(['dog', 'cat', 'ant', 'cat', 'ant'], 2) == ['ant', 'cat']",
            "assert top_k_frequent([], 3) == []",
            "assert top_k_frequent(['z', 'a', 'm'], 2) == ['a', 'm']",
        ),
    ),
    (
        "py_08",
        "Write a function `longest_unique_substring(s: str) -> int` returning the length of the longest substring of `s` without repeating characters.",
        (
            "assert longest_unique_substring('abcabcbb') == 3",
            "assert longest_unique_substring('bbbbb') == 1",
            "assert longest_unique_substring('pwwkew') == 3",
            "assert longest_unique_substring('') == 0",
        ),
    ),
    (
        "py_09",
        "Write a function `coin_change(coins: list[int], amount: int) -> int` returning the fewest number of coins needed to make up `amount`, or `-1` if impossible.",
        (
            "assert coin_change([1, 2, 5], 11) == 3",
            "assert coin_change([2], 3) == -1",
            "assert coin_change([1], 0) == 0",
            "assert coin_change([1, 3, 4], 6) == 2",
        ),
    ),
    (
        "py_10",
        "Write a function `group_anagrams(words: list[str]) -> list[list[str]]` that groups anagrams together, with each group sorted alphabetically and the list of groups sorted by their first word.",
        (
            "assert group_anagrams(['eat', 'tea', 'tan', 'ate', 'nat', 'bat']) == [['ate', 'eat', 'tea'], ['bat'], ['nat', 'tan']]",
            "assert group_anagrams(['']) == [['']]",
            "assert group_anagrams([]) == []",
        ),
    ),
    (
        "py_11",
        "Write a function `prime_factors(n: int) -> list[int]` returning the prime factorization of integer `n >= 2` in non-decreasing order.",
        (
            "assert prime_factors(12) == [2, 2, 3]",
            "assert prime_factors(13) == [13]",
            "assert prime_factors(360) == [2, 2, 2, 3, 3, 5]",
            "assert prime_factors(2) == [2]",
        ),
    ),
    (
        "py_12",
        "Write a function `spiral_order(matrix: list[list[int]]) -> list[int]` returning all elements of a rectangular 2D matrix in clockwise spiral order.",
        (
            "assert spiral_order([[1, 2, 3], [4, 5, 6], [7, 8, 9]]) == [1, 2, 3, 6, 9, 8, 7, 4, 5]",
            "assert spiral_order([[1, 2, 3, 4], [5, 6, 7, 8]]) == [1, 2, 3, 4, 8, 7, 6, 5]",
            "assert spiral_order([[42]]) == [42]",
            "assert spiral_order([]) == []",
        ),
    ),
    (
        "py_13",
        "Write a function `parse_csv_line(line: str) -> list[str]` that splits one CSV row on commas, supporting double-quoted fields containing commas and escaped quotes `\"\"`.",
        (
            "assert parse_csv_line('a,b,c') == ['a', 'b', 'c']",
            "assert parse_csv_line('\"hello, world\",42,ok') == ['hello, world', '42', 'ok']",
            "assert parse_csv_line('\"a\"\"b\",c') == ['a\"b', 'c']",
            "assert parse_csv_line('x,,z') == ['x', '', 'z']",
        ),
    ),
    (
        "py_14",
        "Write a function `roman_to_int(s: str) -> int` converting a valid uppercase Roman numeral string to its integer value.",
        (
            "assert roman_to_int('III') == 3",
            "assert roman_to_int('LVIII') == 58",
            "assert roman_to_int('MCMXCIV') == 1994",
            "assert roman_to_int('XLII') == 42",
        ),
    ),
    (
        "py_15",
        "Write a function `lru_simulate(capacity: int, ops: list[tuple]) -> list[int]` simulating an LRU cache where ops are `('put', key, val)` or `('get', key)` (returning value or `-1` for each `get`).",
        (
            "assert lru_simulate(2, [('put', 1, 10), ('put', 2, 20), ('get', 1), ('put', 3, 30), ('get', 2), ('get', 3)]) == [10, -1, 30]",
            "assert lru_simulate(1, [('put', 1, 5), ('put', 2, 6), ('get', 1), ('get', 2)]) == [-1, 6]",
            "assert lru_simulate(2, [('put', 1, 1), ('put', 1, 9), ('get', 1)]) == [9]",
        ),
    ),
    (
        "py_16",
        "Write a function `topological_sort(nodes: list[str], edges: list[tuple[str, str]]) -> list[str] | None` returning the lexicographically smallest topological ordering of directed acyclic graph `(nodes, edges)`, or `None` if there is a cycle.",
        (
            "assert topological_sort(['a', 'b', 'c'], [('a', 'c'), ('b', 'c')]) == ['a', 'b', 'c']",
            "assert topological_sort(['c', 'a', 'b'], [('c', 'a'), ('b', 'a')]) == ['b', 'c', 'a']",
            "assert topological_sort(['a', 'b'], [('a', 'b'), ('b', 'a')]) is None",
            "assert topological_sort([], []) == []",
        ),
    ),
)


class PythonExecEnvironment(RolloutEnvironment):
    """Sandboxed Python execution + unit-test pass-rate RL environment."""

    name = "python-exec"
    description = "Sandboxed Python subprocess execution scored by unit-test pass rate."
    multi_turn = False
    max_turns = 1

    def __init__(self, *, timeout: float = 3.0, memory_mb: int = 512) -> None:
        self.timeout = timeout
        self.memory_mb = memory_mb

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt,
                answer=list(tests),
                metadata={"tests": list(tests)},
                system_prompt=_SYSTEM_PROMPT,
            )
            for task_id, prompt, tests in _STARTER_CODING_TASKS
        ]

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        code = extract_python_code(text)
        if code is None:
            return 0.0
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        tests: Any = None
        if isinstance(target, EnvironmentTask):
            tests = target.metadata.get("tests") or target.answer
        elif isinstance(target, Mapping):
            tests = target.get("tests") or target.get("answer")
        if isinstance(tests, str):
            try:
                tests = json.loads(tests)
            except ValueError:
                tests = [tests]
        if not isinstance(tests, Sequence) or not tests:
            return 0.0
        outcome = run_python_tests(
            code,
            [str(t) for t in tests],
            timeout=self.timeout,
            memory_mb=self.memory_mb,
        )
        return outcome.pass_rate
