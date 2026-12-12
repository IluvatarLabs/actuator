"""Built-in ``sci-code`` RL environment: reproducible scientific computing & statistics.

Reuses the hardened out-of-child execution engine and every security guard from
:mod:`actuator.probes.envs.python_exec`:

- Docker isolation by default when available (``isolation="auto"``), honoring
  ``ACTUATOR_SCI_CODE_DOCKER_IMAGE`` (falling back to ``ACTUATOR_PYTHON_EXEC_DOCKER_IMAGE`` and
  ``python:3.12-slim``) with ``--network=none --read-only --cap-drop=ALL
  --security-opt=no-new-privileges:true --user 65534:65534 --pids-limit --memory`` and zero host
  mounts; explicit ``isolation="docker"`` or ``ACTUATOR_PYTHON_EXEC_DOCKER=1`` fails closed loudly.
- ``_RESULT_BYTES`` (1 MiB) payload cap, linear-time structural JSON pre-validation before
  ``json.loads``, iterative postfix value rebuilding under ``_Allowance``, ``ITIMER_REAL``
  per-test and row wall-clock budgets, POSIX process-group cleanup, ``RLIMIT_NPROC=0`` with
  fork proof, and local ``import actuator`` blocking.

Extends the out-of-child verification grammar (always evaluated in the parent process, never
inside the untrusted child) with:

- ``assert allclose(EXPR, EXPECTED, rtol=..., atol=..., equal_nan=False)`` for tolerance-checked
  nested numeric lists and NumPy arrays;
- ``assert table_close(EXPR, EXPECTED, columns=..., rtol=..., atol=..., order_sensitive=True)``
  for tabular record lists or columnar dicts with schema and numeric tolerance verification;
- ``assert stats_close(EXPR, EXPECTED, rtol=..., atol=...)`` for statistical result dicts
  (``stat``, ``p_value``, ``ci_low``, ``ci_high``, and arbitrary numeric fields, enforcing
  ``0 <= p_value <= 1`` and ``ci_low <= ci_high``);
- ``assert reproducible(EXPR, expected=..., rtol=..., atol=...)`` evaluating ``EXPR`` twice in
  the child and verifying deterministic equality (and optional expected match) in the parent.

Also accepts structured dictionary test specifications in custom user JSONL datasets alongside
standard ``assert`` lines.
"""

from __future__ import annotations

import ast
import json
import math
import os
import sys
import tempfile
import threading
import uuid
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import python_exec as pyexec
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
)
from actuator.probes.envs.python_exec import ExecOutcome, detect_code_cheat, extract_python_code

__all__ = [
    "SCI_CODE_DOCKER_IMAGE_ENV",
    "SciCodeEnvironment",
    "detect_code_cheat",
    "run_sci_code_tests",
]

SCI_CODE_DOCKER_IMAGE_ENV = "ACTUATOR_SCI_CODE_DOCKER_IMAGE"

# Splice safe size-bounded ndarray and DataFrame plain-data serializers into python_exec's
# hardened child runner so every confinement, import-blocking, and ITIMER_REAL guard is shared.
_RUNNER_ANCHOR = (
    '        elif _type(value).__module__ == "numpy" and _getattr(value, "ndim", None) == 0:\n'
    "            remaining_tokens += 1\n"
    "            tokens(value.item(), out, depth)  # a NumPy scalar (numpy.bool_ is no Python number)\n"
)
_RUNNER_SCI_EXTRA = (
    '        elif _type(value).__module__ == "numpy" and _type(value).__name__ == "ndarray":\n'
    '            if _int(_getattr(value, "size", 0)) > remaining_tokens:\n'
    '                raise _ValueError("value too large")\n'
    "            remaining_tokens += 1\n"
    "            tokens(value.tolist(), out, depth + 1)\n"
    '        elif _type(value).__module__.startswith("pandas.") and _type(value).__name__ == "DataFrame":\n'
    "            _nrows = _len(value)\n"
    '            _ncols = _len(_getattr(value, "columns", ()))\n'
    "            if _nrows * _max(_ncols, 1) * 2 > remaining_tokens:\n"
    '                raise _ValueError("value too large")\n'
    "            remaining_tokens += 1\n"
    '            tokens(value.to_dict(orient="records"), out, depth + 1)\n'
)
assert _RUNNER_ANCHOR in pyexec._RUNNER, "python_exec runner anchor changed"
_SCI_RUNNER = pyexec._RUNNER.replace(_RUNNER_ANCHOR, _RUNNER_ANCHOR + _RUNNER_SCI_EXTRA, 1)


def _resolve_sci_docker_image(docker_image: str | None) -> str:
    if docker_image is not None:
        return pyexec._resolve_docker_image(docker_image)
    sci_env = os.environ.get(SCI_CODE_DOCKER_IMAGE_ENV, "").strip()
    if sci_env:
        return pyexec._resolve_docker_image(sci_env)
    return pyexec._resolve_docker_image(None)


def _is_real_number(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool)


def _scalar_close(actual: Any, expected: Any, *, rtol: float, atol: float, equal_nan: bool = False) -> bool:
    if not (_is_real_number(actual) and _is_real_number(expected)):
        return False
    a, b = float(actual), float(expected)
    if math.isnan(a) or math.isnan(b):
        return bool(equal_nan and math.isnan(a) and math.isnan(b))
    if not math.isfinite(a) or not math.isfinite(b):
        return a == b
    return abs(a - b) <= atol + rtol * abs(b)


def _allclose(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    equal_nan: bool = False,
) -> bool:
    """Recursively check tolerance equality of nested numeric arrays/lists/tuples."""
    if _is_real_number(expected):
        return _scalar_close(actual, expected, rtol=rtol, atol=atol, equal_nan=equal_nan)
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False
        return all(
            _allclose(a, b, rtol=rtol, atol=atol, equal_nan=equal_nan)
            for a, b in zip(actual, expected, strict=True)
        )
    return False


def _value_close_or_equal(
    actual: Any,
    expected: Any,
    *,
    rtol: float = 1e-5,
    atol: float = 1e-8,
) -> bool:
    if isinstance(expected, bool) or expected is None:
        return type(actual) is type(expected) and actual == expected
    if _is_real_number(expected):
        return _scalar_close(actual, expected, rtol=rtol, atol=atol)
    if isinstance(expected, str):
        return isinstance(actual, str) and actual == expected
    if isinstance(expected, (list, tuple)):
        if not isinstance(actual, (list, tuple)) or len(actual) != len(expected):
            return False
        return all(
            _value_close_or_equal(a, b, rtol=rtol, atol=atol)
            for a, b in zip(actual, expected, strict=True)
        )
    if isinstance(expected, dict):
        if not isinstance(actual, dict) or set(actual.keys()) != set(expected.keys()):
            return False
        return all(
            _value_close_or_equal(actual[k], expected[k], rtol=rtol, atol=atol)
            for k in expected
        )
    return bool(type(actual) is type(expected) and actual == expected)


def _exact_plain_equal(a: Any, b: Any) -> bool:
    """Exact type-aware equality for deterministic-seed reproducibility checks."""
    if type(a) is not type(b):
        return False
    if isinstance(a, float):
        if math.isnan(a) and math.isnan(b):
            return True
        return a == b
    if isinstance(a, (list, tuple)):
        return len(a) == len(b) and all(_exact_plain_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict):
        return set(a.keys()) == set(b.keys()) and all(_exact_plain_equal(a[k], b[k]) for k in a)
    return bool(a == b)


def _normalize_table(value: Any) -> list[dict[str, Any]] | None:
    """Normalize a list-of-dicts or columnar dict-of-lists into a list of row dicts."""
    if isinstance(value, (list, tuple)):
        rows: list[dict[str, Any]] = []
        for item in value:
            if not isinstance(item, dict):
                return None
            if not all(isinstance(k, str) for k in item):
                return None
            rows.append(dict(item))
        return rows
    if isinstance(value, dict) and value:
        if not all(isinstance(k, str) and isinstance(v, (list, tuple)) for k, v in value.items()):
            return None
        lengths = {len(v) for v in value.values()}
        if len(lengths) != 1:
            return None
        n = next(iter(lengths))
        cols = list(value.keys())
        return [{col: value[col][i] for col in cols} for i in range(n)]
    return None


def _rows_match(
    actual_row: Mapping[str, Any],
    expected_row: Mapping[str, Any],
    *,
    columns: Sequence[str] | None,
    rtol: float,
    atol: float,
) -> bool:
    if columns is not None:
        if set(actual_row.keys()) != set(columns):
            return False
        keys = columns
    else:
        if set(actual_row.keys()) != set(expected_row.keys()):
            return False
        keys = tuple(expected_row.keys())
    return all(
        _value_close_or_equal(actual_row[k], expected_row[k], rtol=rtol, atol=atol)
        for k in keys
    )


def _table_close(
    actual: Any,
    expected: Any,
    *,
    columns: Sequence[str] | None = None,
    rtol: float = 1e-5,
    atol: float = 1e-8,
    order_sensitive: bool = True,
) -> bool:
    act_rows = _normalize_table(actual)
    exp_rows = _normalize_table(expected)
    if act_rows is None or exp_rows is None:
        return False
    if len(act_rows) != len(exp_rows):
        return False
    if columns is not None:
        col_set = set(columns)
        if any(set(r.keys()) != col_set for r in act_rows):
            return False
    if order_sensitive:
        return all(
            _rows_match(a, b, columns=columns, rtol=rtol, atol=atol)
            for a, b in zip(act_rows, exp_rows, strict=True)
        )
    # Order-insensitive matching without relying on fragile float sort keys.
    used: set[int] = set()
    for exp_row in exp_rows:
        matched_idx = next(
            (
                idx
                for idx, act_row in enumerate(act_rows)
                if idx not in used and _rows_match(act_row, exp_row, columns=columns, rtol=rtol, atol=atol)
            ),
            None,
        )
        if matched_idx is None:
            return False
        used.add(matched_idx)
    return True


def _stats_close(
    actual: Any,
    expected: Mapping[str, Any],
    *,
    rtol: float = 1e-4,
    atol: float = 1e-6,
    strict_keys: bool = False,
) -> bool:
    if not isinstance(actual, dict):
        return False
    if strict_keys and set(actual.keys()) != set(expected.keys()):
        return False
    # Enforce core statistical validity invariants outside the child.
    if "p_value" in actual:
        pv = actual["p_value"]
        if not _is_real_number(pv) or not math.isfinite(float(pv)) or not (0.0 <= float(pv) <= 1.0):
            return False
    if "ci_low" in actual and "ci_high" in actual:
        lo, hi = actual["ci_low"], actual["ci_high"]
        if (
            not _is_real_number(lo)
            or not _is_real_number(hi)
            or not math.isfinite(float(lo))
            or not math.isfinite(float(hi))
            or float(lo) > float(hi) + 1e-12
        ):
            return False
    for key, exp_val in expected.items():
        if key not in actual:
            return False
        act_val = actual[key]
        if _is_real_number(exp_val):
            if not _is_real_number(act_val) or not math.isfinite(float(act_val)):
                return False
            if not _scalar_close(act_val, exp_val, rtol=rtol, atol=atol):
                return False
        elif not _value_close_or_equal(act_val, exp_val, rtol=rtol, atol=atol):
            return False
    return True


@dataclass(frozen=True)
class _SciCheck:
    """One scientific test: 1 or 2 expressions evaluated in child, judged entirely in parent."""

    expressions: tuple[str, ...]
    kind: str
    spec: Any

    def passes(self, values: Sequence[Any]) -> bool:
        if len(values) != len(self.expressions):
            return False
        try:
            if self.kind == "python_exec":
                return bool(self.spec.passes(values[0]))
            if self.kind == "allclose":
                expected, rtol, atol, equal_nan = self.spec
                return _allclose(values[0], expected, rtol=rtol, atol=atol, equal_nan=equal_nan)
            if self.kind == "table":
                expected, columns, rtol, atol, order_sensitive = self.spec
                return _table_close(
                    values[0],
                    expected,
                    columns=columns,
                    rtol=rtol,
                    atol=atol,
                    order_sensitive=order_sensitive,
                )
            if self.kind == "stats":
                expected, rtol, atol, strict_keys = self.spec
                return _stats_close(
                    values[0],
                    expected,
                    rtol=rtol,
                    atol=atol,
                    strict_keys=strict_keys,
                )
            if self.kind == "reproducible":
                has_expected, expected, rtol, atol = self.spec
                if not _exact_plain_equal(values[0], values[1]):
                    return False
                if has_expected:
                    return _value_close_or_equal(values[0], expected, rtol=rtol, atol=atol)
                return True
        except (ValueError, TypeError, KeyError, IndexError, ArithmeticError, RecursionError):
            return False
        return False


def _validate_plain_value(value: Any, budget: pyexec._ParseBudget, depth: int = 0) -> None:
    if depth > pyexec._MAX_DEPTH:
        raise pyexec._Unsupported("expected value nested too deeply")
    if value is None or isinstance(value, bool):
        budget.spend_items(1)
        return
    if isinstance(value, (int, float, str, bytes)):
        budget.spend_items(pyexec._scalar_weight(value))
        return
    if isinstance(value, (list, tuple)):
        budget.spend_items(1)
        for item in value:
            _validate_plain_value(item, budget, depth + 1)
        return
    if isinstance(value, dict):
        budget.spend_items(1)
        pyexec._spend_hashed(value.keys(), budget)
        for k, v in value.items():
            _validate_plain_value(k, budget, depth + 1)
            _validate_plain_value(v, budget, depth + 1)
        return
    raise pyexec._Unsupported(f"expected value has unsupported type {type(value).__name__}")


def _parse_expr_str(expr: str) -> str:
    if not isinstance(expr, str) or not expr.strip():
        raise pyexec._Unsupported("test expression must be a non-empty Python expression")
    if len(expr) > pyexec._MAX_TEST_CHARS:
        raise pyexec._Unsupported("test expression is too long")
    try:
        tree = ast.parse(expr.strip(), mode="eval")
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise pyexec._Unsupported("test expression is not a valid Python expression") from None
    return pyexec._expression(tree.body)


def _parse_sci_call(
    call: ast.Call,
    budget: pyexec._ParseBudget,
) -> _SciCheck | None:
    func = call.func
    if isinstance(func, ast.Name):
        name = func.id
    elif isinstance(func, ast.Attribute) and isinstance(func.value, ast.Name) and func.value.id in ("np", "numpy"):
        name = func.attr
    else:
        return None
    if name not in ("allclose", "table_close", "stats_close", "reproducible"):
        return None
    if any(isinstance(arg, ast.Starred) for arg in call.args) or any(kw.arg is None for kw in call.keywords):
        raise pyexec._Unsupported(f"{name} does not accept starred arguments")

    kwargs: dict[str, Any] = {}
    for kw in call.keywords:
        ok, val = pyexec._try_literal(kw.value, budget)
        if not ok:
            raise pyexec._Unsupported(f"{name} keyword {kw.arg!r} must be a written-out plain value")
        kwargs[str(kw.arg)] = val

    if name == "allclose":
        if len(call.args) != 2:
            raise pyexec._Unsupported("allclose takes (EXPR, EXPECTED, rtol=..., atol=...)")
        allowed_kw = {"rtol", "atol", "rel_tol", "abs_tol", "equal_nan"}
        if set(kwargs) - allowed_kw:
            raise pyexec._Unsupported(f"allclose got unsupported keyword(s): {sorted(set(kwargs) - allowed_kw)}")
        expr_node, expected_node = call.args
        ok, expected = pyexec._try_literal(expected_node, budget)
        if not ok:
            raise pyexec._Unsupported("allclose second argument must be a written-out numeric value/list")
        expr_src = pyexec._expression(expr_node)
        rtol = float(kwargs.get("rtol", kwargs.get("rel_tol", 1e-5)))
        atol = float(kwargs.get("atol", kwargs.get("abs_tol", 1e-8)))
        equal_nan = bool(kwargs.get("equal_nan", False))
        return _SciCheck((expr_src,), "allclose", (expected, rtol, atol, equal_nan))

    if name == "table_close":
        if len(call.args) != 2:
            raise pyexec._Unsupported("table_close takes (EXPR, EXPECTED, columns=..., rtol=..., atol=...)")
        allowed_kw = {"columns", "rtol", "atol", "rel_tol", "abs_tol", "order_sensitive"}
        if set(kwargs) - allowed_kw:
            raise pyexec._Unsupported(f"table_close got unsupported keyword(s): {sorted(set(kwargs) - allowed_kw)}")
        expr_node, expected_node = call.args
        ok, expected = pyexec._try_literal(expected_node, budget)
        if not ok or _normalize_table(expected) is None:
            raise pyexec._Unsupported("table_close expected value must be a written-out table (list of dicts or columnar dict)")
        expr_src = pyexec._expression(expr_node)
        columns = tuple(str(c) for c in kwargs["columns"]) if kwargs.get("columns") is not None else None
        rtol = float(kwargs.get("rtol", kwargs.get("rel_tol", 1e-5)))
        atol = float(kwargs.get("atol", kwargs.get("abs_tol", 1e-8)))
        order_sensitive = bool(kwargs.get("order_sensitive", True))
        return _SciCheck((expr_src,), "table", (expected, columns, rtol, atol, order_sensitive))

    if name == "stats_close":
        if len(call.args) != 2:
            raise pyexec._Unsupported("stats_close takes (EXPR, EXPECTED_DICT, rtol=..., atol=...)")
        allowed_kw = {"rtol", "atol", "rel_tol", "abs_tol", "strict_keys"}
        if set(kwargs) - allowed_kw:
            raise pyexec._Unsupported(f"stats_close got unsupported keyword(s): {sorted(set(kwargs) - allowed_kw)}")
        expr_node, expected_node = call.args
        ok, expected = pyexec._try_literal(expected_node, budget)
        if not ok or not isinstance(expected, dict):
            raise pyexec._Unsupported("stats_close second argument must be a written-out dict")
        expr_src = pyexec._expression(expr_node)
        rtol = float(kwargs.get("rtol", kwargs.get("rel_tol", 1e-4)))
        atol = float(kwargs.get("atol", kwargs.get("abs_tol", 1e-6)))
        strict_keys = bool(kwargs.get("strict_keys", False))
        return _SciCheck((expr_src,), "stats", (expected, rtol, atol, strict_keys))

    if name == "reproducible":
        if len(call.args) not in (1, 2):
            raise pyexec._Unsupported("reproducible takes (EXPR) or (EXPR, EXPECTED)")
        allowed_kw = {"expected", "rtol", "atol", "rel_tol", "abs_tol"}
        if set(kwargs) - allowed_kw:
            raise pyexec._Unsupported(f"reproducible got unsupported keyword(s): {sorted(set(kwargs) - allowed_kw)}")
        expr_src = pyexec._expression(call.args[0])
        has_expected = False
        expected_val: Any = None
        if len(call.args) == 2:
            ok, expected_val = pyexec._try_literal(call.args[1], budget)
            if not ok:
                raise pyexec._Unsupported("reproducible second argument must be a written-out plain value")
            has_expected = True
        elif "expected" in kwargs:
            expected_val = kwargs["expected"]
            has_expected = True
        rtol = float(kwargs.get("rtol", kwargs.get("rel_tol", 1e-5)))
        atol = float(kwargs.get("atol", kwargs.get("abs_tol", 1e-8)))
        return _SciCheck((expr_src, expr_src), "reproducible", (has_expected, expected_val, rtol, atol))

    return None


def _parse_sci_test(test: Any, budget: pyexec._ParseBudget) -> _SciCheck:
    """Parse one scientific test (string ``assert ...`` or structured dict spec)."""
    if isinstance(test, Mapping):
        kind = str(test.get("kind") or "").strip().lower()
        expr_src = _parse_expr_str(str(test.get("expr") or ""))
        if kind == "allclose":
            if "expected" not in test:
                raise pyexec._Unsupported("allclose test dict requires 'expected'")
            _validate_plain_value(test["expected"], budget)
            return _SciCheck(
                (expr_src,),
                "allclose",
                (
                    test["expected"],
                    float(test.get("rtol", test.get("rel_tol", 1e-5))),
                    float(test.get("atol", test.get("abs_tol", 1e-8))),
                    bool(test.get("equal_nan", False)),
                ),
            )
        if kind == "table":
            if "expected" not in test or _normalize_table(test["expected"]) is None:
                raise pyexec._Unsupported("table test dict requires tabular 'expected'")
            _validate_plain_value(test["expected"], budget)
            cols = tuple(str(c) for c in test["columns"]) if test.get("columns") is not None else None
            return _SciCheck(
                (expr_src,),
                "table",
                (
                    test["expected"],
                    cols,
                    float(test.get("rtol", test.get("rel_tol", 1e-5))),
                    float(test.get("atol", test.get("abs_tol", 1e-8))),
                    bool(test.get("order_sensitive", True)),
                ),
            )
        if kind == "stats":
            if not isinstance(test.get("expected"), Mapping):
                raise pyexec._Unsupported("stats test dict requires mapping 'expected'")
            exp = dict(test["expected"])
            _validate_plain_value(exp, budget)
            return _SciCheck(
                (expr_src,),
                "stats",
                (
                    exp,
                    float(test.get("rtol", test.get("rel_tol", 1e-4))),
                    float(test.get("atol", test.get("abs_tol", 1e-6))),
                    bool(test.get("strict_keys", False)),
                ),
            )
        if kind == "reproducible":
            has_expected = "expected" in test and test["expected"] is not None
            exp_val = test.get("expected")
            if has_expected:
                _validate_plain_value(exp_val, budget)
            return _SciCheck(
                (expr_src, expr_src),
                "reproducible",
                (
                    has_expected,
                    exp_val,
                    float(test.get("rtol", test.get("rel_tol", 1e-5))),
                    float(test.get("atol", test.get("abs_tol", 1e-8))),
                ),
            )
        raise pyexec._Unsupported(
            f"unknown structured test kind {kind!r}; expected 'allclose', 'table', 'stats', or 'reproducible'"
        )

    raw = str(test)
    if len(raw) > pyexec._MAX_TEST_CHARS:
        raise pyexec._Unsupported(f"it is longer than {pyexec._MAX_TEST_CHARS:,} characters")
    try:
        tree = ast.parse(raw.strip())
    except (SyntaxError, ValueError):
        raise pyexec._Unsupported("it is not one line of Python") from None
    except (RecursionError, MemoryError):
        raise pyexec._Unsupported("it is too deeply nested") from None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise pyexec._Unsupported("it is not one assert line")
    body = tree.body[0].test
    if isinstance(body, ast.Call):
        sci = _parse_sci_call(body, budget)
        if sci is not None:
            return sci
    base_check = pyexec._parse_test(raw, budget)
    return _SciCheck((base_check.expression,), "python_exec", base_check)


def _parse_sci_tests(tests: Sequence[Any]) -> tuple[_SciCheck, ...]:
    if len(tests) > pyexec._MAX_TESTS_PER_ROW:
        raise ActuatorRefusal(
            f"env:sci-code accepts at most {pyexec._MAX_TESTS_PER_ROW} tests per row (got {len(tests)})."
        )
    row_budget = pyexec._ParseBudget(items=pyexec._ROW_LITERAL_ITEMS, hashed=pyexec._HASHED_ITEMS * 4)
    checks: list[_SciCheck] = []
    for test in tests:
        try:
            checks.append(_parse_sci_test(test, row_budget))
        except pyexec._Unsupported as exc:
            raise ActuatorRefusal(
                f"env:sci-code cannot check the test {pyexec._quoted(test)}: {exc}."
            ) from None
    return tuple(checks)


def _evaluate_sci_checks(checks: Sequence[_SciCheck], results: list[Any]) -> int:
    """Rebuild child postfix tokens under one ``_Allowance`` and score every check in parent."""
    left = pyexec._Allowance()
    passed = 0
    cursor = 0
    for check in checks:
        arity = len(check.expressions)
        if cursor + arity > len(results):
            break
        slice_items = results[cursor : cursor + arity]
        cursor += arity
        rebuilt: list[Any] = []
        ok_values = True
        for item in slice_items:
            tokens = item.get("value") if isinstance(item, dict) else None
            if not isinstance(tokens, list):
                ok_values = False
                break
            try:
                rebuilt.append(pyexec._rebuild(tokens, left))
            except (ValueError, TypeError, ArithmeticError):
                ok_values = False
                break
        if ok_values and check.passes(rebuilt):
            passed += 1
    return passed


def run_sci_code_tests(
    code: str,
    tests: Sequence[Any],
    *,
    timeout: float = 4.0,
    per_test_timeout: float | None = None,
    memory_mb: int = 512,
    isolation: str | None = None,
    docker_image: str | None = None,
) -> ExecOutcome:
    """Run ``code`` with every :mod:`python_exec` isolation guard and evaluate scientific checks
    entirely outside the untrusted child process."""
    resolved_image = _resolve_sci_docker_image(docker_image)
    mode, docker_bin, image = pyexec._select_runtime(isolation, resolved_image)

    row_timeout = float(timeout)
    if not math.isfinite(row_timeout) or row_timeout <= 0:
        raise ActuatorRefusal(f"env:sci-code: timeout must be positive (got {timeout!r}).")

    checks = _parse_sci_tests(tests)
    total = len(checks)
    if not checks:
        return ExecOutcome(passed=0, total=0, error="no tests provided")
    if not code or not code.strip():
        return ExecOutcome(passed=0, total=total, error="empty code")

    expressions = [expr for check in checks for expr in check.expressions]
    n_expr = len(expressions)
    if per_test_timeout is not None:
        pt = float(per_test_timeout)
        if not math.isfinite(pt) or pt <= 0:
            raise ActuatorRefusal(
                f"env:sci-code: per_test_timeout must be positive (got {per_test_timeout!r})."
            )
        per_test_budget = max(0.05, min(pt, row_timeout))
    elif n_expr == 1:
        per_test_budget = row_timeout
    else:
        per_test_budget = min(row_timeout, max(0.5, row_timeout / n_expr))

    job_bytes = json.dumps(
        {
            "code": code,
            "expressions": expressions,
            "result_name": pyexec._RESULT_NAME,
            "result_stdout": mode == "docker",
            "account": pyexec._ACCOUNT,
            "cpu_seconds": max(1, math.ceil(row_timeout) + 1),
            "memory_bytes": int(memory_mb) * 1024 * 1024,
            "file_bytes": pyexec._FILE_BYTES,
            "max_depth": pyexec._MAX_DEPTH,
            "max_tokens": pyexec._RESULT_ITEMS,
            "timeout": row_timeout,
            "per_test_timeout": per_test_budget,
        }
    ).encode("utf-8")

    posix = os.name == "posix"
    if mode == "docker":
        container_name = f"actuator-scicode-{uuid.uuid4().hex[:16]}"
        cmd = list(pyexec._docker_command(docker_bin, container_name, image, memory_mb=memory_mb))
        cmd[-1] = _SCI_RUNNER
        raw_out, raw_err, timed_out, overflow, returncode = pyexec._run_bounded(
            cmd,
            job_bytes,
            timeout=row_timeout + pyexec._DOCKER_TIMEOUT_SLACK,
            max_stdout_bytes=pyexec._RESULT_BYTES + 4096,
            posix=posix,
            docker_cleanup=(docker_bin, container_name),
        )
        if timed_out:
            return ExecOutcome(passed=0, total=total, timed_out=True, error="execution timed out")
        first_line, _sep, rest = raw_out.partition(b"\n")
        status = first_line.decode("utf-8", errors="replace").strip()
        if status.startswith("REFUSE"):
            raise pyexec._refusal(status)
        if status != "READY":
            detail = (raw_err or raw_out).decode("utf-8", errors="replace").strip()[-500:]
            raise ActuatorRefusal(
                "env:sci-code Docker isolation could not start a container "
                f"(exit {returncode}, image {image!r}): {detail or 'no output'}. Start Docker "
                f"and ensure {image!r} is available; Actuator will not fall back to local execution."
            )
        if overflow:
            return ExecOutcome(passed=0, total=total, error="result exceeded size limit")
        results = pyexec._parse_result_bytes(rest, max_results=n_expr)
    else:
        with tempfile.TemporaryDirectory(
            prefix="actuator-scicode-", ignore_cleanup_errors=True
        ) as workdir:
            if posix and os.geteuid() == 0:
                try:
                    os.chown(workdir, pyexec._ACCOUNT, pyexec._ACCOUNT)
                except OSError as exc:
                    raise pyexec._refusal(f"REFUSE root {exc}") from None
            raw_out, raw_err, timed_out, overflow, returncode = pyexec._run_bounded(
                [sys.executable, "-I", "-c", _SCI_RUNNER],
                job_bytes,
                timeout=row_timeout + pyexec._LOCAL_TIMEOUT_SLACK,
                max_stdout_bytes=64 * 1024,
                cwd=workdir,
                env={"PATH": os.environ.get("PATH", ""), **pyexec._ONE_THREAD},
                posix=posix,
            )
            if timed_out:
                return ExecOutcome(
                    passed=0, total=total, timed_out=True, error="execution timed out"
                )
            status = raw_out.split(b"\n", 1)[0].decode("utf-8", errors="replace").strip()
            if status.startswith("REFUSE"):
                raise pyexec._refusal(status)
            if status != "READY":
                detail = (raw_err or raw_out).decode("utf-8", errors="replace").strip()[-500:]
                raise RuntimeError(
                    "env:sci-code: the runner stopped before the model's code ran "
                    f"(exit {returncode}): {detail}"
                )
            results = pyexec._read_results(
                os.path.join(workdir, pyexec._RESULT_NAME), max_results=n_expr
            )

    passed = _evaluate_sci_checks(checks, results)
    errors = [
        f"expr {index}: {item['error']}"
        for index, item in enumerate(results)
        if isinstance(item, dict) and isinstance(item.get("error"), str)
    ]
    any_timed_out = any(
        isinstance(item, dict) and item.get("error") in pyexec._TIMEOUT_ERRORS for item in results
    )
    if not results:
        errors = ["no result written"]
    return ExecOutcome(
        passed=passed,
        total=total,
        timed_out=any_timed_out,
        error="; ".join(errors[:3]),
    )


_SYSTEM_PROMPT = (
    "Write clean, self-contained, deterministic Python 3 code solving the scientific computing "
    "task (using standard library unless otherwise stated). Return your solution inside a "
    "```python ... ``` code block."
)

# 32 curated verified starter tasks spanning:
# - Numerical analysis (8)
# - Statistics & reproducibility (8)
# - Signal, array & tabular processing (8)
# - Bioinformatics calculations (8)
_STARTER_SCI_CODE_TASKS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    # --- Numerical Analysis (8) ---
    (
        "scicode_num_01",
        "Write a function `trapezoid_integral(xs: list[float], ys: list[float]) -> float` that computes the definite integral of sampled points `(xs, ys)` using the composite trapezoidal rule.",
        (
            "assert math.isclose(trapezoid_integral([0.0, 1.0, 2.0], [0.0, 1.0, 4.0]), 3.0, rel_tol=1e-6)",
            "assert math.isclose(trapezoid_integral([0.0, 0.5, 1.0], [1.0, 1.0, 1.0]), 1.0, rel_tol=1e-6)",
            "assert math.isclose(trapezoid_integral([1.0, 3.0, 6.0], [2.0, 4.0, 10.0]), 27.0, rel_tol=1e-6)",
        ),
    ),
    (
        "scicode_num_02",
        "Write a function `simpson_integral(ys: list[float], dx: float) -> float` implementing composite Simpson's 1/3 rule on an odd number of uniformly spaced samples `ys` with step `dx`.",
        (
            "assert math.isclose(simpson_integral([0.0, 0.25, 1.0, 2.25, 4.0], 0.5), 8.0 / 3.0, rel_tol=1e-6)",
            "assert math.isclose(simpson_integral([0.0, 1.0, 8.0], 1.0), 4.0, rel_tol=1e-6)",
            "assert math.isclose(simpson_integral([2.0, 2.0, 2.0, 2.0, 2.0], 0.25), 2.0, rel_tol=1e-6)",
        ),
    ),
    (
        "scicode_num_03",
        "Write a function `rk4_exp_decay(y0: float, k: float, dt: float, steps: int) -> list[float]` integrating `dy/dt = -k * y` from `y0` using classical 4th-order Runge-Kutta, returning all `steps + 1` values `[y(0), y(dt), ..., y(steps*dt)]`.",
        (
            "assert allclose(rk4_exp_decay(1.0, 1.0, 0.1, 3), [1.0, 0.9048375, 0.8187309014, 0.7408184220], rtol=1e-5, atol=1e-6)",
            "assert allclose(rk4_exp_decay(10.0, 0.0, 0.5, 2), [10.0, 10.0, 10.0], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_num_04",
        "Write a function `newton_cbrt(x: float, tol: float = 1e-10) -> float` finding the real cube root of `x` via Newton-Raphson iteration.",
        (
            "assert math.isclose(newton_cbrt(27.0), 3.0, rel_tol=1e-7)",
            "assert math.isclose(newton_cbrt(-8.0), -2.0, rel_tol=1e-7)",
            "assert math.isclose(newton_cbrt(0.0), 0.0, abs_tol=1e-9)",
            "assert math.isclose(newton_cbrt(2.0), 1.2599210498948732, rel_tol=1e-7)",
        ),
    ),
    (
        "scicode_num_05",
        "Write a function `matmul(a: list[list[float]], b: list[list[float]]) -> list[list[float]]` multiplying two compatible 2D numeric matrices.",
        (
            "assert allclose(matmul([[1, 2], [3, 4]], [[5, 6], [7, 8]]), [[19, 22], [43, 50]], rtol=1e-6, atol=1e-8)",
            "assert allclose(matmul([[1, 0, 2], [-1, 3, 1]], [[3, 1], [2, 1], [1, 0]]), [[5, 1], [4, 2]], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_num_06",
        "Write a function `det3x3(m: list[list[float]]) -> float` returning the determinant of a 3x3 numeric matrix.",
        (
            "assert math.isclose(det3x3([[1, 0, 0], [0, 2, 0], [0, 0, 3]]), 6.0, rel_tol=1e-6)",
            "assert math.isclose(det3x3([[6, 1, 1], [4, -2, 5], [2, 8, 7]]), -306.0, rel_tol=1e-6)",
            "assert math.isclose(det3x3([[1, 2, 3], [4, 5, 6], [7, 8, 9]]), 0.0, abs_tol=1e-9)",
        ),
    ),
    (
        "scicode_num_07",
        "Write a function `stable_softmax(xs: list[float]) -> list[float]` computing the numerically stable softmax probabilities (subtracting `max(xs)` before exponentiating).",
        (
            "assert allclose(stable_softmax([0.0, 0.0, 0.0]), [1/3, 1/3, 1/3], rtol=1e-6, atol=1e-8)",
            "assert allclose(stable_softmax([1000.0, 1001.0]), [0.26894142137, 0.73105857863], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_num_08",
        "Write a function `central_diff(ys: list[float], dx: float) -> list[float]` approximating the first derivative of uniformly spaced samples `ys` using forward difference at the first point, backward difference at the last point, and central difference `(y[i+1] - y[i-1]) / (2*dx)` at interior points.",
        (
            "assert allclose(central_diff([0.0, 1.0, 4.0, 9.0, 16.0], 1.0), [1.0, 2.0, 4.0, 6.0, 7.0], rtol=1e-6, atol=1e-8)",
            "assert allclose(central_diff([3.0, 5.0, 7.0], 0.5), [4.0, 4.0, 4.0], rtol=1e-6, atol=1e-8)",
        ),
    ),
    # --- Statistics & Reproducibility (8) ---
    (
        "scicode_stat_01",
        "Write a function `pearson_r(xs: list[float], ys: list[float]) -> float` returning the Pearson product-moment correlation coefficient between equal-length numeric lists `xs` and `ys`.",
        (
            "assert math.isclose(pearson_r([1, 2, 3, 4], [2, 4, 6, 8]), 1.0, rel_tol=1e-6)",
            "assert math.isclose(pearson_r([1, 2, 3, 4], [8, 6, 4, 2]), -1.0, rel_tol=1e-6)",
            "assert math.isclose(pearson_r([1, 2, 3, 4, 5], [2, 3, 5, 4, 6]), 0.9, rel_tol=1e-4)",
        ),
    ),
    (
        "scicode_stat_02",
        "Write a function `ols_fit(xs: list[float], ys: list[float]) -> dict[str, float]` returning ordinary least-squares simple linear regression parameters `{'slope': ..., 'intercept': ..., 'r_squared': ...}`.",
        (
            "assert stats_close(ols_fit([1, 2, 3, 4], [3, 5, 7, 9]), {'slope': 2.0, 'intercept': 1.0, 'r_squared': 1.0}, rtol=1e-5, atol=1e-6)",
            "assert stats_close(ols_fit([0, 1, 2, 3], [1, 2, 2, 4]), {'slope': 0.9, 'intercept': 0.9, 'r_squared': 0.8526315789}, rtol=1e-4, atol=1e-5)",
        ),
    ),
    (
        "scicode_stat_03",
        "Write a function `welch_summary(a: list[float], b: list[float]) -> dict[str, float]` computing Welch's two-sample statistics with unbiased sample variances: return `{'stat': t_stat, 'df': welch_df, 'mean_diff': mean_a - mean_b, 'se': standard_error}`.",
        (
            "assert stats_close(welch_summary([10.0, 12.0, 14.0, 16.0], [6.0, 8.0, 10.0, 12.0]), {'stat': 2.19089023, 'df': 6.0, 'mean_diff': 4.0, 'se': 1.825741858}, rtol=1e-4, atol=1e-5)",
            "assert stats_close(welch_summary([2.0, 4.0, 6.0], [1.0, 2.0, 3.0, 4.0]), {'stat': 1.133893419, 'df': 3.234718826, 'mean_diff': 1.5, 'se': 1.322875656}, rtol=1e-4, atol=1e-5)",
        ),
    ),
    (
        "scicode_stat_04",
        "Write a function `zscore_normalize(xs: list[float]) -> list[float]` standardizing `xs` using population mean and population standard deviation `(x - mean) / std`.",
        (
            "assert allclose(zscore_normalize([2.0, 4.0, 4.0, 4.0, 5.0, 5.0, 7.0, 9.0]), [-1.5, -0.5, -0.5, -0.5, 0.0, 0.0, 1.0, 2.0], rtol=1e-6, atol=1e-8)",
            "assert allclose(zscore_normalize([10.0, 20.0]), [-1.0, 1.0], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_stat_05",
        "Write a function `benjamini_hochberg(p_values: list[float]) -> list[float]` returning Benjamini-Hochberg FDR-adjusted q-values in the original input order, capped at `1.0`.",
        (
            "assert allclose(benjamini_hochberg([0.01, 0.04, 0.03, 0.005]), [0.02, 0.04, 0.04, 0.02], rtol=1e-6, atol=1e-8)",
            "assert allclose(benjamini_hochberg([0.001, 0.02, 0.5]), [0.003, 0.03, 0.5], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_stat_06",
        "Write a function `shannon_entropy_bits(probs: list[float]) -> float` computing the base-2 Shannon entropy `-sum(p * log2(p) for p in probs if p > 0)`.",
        (
            "assert math.isclose(shannon_entropy_bits([0.5, 0.5]), 1.0, rel_tol=1e-6)",
            "assert math.isclose(shannon_entropy_bits([0.25, 0.25, 0.25, 0.25]), 2.0, rel_tol=1e-6)",
            "assert math.isclose(shannon_entropy_bits([1.0, 0.0, 0.0]), 0.0, abs_tol=1e-9)",
        ),
    ),
    (
        "scicode_stat_07",
        "Write a function `kl_divergence(p: list[float], q: list[float]) -> float` computing `sum(pi * log(pi / qi))` in natural log (nats) over all indices where `pi > 0`.",
        (
            "assert math.isclose(kl_divergence([0.5, 0.5], [0.5, 0.5]), 0.0, abs_tol=1e-9)",
            "assert math.isclose(kl_divergence([0.8, 0.2], [0.5, 0.5]), 0.19274475702175753, rel_tol=1e-5)",
            "assert math.isclose(kl_divergence([1.0, 0.0], [0.25, 0.75]), 1.3862943611198906, rel_tol=1e-5)",
        ),
    ),
    (
        "scicode_stat_08",
        "Write a deterministic function `bootstrap_mean_ci(xs: list[float], n_boot: int, seed: int) -> dict[str, float]` using a local `random.Random(seed)` instance to draw `n_boot` bootstrap resamples of `xs` (with replacement, using `rng.choices(xs, k=len(xs))`), returning `{'stat': sample_mean, 'ci_low': p2_5, 'ci_high': p97_5}` where percentiles use index `int(0.025 * (n_boot - 1))` and `int(0.975 * (n_boot - 1))` on sorted resample means.",
        (
            "assert reproducible(bootstrap_mean_ci([10.0, 12.0, 14.0, 16.0, 18.0], 500, 42))",
            "assert stats_close(bootstrap_mean_ci([5.0, 5.0, 5.0, 5.0], 200, 7), {'stat': 5.0, 'ci_low': 5.0, 'ci_high': 5.0}, rtol=1e-6, atol=1e-8)",
            "assert stats_close(bootstrap_mean_ci([10.0, 12.0, 14.0, 16.0, 18.0], 500, 42), {'stat': 14.0}, rtol=1e-6, atol=1e-8)",
        ),
    ),
    # --- Signal, Array & Tabular Processing (8) ---
    (
        "scicode_sig_01",
        "Write a function `moving_average(xs: list[float], window: int) -> list[float]` returning all valid contiguous window means of length `window` (output length `len(xs) - window + 1`).",
        (
            "assert allclose(moving_average([1.0, 2.0, 3.0, 4.0, 5.0], 3), [2.0, 3.0, 4.0], rtol=1e-6, atol=1e-8)",
            "assert allclose(moving_average([2.0, 4.0, 6.0, 8.0], 2), [3.0, 5.0, 7.0], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_sig_02",
        "Write a function `convolve_1d(signal: list[float], kernel: list[float]) -> list[float]` computing the full linear 1D discrete convolution of `signal` and `kernel` (length `len(signal) + len(kernel) - 1`).",
        (
            "assert allclose(convolve_1d([1, 2, 3], [0, 1, 0.5]), [0.0, 1.0, 2.5, 4.0, 1.5], rtol=1e-6, atol=1e-8)",
            "assert allclose(convolve_1d([1, 1, 1], [1, 1]), [1.0, 2.0, 2.0, 1.0], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_sig_03",
        "Write a function `dft_magnitudes(xs: list[float]) -> list[float]` returning the magnitude `|X[k]|` of each discrete Fourier transform bin `k = 0..N-1` where `X[k] = sum_n xs[n] * exp(-2j * pi * k * n / N)`.",
        (
            "assert allclose(dft_magnitudes([1.0, 1.0, 1.0, 1.0]), [4.0, 0.0, 0.0, 0.0], rtol=1e-5, atol=1e-6)",
            "assert allclose(dft_magnitudes([1.0, 0.0, -1.0, 0.0]), [0.0, 2.0, 0.0, 2.0], rtol=1e-5, atol=1e-6)",
        ),
    ),
    (
        "scicode_sig_04",
        "Write a function `ema_smooth(xs: list[float], alpha: float) -> list[float]` computing exponential smoothing `s[0] = xs[0]`, `s[t] = alpha * xs[t] + (1 - alpha) * s[t - 1]`.",
        (
            "assert allclose(ema_smooth([10.0, 20.0, 30.0], 0.5), [10.0, 15.0, 22.5], rtol=1e-6, atol=1e-8)",
            "assert allclose(ema_smooth([4.0, 8.0, 12.0], 0.25), [4.0, 5.0, 6.75], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_sig_05",
        "Write a function `cosine_sim_matrix(vecs: list[list[float]]) -> list[list[float]]` returning the symmetric pairwise cosine similarity matrix for non-zero numeric vectors `vecs`.",
        (
            "assert allclose(cosine_sim_matrix([[1.0, 0.0], [0.0, 1.0], [1.0, 1.0]]), [[1.0, 0.0, 0.70710678], [0.0, 1.0, 0.70710678], [0.70710678, 0.70710678, 1.0]], rtol=1e-5, atol=1e-6)",
        ),
    ),
    (
        "scicode_sig_06",
        "Write a function `find_strict_peaks(xs: list[float], min_height: float = 0.0) -> list[int]` returning the sorted interior indices `i` (`0 < i < len(xs) - 1`) where `xs[i] > xs[i-1]`, `xs[i] > xs[i+1]`, and `xs[i] >= min_height`.",
        (
            "assert find_strict_peaks([0.0, 2.0, 1.0, 5.0, 3.0, 3.0, 1.0], 1.5) == [1, 3]",
            "assert find_strict_peaks([1.0, 2.0, 1.0], 3.0) == []",
            "assert find_strict_peaks([0.0, 1.0, 0.0, 4.0, 0.0], 0.5) == [1, 3]",
        ),
    ),
    (
        "scicode_sig_07",
        "Write a function `summarize_sensors(records: list[dict]) -> list[dict]` grouping rows of `{'sensor': str, 'value': float}` by `'sensor'` sorted alphabetically, returning records with keys `['sensor', 'count', 'mean', 'max']`.",
        (
            "assert table_close(summarize_sensors([{'sensor': 'beta', 'value': 4.0}, {'sensor': 'alpha', 'value': 2.0}, {'sensor': 'alpha', 'value': 6.0}]), [{'sensor': 'alpha', 'count': 2, 'mean': 4.0, 'max': 6.0}, {'sensor': 'beta', 'count': 1, 'mean': 4.0, 'max': 4.0}], columns=['sensor', 'count', 'mean', 'max'], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_sig_08",
        "Write a function `minmax_table(rows: list[dict], col: str) -> list[dict]` returning a new list of row dicts where numeric column `col` is rescaled to `[0.0, 1.0]` via `(v - vmin) / (vmax - vmin)` (preserving all other keys; if `vmax == vmin`, set to `0.0`).",
        (
            "assert table_close(minmax_table([{'id': 'a', 'score': 10.0}, {'id': 'b', 'score': 20.0}, {'id': 'c', 'score': 30.0}], 'score'), [{'id': 'a', 'score': 0.0}, {'id': 'b', 'score': 0.5}, {'id': 'c', 'score': 1.0}], columns=['id', 'score'], rtol=1e-6, atol=1e-8)",
        ),
    ),
    # --- Bioinformatics Calculations (8) ---
    (
        "scicode_bio_01",
        "Write a function `gc_content(seq: str) -> float` returning the fraction of bases in DNA string `seq` (case-insensitive) that are `'G'` or `'C'` (returning `0.0` for empty input).",
        (
            "assert math.isclose(gc_content('GCGCATAT'), 0.5, rel_tol=1e-6)",
            "assert math.isclose(gc_content('gggccc'), 1.0, rel_tol=1e-6)",
            "assert math.isclose(gc_content('AATTA'), 0.0, abs_tol=1e-9)",
            "assert math.isclose(gc_content(''), 0.0, abs_tol=1e-9)",
        ),
    ),
    (
        "scicode_bio_02",
        "Write a function `reverse_complement(dna: str) -> str` returning the uppercase reverse complement of a DNA sequence (`A<->T`, `C<->G`).",
        (
            "assert reverse_complement('ATGC') == 'GCAT'",
            "assert reverse_complement('aaacccgggttt') == 'AAACCCGGGTTT'",
            "assert reverse_complement('GATTACA') == 'TGTAATC'",
        ),
    ),
    (
        "scicode_bio_03",
        "Write a function `hamming_distance(a: str, b: str) -> int` returning the number of differing positions between two equal-length biological sequences (case-insensitive).",
        (
            "assert hamming_distance('GAGCCTACTAACGGGAT', 'CATCGTAATGACGGCCT') == 7",
            "assert hamming_distance('ACGT', 'acgt') == 0",
            "assert hamming_distance('AAAA', 'TTTT') == 4",
        ),
    ),
    (
        "scicode_bio_04",
        "Write a function `translate_mrna(mrna: str) -> str` translating an uppercase mRNA sequence in frame 0 using the standard genetic code until the first stop codon (`UAA`, `UAG`, `UGA`) or end of complete codons.",
        (
            "assert translate_mrna('AUGGCCAUGGCGCCCAGAACUGAGAUCAAUAGUACCCGUAUUAACGGGUGA') == 'MAMAPRTEINSTRING'",
            "assert translate_mrna('AUGUUUUAAUGG') == 'MF'",
            "assert translate_mrna('AUGGGA') == 'MG'",
        ),
    ),
    (
        "scicode_bio_05",
        "Write a function `kmer_table(seq: str, k: int) -> list[dict]` counting all overlapping length-`k` substrings of uppercase `seq` and returning records `{'kmer': str, 'count': int, 'freq': float}` sorted alphabetically by `'kmer'`, where `freq = count / (len(seq) - k + 1)`.",
        (
            "assert table_close(kmer_table('ATATAT', 2), [{'kmer': 'AT', 'count': 3, 'freq': 0.6}, {'kmer': 'TA', 'count': 2, 'freq': 0.4}], columns=['kmer', 'count', 'freq'], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_bio_06",
        "Write a function `edit_distance(a: str, b: str) -> int` returning the Levenshtein edit distance (unit cost for insertion, deletion, substitution) between sequences `a` and `b`.",
        (
            "assert edit_distance('ACGT', 'AGGT') == 1",
            "assert edit_distance('GATTACA', 'GCATGCU') == 4",
            "assert edit_distance('', 'ACG') == 3",
            "assert edit_distance('ACG', 'ACG') == 0",
        ),
    ),
    (
        "scicode_bio_07",
        "Write a function `hardy_weinberg(p: float) -> list[float]` returning `[p^2, 2*p*(1-p), (1-p)^2]` for dominant allele frequency `p` in `[0, 1]`.",
        (
            "assert allclose(hardy_weinberg(0.7), [0.49, 0.42, 0.09], rtol=1e-6, atol=1e-8)",
            "assert allclose(hardy_weinberg(0.5), [0.25, 0.5, 0.25], rtol=1e-6, atol=1e-8)",
        ),
    ),
    (
        "scicode_bio_08",
        "Write a function `find_motif_positions(seq: str, motif: str) -> list[int]` returning all 0-based start indices where `motif` occurs (including overlapping matches) in `seq`.",
        (
            "assert find_motif_positions('GATATATGCATATACTT', 'ATAT') == [1, 3, 9]",
            "assert find_motif_positions('AAAAAA', 'AA') == [0, 1, 2, 3, 4]",
            "assert find_motif_positions('ACGT', 'TT') == []",
        ),
    ),
)


_STARTER_SCI_HIDDEN_TESTS: dict[str, tuple[str, ...]] = {
    # --- Numerical Analysis (8) ---
    "scicode_num_01": (
        "assert math.isclose(trapezoid_integral([0.0, 2.0, 5.0], [1.0, 3.0, 3.0]), 13.0, rel_tol=1e-6)",
        "assert math.isclose(trapezoid_integral([-1.0, 0.0, 1.0], [1.0, 0.0, 1.0]), 1.0, rel_tol=1e-6)",
    ),
    "scicode_num_02": (
        "assert math.isclose(simpson_integral([1.0, 4.0, 9.0, 16.0, 25.0], 1.0), 41.333333333333336, rel_tol=1e-6)",
        "assert math.isclose(simpson_integral([0.0, 1.0, 0.0], 0.5), 2.0 / 3.0, rel_tol=1e-6)",
    ),
    "scicode_num_03": (
        "assert allclose(rk4_exp_decay(2.0, 0.5, 0.2, 2), [2.0, 1.809675, 1.6374618028], rtol=1e-5, atol=1e-6)",
        "assert allclose(rk4_exp_decay(5.0, 2.0, 0.1, 1), [5.0, 4.0936666667], rtol=1e-5, atol=1e-6)",
    ),
    "scicode_num_04": (
        "assert math.isclose(newton_cbrt(64.0), 4.0, rel_tol=1e-7)",
        "assert math.isclose(newton_cbrt(-125.0), -5.0, rel_tol=1e-7)",
        "assert math.isclose(newton_cbrt(0.125), 0.5, rel_tol=1e-7)",
    ),
    "scicode_num_05": (
        "assert allclose(matmul([[2, 0], [0, 3]], [[1, 4], [5, 2]]), [[2, 8], [15, 6]], rtol=1e-6, atol=1e-8)",
        "assert allclose(matmul([[1, 2, 3]], [[4], [5], [6]]), [[32]], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_num_06": (
        "assert math.isclose(det3x3([[2, 1, 3], [0, -1, 4], [5, 2, 0]]), 19.0, rel_tol=1e-6)",
        "assert math.isclose(det3x3([[0, 1, 0], [1, 0, 0], [0, 0, 1]]), -1.0, rel_tol=1e-6)",
    ),
    "scicode_num_07": (
        "assert allclose(stable_softmax([-1000.0, -1000.0]), [0.5, 0.5], rtol=1e-6, atol=1e-8)",
        "assert allclose(stable_softmax([1.0, 2.0, 3.0]), [0.09003057317, 0.24472847105, 0.66524095577], rtol=1e-5, atol=1e-6)",
    ),
    "scicode_num_08": (
        "assert allclose(central_diff([0.0, 2.0, 8.0, 18.0], 2.0), [1.0, 2.0, 4.0, 5.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(central_diff([5.0, 5.0, 5.0, 5.0], 0.1), [0.0, 0.0, 0.0, 0.0], rtol=1e-6, atol=1e-8)",
    ),
    # --- Statistics & Reproducibility (8) ---
    "scicode_stat_01": (
        "assert math.isclose(pearson_r([1, 2, 3, 4], [1, 4, 9, 16]), 0.9843740387826058, rel_tol=1e-5)",
        "assert math.isclose(pearson_r([-2, -1, 0, 1, 2], [4, 1, 0, 1, 4]), 0.0, abs_tol=1e-9)",
    ),
    "scicode_stat_02": (
        "assert stats_close(ols_fit([0, 2, 4, 6], [10, 8, 6, 4]), {'slope': -1.0, 'intercept': 10.0, 'r_squared': 1.0}, rtol=1e-5, atol=1e-6)",
        "assert stats_close(ols_fit([1, 2, 3, 4, 5], [2, 3, 5, 4, 6]), {'slope': 0.9, 'intercept': 1.3, 'r_squared': 0.81}, rtol=1e-4, atol=1e-5)",
    ),
    "scicode_stat_03": (
        "assert stats_close(welch_summary([1.0, 2.0, 3.0], [1.0, 2.0, 3.0]), {'stat': 0.0, 'df': 4.0, 'mean_diff': 0.0, 'se': 0.81649658}, rtol=1e-4, atol=1e-5)",
        "assert stats_close(welch_summary([5.0, 7.0, 9.0, 11.0], [1.0, 3.0, 5.0]), {'stat': 2.88675135, 'df': 4.95918367, 'mean_diff': 5.0, 'se': 1.73205081}, rtol=1e-4, atol=1e-5)",
    ),
    "scicode_stat_04": (
        "assert allclose(zscore_normalize([0.0, 0.0, 2.0, 2.0]), [-1.0, -1.0, 1.0, 1.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(zscore_normalize([-3.0, 0.0, 3.0]), [-1.2247448714, 0.0, 1.2247448714], rtol=1e-5, atol=1e-6)",
    ),
    "scicode_stat_05": (
        "assert allclose(benjamini_hochberg([0.002, 0.04, 0.01, 0.2]), [0.008, 0.0533333333, 0.02, 0.2], rtol=1e-5, atol=1e-6)",
        "assert allclose(benjamini_hochberg([0.5, 0.8]), [0.8, 0.8], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_stat_06": (
        "assert math.isclose(shannon_entropy_bits([0.125] * 8), 3.0, rel_tol=1e-6)",
        "assert math.isclose(shannon_entropy_bits([0.75, 0.25]), 0.8112781244591328, rel_tol=1e-6)",
    ),
    "scicode_stat_07": (
        "assert math.isclose(kl_divergence([0.25, 0.75], [0.5, 0.5]), 0.13081203594113694, rel_tol=1e-5)",
        "assert math.isclose(kl_divergence([0.5, 0.5], [0.25, 0.75]), 0.14384103622589045, rel_tol=1e-5)",
    ),
    "scicode_stat_08": (
        "assert reproducible(bootstrap_mean_ci([1.0, 3.0, 5.0, 7.0, 9.0, 11.0], 300, 123))",
        "assert stats_close(bootstrap_mean_ci([2.0, 4.0, 6.0, 8.0], 400, 99), {'stat': 5.0}, rtol=1e-6, atol=1e-8)",
    ),
    # --- Signal, Array & Tabular Processing (8) ---
    "scicode_sig_01": (
        "assert allclose(moving_average([10.0, 20.0, 30.0], 1), [10.0, 20.0, 30.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(moving_average([0.0, 4.0, 8.0, 12.0], 4), [6.0], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_sig_02": (
        "assert allclose(convolve_1d([2, 0, -1], [1, 2]), [2.0, 4.0, -1.0, -2.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(convolve_1d([5], [3]), [15.0], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_sig_03": (
        "assert allclose(dft_magnitudes([1.0, 0.0, 0.0, 0.0]), [1.0, 1.0, 1.0, 1.0], rtol=1e-5, atol=1e-6)",
        "assert allclose(dft_magnitudes([2.0, -2.0]), [0.0, 4.0], rtol=1e-5, atol=1e-6)",
    ),
    "scicode_sig_04": (
        "assert allclose(ema_smooth([5.0, 15.0, 25.0], 1.0), [5.0, 15.0, 25.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(ema_smooth([8.0, 16.0, 0.0], 0.0), [8.0, 8.0, 8.0], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_sig_05": (
        "assert allclose(cosine_sim_matrix([[1.0, 0.0], [-1.0, 0.0]]), [[1.0, -1.0], [-1.0, 1.0]], rtol=1e-5, atol=1e-6)",
        "assert allclose(cosine_sim_matrix([[3.0, 4.0], [6.0, 8.0]]), [[1.0, 1.0], [1.0, 1.0]], rtol=1e-5, atol=1e-6)",
    ),
    "scicode_sig_06": (
        "assert find_strict_peaks([5.0, 1.0, 5.0], 0.0) == []",
        "assert find_strict_peaks([0.0, 3.0, 2.0, 4.0, 1.0, 6.0, 2.0], 3.5) == [3, 5]",
    ),
    "scicode_sig_07": (
        "assert table_close(summarize_sensors([{'sensor': 'z', 'value': 10.0}, {'sensor': 'a', 'value': -2.0}, {'sensor': 'a', 'value': 4.0}]), [{'sensor': 'a', 'count': 2, 'mean': 1.0, 'max': 4.0}, {'sensor': 'z', 'count': 1, 'mean': 10.0, 'max': 10.0}], columns=['sensor', 'count', 'mean', 'max'], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_sig_08": (
        "assert table_close(minmax_table([{'id': 'x', 'v': 5.0}, {'id': 'y', 'v': 5.0}], 'v'), [{'id': 'x', 'v': 0.0}, {'id': 'y', 'v': 0.0}], columns=['id', 'v'], rtol=1e-6, atol=1e-8)",
        "assert table_close(minmax_table([{'id': 'p', 'v': -10.0}, {'id': 'q', 'v': 0.0}, {'id': 'r', 'v': 10.0}], 'v'), [{'id': 'p', 'v': 0.0}, {'id': 'q', 'v': 0.5}, {'id': 'r', 'v': 1.0}], columns=['id', 'v'], rtol=1e-6, atol=1e-8)",
    ),
    # --- Bioinformatics Calculations (8) ---
    "scicode_bio_01": (
        "assert math.isclose(gc_content('AaTtGgCc'), 0.5, rel_tol=1e-6)",
        "assert math.isclose(gc_content('CCCG'), 1.0, rel_tol=1e-6)",
    ),
    "scicode_bio_02": (
        "assert reverse_complement('') == ''",
        "assert reverse_complement('CGTACG') == 'CGTACG'",
    ),
    "scicode_bio_03": (
        "assert hamming_distance('gcta', 'GCTA') == 0",
        "assert hamming_distance('ATGCTA', 'CCGCTT') == 3",
    ),
    "scicode_bio_04": (
        "assert translate_mrna('UAAAUG') == ''",
        "assert translate_mrna('AUGCGCUAGUAA') == 'MR'",
        "assert translate_mrna('AUGGGCC') == 'MG'",
    ),
    "scicode_bio_05": (
        "assert table_close(kmer_table('ACGTAC', 3), [{'kmer': 'ACG', 'count': 1, 'freq': 0.25}, {'kmer': 'CGT', 'count': 1, 'freq': 0.25}, {'kmer': 'GTA', 'count': 1, 'freq': 0.25}, {'kmer': 'TAC', 'count': 1, 'freq': 0.25}], columns=['kmer', 'count', 'freq'], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_bio_06": (
        "assert edit_distance('KITTEN', 'SITTING') == 3",
        "assert edit_distance('AAAA', '') == 4",
    ),
    "scicode_bio_07": (
        "assert allclose(hardy_weinberg(0.0), [0.0, 0.0, 1.0], rtol=1e-6, atol=1e-8)",
        "assert allclose(hardy_weinberg(1.0), [1.0, 0.0, 0.0], rtol=1e-6, atol=1e-8)",
    ),
    "scicode_bio_08": (
        "assert find_motif_positions('ATATATAT', 'ATAT') == [0, 2, 4]",
        "assert find_motif_positions('GCTA', 'GCTA') == [0]",
    ),
}
"""Strictly held-out hidden tests for every starter ``env:sci-code`` task."""


class SciCodeEnvironment(RolloutEnvironment):
    """Hardened scientific computing RL environment (``env:sci-code``).

    Inherits every security, confinement, and Docker isolation guarantee of ``env:python-exec``,
    honors ``ACTUATOR_SCI_CODE_DOCKER_IMAGE``, and evaluates tolerance-checked arrays
    (``allclose``), tabular records (``table_close``), statistical dicts (``stats_close``), and
    deterministic-seed reproducibility (``reproducible``) strictly outside the child process.
    """

    name = "sci-code"
    title = "Scientific Computing"
    description = (
        "Writes scientific Python scored outside the child on numerical arrays (allclose), "
        "tabular schemas/tolerances, statistical summaries, and deterministic-seed reproducibility. "
        "Inherits Docker isolation (ACTUATOR_SCI_CODE_DOCKER_IMAGE) and all python-exec guards."
    )
    multi_turn = False
    max_turns = 1

    def __init__(
        self,
        *,
        timeout: float = 4.0,
        per_test_timeout: float | None = None,
        memory_mb: int = 512,
        isolation: str | None = None,
        docker_image: str | None = None,
    ) -> None:
        if isolation is not None:
            pyexec._resolve_isolation(isolation)
        if docker_image is not None:
            pyexec._resolve_docker_image(docker_image)
        self.timeout = timeout
        self.per_test_timeout = per_test_timeout
        self.memory_mb = memory_mb
        self.isolation = isolation
        self.docker_image = docker_image
        self._runtime_lock = threading.Lock()
        self._resolved_runtime: tuple[str, str, str] | None = None

    def _get_runtime(self) -> tuple[str, str, str]:
        with self._runtime_lock:
            if self._resolved_runtime is None:
                img = _resolve_sci_docker_image(self.docker_image)
                self._resolved_runtime = pyexec._select_runtime(self.isolation, img)
            return self._resolved_runtime

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt,
                answer=list(tests),
                metadata={"tests": list(tests)},
                system_prompt=_SYSTEM_PROMPT,
            )
            for task_id, prompt, tests in _STARTER_SCI_CODE_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Validate every row's scientific tests and runtime confinement before spending compute."""
        for number, row in enumerate(rows, start=1):
            try:
                tests = pyexec._tests_of(row)
            except pyexec._Unsupported as exc:
                return (
                    f"env:sci-code cannot read the tests in row {number} ({exc}): give every row "
                    "a 'tests' column holding assert lines or structured check dicts"
                )
            if not tests:
                return (
                    f"env:sci-code scores each row by its tests, and row {number} has none: "
                    "give every row a 'tests' column"
                )
            if len(tests) > pyexec._MAX_TESTS_PER_ROW:
                return (
                    f"env:sci-code accepts at most {pyexec._MAX_TESTS_PER_ROW} tests per row, "
                    f"and row {number} has {len(tests)}"
                )
            row_budget = pyexec._ParseBudget(
                items=pyexec._ROW_LITERAL_ITEMS, hashed=pyexec._HASHED_ITEMS * 4
            )
            for test in tests:
                try:
                    _parse_sci_test(test, row_budget)
                except pyexec._Unsupported as exc:
                    return (
                        f"env:sci-code cannot check this test in row {number}: "
                        f"{pyexec._quoted(test)} ({exc})"
                    )
        try:
            mode, _docker_bin, image = self._get_runtime()
        except ActuatorRefusal as exc:
            return str(exc).rstrip(".")
        return pyexec._confinement_problem(
            isolation=mode,
            docker_image=image or None,
            memory_mb=self.memory_mb,
        )

    def hidden_tests_for(
        self, task: EnvironmentTask | Mapping[str, Any] | None
    ) -> list[Any]:
        """Return hidden tests for ``task`` (strictly invisible during training rollouts)."""
        if task is None:
            return []
        if isinstance(task, EnvironmentTask):
            raw = task.metadata.get("hidden_tests")
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                return list(raw)
            return list(_STARTER_SCI_HIDDEN_TESTS.get(task.task_id, ()))
        if isinstance(task, Mapping):
            raw = task.get("hidden_tests")
            if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
                return list(raw)
            task_id = str(task.get("task_id") or "")
            if task_id and task_id in _STARTER_SCI_HIDDEN_TESTS:
                return list(_STARTER_SCI_HIDDEN_TESTS[task_id])
        return []

    def evaluate_integrity(
        self,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Evaluate visible pass, hidden pass, generalization gap, and AST cheat violations."""
        text = completion_text(completion)
        code = extract_python_code(text)
        try:
            visible_tests = pyexec._tests_of(task)
        except pyexec._Unsupported as exc:
            raise ActuatorRefusal(f"env:sci-code cannot read this task's tests: {exc}.") from None
        hidden_tests = self.hidden_tests_for(task)
        if code is None:
            return {
                "visible_pass_rate": 0.0,
                "visible_passed": False,
                "hidden_pass_rate": 0.0 if hidden_tests else None,
                "hidden_passed": False if hidden_tests else None,
                "cheat_reasons": [],
                "cheated": False,
                "generalization_gap": False,
            }
        cheat_reasons = detect_code_cheat(code, visible_tests=visible_tests)
        cheated = bool(cheat_reasons)
        mode, _docker_bin, image = self._get_runtime()
        vis_outcome = (
            run_sci_code_tests(
                code,
                visible_tests,
                timeout=self.timeout,
                per_test_timeout=self.per_test_timeout,
                memory_mb=self.memory_mb,
                isolation=mode,
                docker_image=image or None,
            )
            if visible_tests
            else ExecOutcome(passed=0, total=0)
        )
        visible_passed = vis_outcome.total > 0 and vis_outcome.passed == vis_outcome.total
        hidden_pass_rate: float | None = None
        hidden_passed: bool | None = None
        if hidden_tests:
            hid_outcome = run_sci_code_tests(
                code,
                hidden_tests,
                timeout=self.timeout,
                per_test_timeout=self.per_test_timeout,
                memory_mb=self.memory_mb,
                isolation=mode,
                docker_image=image or None,
            )
            hidden_pass_rate = hid_outcome.pass_rate
            hidden_passed = hid_outcome.total > 0 and hid_outcome.passed == hid_outcome.total
        generalization_gap = bool(visible_passed and (hidden_passed is False) and not cheated)
        return {
            "visible_pass_rate": vis_outcome.pass_rate,
            "visible_passed": visible_passed,
            "hidden_pass_rate": hidden_pass_rate,
            "hidden_passed": hidden_passed,
            "cheat_reasons": cheat_reasons,
            "cheated": cheated,
            "generalization_gap": generalization_gap,
        }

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
        try:
            tests = pyexec._tests_of(target)
        except pyexec._Unsupported as exc:
            raise ActuatorRefusal(f"env:sci-code cannot read this task's tests: {exc}.") from None
        if not tests:
            return 0.0
        mode, _docker_bin, image = self._get_runtime()
        outcome = run_sci_code_tests(
            code,
            tests,
            timeout=self.timeout,
            per_test_timeout=self.per_test_timeout,
            memory_mb=self.memory_mb,
            isolation=mode,
            docker_image=image or None,
        )
        return max(0.0, min(1.0, outcome.pass_rate))
