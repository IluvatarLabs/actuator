"""Built-in ``sci-code`` RL environment: arrays, tables, statistics, and reproducible randomness."""

from __future__ import annotations

import ast
import math
import os
from collections.abc import Callable, Mapping, Sequence
from typing import Any

from actuator.probes.envs._python_exec_ast import (
    MAX_TEST_CHARS,
    Budget,
    Check,
    Unsupported,
    assert_line,
    expression,
    is_plain,
    literal,
    parse_each,
    parse_test,
)
from actuator.probes.envs.base import RolloutEnvironment
from actuator.probes.envs.python_exec import PythonExecEnvironment

SCI_CODE_DOCKER_IMAGE_ENV = "ACTUATOR_SCI_CODE_DOCKER_IMAGE"
_TOL = {"rtol", "atol", "rel_tol", "abs_tol"}
_KINDS = {
    "allclose": ("allclose", {*_TOL, "equal_nan"}),
    "table_close": ("table", {*_TOL, "columns", "order_sensitive"}),
    "stats_close": ("stats", {*_TOL, "strict_keys"}),
    "reproducible": ("reproducible", {*_TOL, "expected"}),
}
_Close = Callable[[Any, Any], bool]


def _is_real(v: Any) -> bool:
    return isinstance(v, (int, float)) and not isinstance(v, bool)


def _near(rtol: float, atol: float, *, equal_nan: bool = False) -> _Close:
    def near(a: Any, b: Any) -> bool:
        if not (_is_real(a) and _is_real(b)):
            return False
        if math.isnan(a) or math.isnan(b):
            return equal_nan and math.isnan(a) and math.isnan(b)
        return a == b if math.isinf(a) or math.isinf(b) else abs(a - b) <= atol + rtol * abs(b)

    return near


def _alike(got: Any, want: Any, near: _Close | None, *, nums_only: bool = False) -> bool:
    if near is None:
        if type(got) is not type(want):
            return False
        if isinstance(got, float) and math.isnan(got):
            return math.isnan(want)
    elif _is_real(want):
        return near(got, want)
    if isinstance(want, (list, tuple)):
        same_t = near is not None or type(got) is type(want)
        return (
            isinstance(got, (list, tuple))
            and same_t
            and len(got) == len(want)
            and all(_alike(g, w, near, nums_only=nums_only) for g, w in zip(got, want))
        )
    if nums_only:
        return False
    if isinstance(want, dict):
        return (
            isinstance(got, dict)
            and got.keys() == want.keys()
            and all(_alike(got[k], want[k], near) for k in want)
        )
    return type(got) is type(want) and got == want


def _rows(table: Any) -> list[dict[str, Any]] | None:
    if isinstance(table, (list, tuple)):
        ok = all(isinstance(r, dict) and all(isinstance(k, str) for k in r) for r in table)
        return list(table) if ok else None
    if not isinstance(table, dict):
        return None
    ok = all(isinstance(k, str) and isinstance(v, (list, tuple)) for k, v in table.items())
    if not ok or len({len(v) for v in table.values()}) != 1:
        return None
    return [dict(zip(table, row, strict=True)) for row in zip(*table.values(), strict=True)]


def _same_table(got: Any, want: Any, near: _Close, cols: Any, *, ordered: bool) -> bool:
    left = _rows(got)
    if left is None or len(left) != len(want):
        return False
    if cols is not None and any(row.keys() != set(cols) for row in left):
        return False

    def same(row: Mapping[str, Any], target: Mapping[str, Any]) -> bool:
        keys = target if cols is None else cols
        return row.keys() == set(keys) and all(_alike(row[k], target[k], near) for k in keys)

    if ordered:
        return all(map(same, left, want))
    for target in want:
        hit = next((i for i, row in enumerate(left) if same(row, target)), None)
        if hit is None:
            return False
        del left[hit]
    return True


def _same_statistics(got: Any, want: Mapping[str, Any], near: _Close, *, strict: bool) -> bool:
    if not isinstance(got, dict) or (strict and got.keys() != want.keys()):
        return False
    if "p_value" in got:
        p = got["p_value"]
        if not (_is_real(p) and math.isfinite(p) and 0.0 <= p <= 1.0):
            return False
    if "ci_low" in got and "ci_high" in got:
        lo = got["ci_low"]
        hi = got["ci_high"]
        if not (_is_real(lo) and _is_real(hi) and math.isfinite(lo) and math.isfinite(hi)):
            return False
        if lo > hi + 1e-12:
            return False
    for k, w in want.items():
        if k not in got or not _alike(got[k], w, near):
            return False
        if _is_real(w) and not (_is_real(got[k]) and math.isfinite(got[k])):
            return False
    return True


def _check(kind: str, source: str, opts: Mapping[str, Any], budget: Budget) -> Check:
    if kind not in ("allclose", "table", "stats", "reproducible"):
        raise Unsupported(f"unknown structured test kind {kind!r}")
    wide = kind == "stats"
    rtol = float(opts.get("rtol", opts.get("rel_tol", 1e-4 if wide else 1e-5)))
    atol = float(opts.get("atol", opts.get("abs_tol", 1e-6 if wide else 1e-8)))
    near = _near(rtol, atol, equal_nan=bool(opts.get("equal_nan", False)))
    if "expected" not in opts and kind != "reproducible":
        raise Unsupported(f"{kind} test requires 'expected'")
    want = opts.get("expected")
    budget.weigh(want)
    if kind == "allclose":
        return Check((source,), lambda got: _alike(got, want, near, nums_only=True))
    if kind == "reproducible":
        any_val = "expected" not in opts
        return Check(
            (source, source), lambda a, b: _alike(a, b, None) and (any_val or _alike(a, want, near))
        )
    if kind == "table":
        rows = _rows(want)
        if rows is None:
            raise Unsupported("table_close expected value must be a list of dicts or columnar dict")
        cols = None if opts.get("columns") is None else [str(n) for n in opts["columns"]]
        ordered = bool(opts.get("order_sensitive", True))
        return Check((source,), lambda got: _same_table(got, rows, near, cols, ordered=ordered))
    if not isinstance(want, Mapping):
        raise Unsupported("stats_close expected value must be a written-out dict")
    strict = bool(opts.get("strict_keys", False))
    return Check((source,), lambda got: _same_statistics(got, want, near, strict=strict))


def _from_call(name: str, call: ast.Call, budget: Budget) -> Check:
    if any(isinstance(a, ast.Starred) for a in call.args) or any(
        k.arg is None for k in call.keywords
    ):
        raise Unsupported(f"{name} does not accept starred arguments")
    kind, allowed = _KINDS[name]
    opts = {str(k.arg): literal(k.value, budget) for k in call.keywords}
    if any(not is_plain(v) for v in opts.values()) or opts.keys() - allowed:
        raise Unsupported(f"{name} has invalid or unsupported keyword argument(s)")
    ok_arity = len(call.args) in (1, 2) if name == "reproducible" else len(call.args) == 2
    if not ok_arity:
        raise Unsupported(f"{name} received wrong number of positional arguments")
    if len(call.args) == 2:
        opts["expected"] = literal(call.args[1], budget)
        if not is_plain(opts["expected"]):
            raise Unsupported(f"{name} second argument must be a written-out plain value")
    return _check(kind, expression(call.args[0]), opts, budget)


def parse_sci_test(test: Any, budget: Budget) -> Check:
    if not isinstance(test, Mapping):
        node = assert_line(str(test))
        fn = node.func if isinstance(node, ast.Call) else None
        name = ""
        if isinstance(fn, ast.Name) and fn.id in _KINDS:
            name = fn.id
        elif isinstance(fn, ast.Attribute) and getattr(fn.value, "id", "") in ("np", "numpy"):
            name = fn.attr if fn.attr in _KINDS else ""
        return _from_call(name, node, budget) if name else parse_test(test, budget)
    source = str(test.get("expr") or "").strip()
    if not source or len(source) > MAX_TEST_CHARS:
        raise Unsupported("test expression must be a non-empty Python expression within size limit")
    try:
        source = expression(ast.parse(source, mode="eval").body)
    except Unsupported:
        raise
    except (SyntaxError, ValueError, RecursionError, MemoryError):
        raise Unsupported("test expression is not a valid Python expression") from None
    kind = str(test.get("kind") or "").strip().lower()
    drop_exp = kind == "reproducible" and test.get("expected") is None
    opts = {k: v for k, v in test.items() if k != "expected" or not drop_exp}
    return _check(kind, source, opts, budget)


class SciCodeEnvironment(PythonExecEnvironment):
    name = "sci-code"
    title = "Scientific Computing"
    description = (
        "Writes scientific Python scored outside the child on arrays (allclose), tables, "
        "statistics, and deterministic reproducibility. Inherits Docker isolation and guards."
    )
    pack = "sci_code"
    _default_timeout = 4.0
    _tables = True
    tests_hint = "a 'tests' column holding assert lines or structured check dicts"
    no_tests_hint = "a 'tests' column"
    forms_hint = ""
    reference = RolloutEnvironment.reference

    def __init__(self, *, docker_image: str | None = None, **given: Any) -> None:
        image = docker_image or os.environ.get(SCI_CODE_DOCKER_IMAGE_ENV, "").strip() or None
        super().__init__(docker_image=image, **given)

    def parse(self, test: Any, budget: Budget) -> Check:
        return parse_sci_test(test, budget)

    def parse_all(self, tests: Sequence[Any]) -> Sequence[Check]:
        return parse_each(tests, parse_sci_test)
