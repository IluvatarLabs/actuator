"""Isolated SymPy equivalence worker for ``env:sci-math`` (zero torch/sympy at module import)."""

from __future__ import annotations

import contextlib
import json
import math
import os
import sys
from collections.abc import Sequence
from typing import Any


def _apply_rlimits() -> None:
    if os.name != "posix":
        return
    with contextlib.suppress(ImportError, OSError, ValueError):
        import resource  # noqa: PLC0415

        def _cap(kind: int, value: int) -> None:
            _soft, hard = resource.getrlimit(kind)
            cap_val = value if hard in (-1, resource.RLIM_INFINITY) else min(value, hard)
            resource.setrlimit(kind, (cap_val, cap_val))

        _cap(resource.RLIMIT_CPU, 5)
        if sys.platform.startswith("linux"):
            _cap(resource.RLIMIT_AS, 1024 * 1024 * 1024)


def check_sympy_equivalent(
    pred_expr: str,
    gold_expr: str,
    var_names: Sequence[str],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    """Parse and compare ``pred_expr`` vs ``gold_expr`` with SymPy using strict safe dicts."""
    import sympy  # noqa: PLC0415
    from sympy.parsing.sympy_parser import parse_expr  # noqa: PLC0415

    safe_globals: dict[str, Any] = {
        "__builtins__": {},
        "Symbol": sympy.Symbol,
        "Integer": sympy.Integer,
        "Float": sympy.Float,
        "Rational": sympy.Rational,
        "Pow": sympy.Pow,
        "Add": sympy.Add,
        "Mul": sympy.Mul,
    }
    safe_locals: dict[str, Any] = {
        "pi": sympy.pi,
        "e": sympy.E,
        "sin": sympy.sin,
        "cos": sympy.cos,
        "tan": sympy.tan,
        "asin": sympy.asin,
        "acos": sympy.acos,
        "atan": sympy.atan,
        "sinh": sympy.sinh,
        "cosh": sympy.cosh,
        "tanh": sympy.tanh,
        "exp": sympy.exp,
        "log": sympy.log,
        "ln": sympy.log,
        "sqrt": sympy.sqrt,
        "abs": sympy.Abs,
        "cbrt": sympy.cbrt,
        "sec": sympy.sec,
        "csc": sympy.csc,
        "cot": sympy.cot,
    }
    for name in var_names:
        safe_locals[name] = sympy.Symbol(name, real=True, positive=True)

    p_sym = parse_expr(pred_expr, local_dict=safe_locals, global_dict=safe_globals, evaluate=True)
    g_sym = parse_expr(gold_expr, local_dict=safe_locals, global_dict=safe_globals, evaluate=True)
    diff = p_sym - g_sym
    if diff == 0:
        return True

    free = sorted(p_sym.free_symbols | g_sym.free_symbols, key=lambda s: s.name)
    checked = 0
    for trial in range(5):
        subs = {sym: 1.37 + 0.59 * idx + 0.83 * trial for idx, sym in enumerate(free)}
        try:
            pv = complex(p_sym.subs(subs).evalf())
            gv = complex(g_sym.subs(subs).evalf())
        except (TypeError, ValueError, ZeroDivisionError, OverflowError, ArithmeticError):
            continue
        if abs(pv.imag) > 1e-6 or abs(gv.imag) > 1e-6:
            return False
        if not (math.isfinite(pv.real) and math.isfinite(gv.real)):
            continue
        checked += 1
        if not math.isclose(
            pv.real, gv.real, rel_tol=max(rel_tol, 1e-4), abs_tol=max(abs_tol, 1e-5)
        ):
            return False

    if sympy.expand(diff) == 0:
        return True
    if sympy.simplify(diff) == 0:
        return True
    return checked >= 4


def _main() -> None:
    _apply_rlimits()
    payload = json.loads(sys.stdin.read())
    try:
        matched = check_sympy_equivalent(
            payload["pred"],
            payload["gold"],
            payload["vars"],
            float(payload["rel_tol"]),
            float(payload["abs_tol"]),
        )
    except Exception as exc:
        sys.stderr.write(f"sympy worker error: {exc}\n")
        matched = False
    print(json.dumps({"matched": bool(matched)}))


if __name__ == "__main__":
    _main()
