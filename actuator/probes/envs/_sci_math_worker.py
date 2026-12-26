"""SymPy equivalence check for ``env:sci-math``, also run as its own process."""

from __future__ import annotations

import contextlib
import json
import math
import sys
from collections.abc import Sequence
from typing import Any

_BUILDERS = ("Symbol", "Integer", "Float", "Rational", "Pow", "Add", "Mul")


def check_sympy_equivalent(
    pred: str,
    gold: str,
    variables: Sequence[str],
    functions: Sequence[str],
    rel_tol: float,
    abs_tol: float,
) -> bool:
    import sympy  # noqa: PLC0415
    from sympy.parsing.sympy_parser import parse_expr  # noqa: PLC0415

    renamed = {"ln": sympy.log, "abs": sympy.Abs, "e": sympy.E, "pi": sympy.pi}
    known: dict[str, Any] = {
        **{name: getattr(sympy, name) for name in functions if name not in renamed},
        **renamed,
        **{name: sympy.Symbol(name, real=True, positive=True) for name in variables},
    }
    builders = {"__builtins__": {}, **{name: getattr(sympy, name) for name in _BUILDERS}}
    left, right = (parse_expr(text, known, global_dict=builders) for text in (pred, gold))
    difference = left - right
    if difference == 0:
        return True
    free = sorted(left.free_symbols | right.free_symbols, key=lambda s: s.name)
    agreed = 0
    for trial in range(5):
        point = {symbol: 1.37 + 0.59 * i + 0.83 * trial for i, symbol in enumerate(free)}
        try:
            a, b = (complex(side.subs(point).evalf()) for side in (left, right))
        except (TypeError, ValueError, ArithmeticError):
            continue
        if abs(a.imag) > 1e-6 or abs(b.imag) > 1e-6:
            return False
        if not (math.isfinite(a.real) and math.isfinite(b.real)):
            continue
        if not math.isclose(a.real, b.real, rel_tol=max(rel_tol, 1e-4), abs_tol=max(abs_tol, 1e-5)):
            return False
        agreed += 1
    return sympy.expand(difference) == 0 or sympy.simplify(difference) == 0 or agreed >= 4


def _limit_resources() -> None:
    import resource  # noqa: PLC0415

    limits = {resource.RLIMIT_CPU: 5}
    if sys.platform.startswith("linux"):
        limits[resource.RLIMIT_AS] = 1024**3
    for kind, value in limits.items():
        hard = resource.getrlimit(kind)[1]
        cap = value if hard == resource.RLIM_INFINITY else min(value, hard)
        resource.setrlimit(kind, (cap, cap))


if __name__ == "__main__":
    with contextlib.suppress(ImportError, OSError, ValueError):
        _limit_resources()
    print(json.dumps(bool(check_sympy_equivalent(*json.load(sys.stdin)))))
