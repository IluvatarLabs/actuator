"""Built-in ``sci-math`` RL environment: scientific math, calculus, formulas, and SI units."""

from __future__ import annotations

import ast
import functools
import importlib.util
import json
import logging
import math
import operator
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs import _core_envs as _core
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    require_science_addon,
    task_fields,
)
from actuator.probes.packs._loader import load_env_pack

_LOG = logging.getLogger(__name__)
MAX_EXPR_CHARS = 512
_MODES = ("auto", "numeric", "symbolic", "quantity")
_ASSIGNED = re.compile(r"^(?:[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_,\s]+\))?)\s*=\s*")
_FORBIDDEN = re.compile(
    "__|import|eval|exec|open|getattr|setattr|delattr|globals|locals|compile|builtins|lambda|;"
)
_FOLDING = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_FUNCTIONS: dict[str, Callable[..., float]] = {
    **{
        n: getattr(math, n)
        for n in (
            "sin",
            "cos",
            "tan",
            "asin",
            "acos",
            "atan",
            "sinh",
            "cosh",
            "tanh",
            "exp",
            "log",
            "sqrt",
        )
    },
    "ln": math.log,
    "abs": abs,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "sec": lambda x: 1.0 / math.cos(x),
    "csc": lambda x: 1.0 / math.sin(x),
    "cot": lambda x: 1.0 / math.tan(x),
}
_KNOWN = frozenset({*_FUNCTIONS, *_core.CONSTANTS})
_TEN_POWER = r"\s*(?:\*|x|×)\s*10\s*(?:\*\*|\^)\s*[({]?[+-]?\d+[)}]?"
_MANTISSA = re.compile(rf"[+-]?(\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+|{_TEN_POWER})?")
_QUANTITY = re.compile(
    rf"\s*([+-]?(?:\d{{1,3}}(?:,\d{{3}})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?(?:{_TEN_POWER})?)\s*(.*?)\s*"
)
_UNIT_CHARS = re.compile(r"^[A-Za-z0-9_*/^().\-\s%°µμΩ]+$")
_UNIT_WORDS = {
    **dict.fromkeys(_core.LATEX_SPACING, " "),
    "\\cdot": "*",
    "·": "*",
    "×": "*",
    "\u2212": "-",
    "{": "(",
    "}": ")",
    "^": "**",
    "\\mu": "u",
    "µ": "u",
    "μ": "u",
    "\\Omega": "ohm",
    "Ω": "ohm",
    "Å": "angstrom",
    "°C": "degC",
    "°F": "degF",
    "°": "deg",
}
_WORKER = Path(__file__).with_name("_sci_math_worker.py")
_normalized = functools.partial(_core.normalize_latex, functions=frozenset(_FUNCTIONS))


@dataclass(frozen=True)
class SciMathOutcome:
    matched: bool
    reward: float
    mode: str
    predicted: str | None
    reason: str = ""


class _TimedOut(BaseException):
    pass


def _require_sympy() -> None:
    if importlib.util.find_spec("sympy") is None:
        raise require_science_addon("sci-math", "sympy", "symbolic equivalence verification")


@functools.lru_cache(maxsize=1)
def _units() -> Any:
    try:
        import pint  # noqa: PLC0415
    except ImportError as exc:
        raise require_science_addon("sci-math", "pint", "dimensional/unit verification") from exc
    return pint.UnitRegistry()


def _check_nesting(expr: str) -> None:
    depth = 0
    for ch in expr:
        depth += (ch in "([{") - (ch in ")]}")
        if depth > 24 or depth < 0:
            raise ValueError("expression nesting depth exceeded or unbalanced")
    if depth:
        raise ValueError("unbalanced delimiters")


def _pow_depth(node: ast.AST) -> int:
    return max(map(_pow_depth, ast.iter_child_nodes(node)), default=0) + int(
        isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow)
    )


def _fold_const(
    node: ast.AST, *, limit: float = 1e12, names: Any = _core.CONSTANTS
) -> float | None:
    try:
        val = _core.evaluate(node, names, operators=_FOLDING, functions={})
    except ZeroDivisionError as exc:
        raise ValueError("division by zero in constant expression") from exc
    except (ValueError, OverflowError):
        return None
    if not math.isfinite(val) or abs(val) > limit:
        raise ValueError("constant magnitude exceeds safe bound")
    return val


def _check_power(node: ast.BinOp, *, max_pow: float = 20, unit: bool = False) -> None:
    if _pow_depth(node.right) > 0 or _pow_depth(node) > 2:
        raise ValueError("nested exponentiation towers are forbidden")
    power = _fold_const(node.right, names={} if unit else _core.CONSTANTS)
    if unit:
        if _pow_depth(node.left) > 0 or power is None or abs(power) > max_pow:
            raise ValueError("unit exponent exceeds safe bound")
        return
    base = _fold_const(node.left, limit=1e100)
    if power is None:
        has_call = any(isinstance(p, ast.Call) for p in ast.walk(node.right))
        if has_call or _pow_depth(node.left) > 0 or (base is not None and abs(base) > 1e6):
            raise ValueError("disallowed symbolic exponentiation")
        for p in ast.walk(node.right):
            if (
                isinstance(p, ast.Constant)
                and isinstance(p.value, (int, float))
                and abs(p.value) > max_pow
            ):
                raise ValueError("symbolic exponent exceeds safe bound")
            if isinstance(p, (ast.BinOp, ast.UnaryOp)) and not _core.free_names(p, _KNOWN):
                val = _fold_const(p)
                if val is None or abs(val) > max_pow:
                    raise ValueError("constant in symbolic exponent exceeds safe bound")
        return
    if _pow_depth(node.left) > 0 and (not _core.free_names(node.left, _KNOWN) or abs(power) > 4):
        raise ValueError("chained exponentiation exceeds safe bound")
    lit = node.left.operand if isinstance(node.left, ast.UnaryOp) else node.left
    cap = (
        (308 if lit is node.left and base == 10.0 else 100)
        if isinstance(lit, ast.Constant)
        else max_pow
    )
    size = abs(base or 0.0)
    if (
        abs(power) > cap
        or (size >= 1e6 and abs(power) > 6)
        or (size > 1.0 and abs(power) * math.log10(size) > 308)
    ):
        raise ValueError("exponent magnitude exceeds safe bound")


def validate_safe_math_expr(
    expr: str, *, max_chars: int = MAX_EXPR_CHARS, allowed_symbols: Iterable[str] = ()
) -> str:
    if not isinstance(expr, str):
        raise ValueError("expression must be text")
    text = expr.strip()
    if not text or len(text) > max_chars:
        raise ValueError(f"expression empty or exceeds {max_chars} chars")
    if _FORBIDDEN.search(text.lower()):
        raise ValueError("forbidden token in math expression")
    _check_nesting(text)
    try:
        tree = ast.parse(text, mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ValueError(f"unparseable math expression: {exc}") from None
    symbols = set(allowed_symbols)
    allowed_nodes = (ast.Expression, ast.Load, ast.UnaryOp, *_core.OPERATORS, *_core.SIGNS)
    for count, node in enumerate(ast.walk(tree), start=1):
        if count > 160:
            raise ValueError("expression complexity exceeds 160 AST nodes")
        if isinstance(node, ast.Constant):
            v = node.value
            if type(v) not in (int, float) or (
                v.bit_length() > 256 if isinstance(v, int) else not math.isfinite(v)
            ):
                raise ValueError("numeric literal out of safe range")
        elif isinstance(node, ast.Name):
            ok = (
                node.id in _KNOWN
                or node.id in symbols
                or bool(re.fullmatch(r"[A-Za-z]\w{0,11}", node.id))
            )
            if node.id.startswith("_") or len(node.id) > 16 or not ok:
                raise ValueError(f"disallowed identifier {node.id!r}")
        elif isinstance(node, ast.UnaryOp) and type(node.op) not in _core.SIGNS:
            raise ValueError("unsupported unary operator")
        elif isinstance(node, ast.BinOp):
            if type(node.op) not in _core.OPERATORS:
                raise ValueError("unsupported binary operator")
            if isinstance(node.op, ast.Pow):
                _check_power(node)
        elif isinstance(node, ast.Call):
            fn = getattr(node.func, "id", None)
            if fn not in _FUNCTIONS or node.keywords or len(node.args) not in (1, 2):
                raise ValueError("disallowed function call")
            if len(node.args) == 2 and fn != "log":
                raise ValueError("only log supports 2 arguments")
        elif not isinstance(node, allowed_nodes):
            raise ValueError(f"disallowed syntax node {type(node).__name__}")
    return text


def count_sig_figs(number: str) -> int | None:
    match = _MANTISSA.fullmatch(number.strip().replace(",", ""))
    if not match:
        return None
    m = match[1]
    digits = m.replace(".", "").lstrip("0") if "." in m else m.lstrip("0")
    return len(digits if "." in m else digits.rstrip("0")) or 1


def _can_alarm() -> bool:
    return threading.current_thread() is threading.main_thread() and hasattr(signal, "setitimer")


def _within(timeout: float, work: Callable[[], Any]) -> Any:
    if not _can_alarm():
        return work()

    def stop(*_: Any) -> None:
        raise _TimedOut

    handler = signal.getsignal(signal.SIGALRM)
    timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, stop)
        signal.setitimer(signal.ITIMER_REAL, max(0.05, timeout))
        return work()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, handler)
        if any(timer):
            signal.setitimer(signal.ITIMER_REAL, *timer)


def _symbolic_match(
    pred: str, gold: str, variables: Sequence[str], rel_tol: float, abs_tol: float, timeout: float
) -> None:
    ask = (pred, gold, list(variables), list(_FUNCTIONS), rel_tol, abs_tol)
    try:
        if _can_alarm():
            from actuator.probes.envs._sci_math_worker import check_sympy_equivalent  # noqa: PLC0415

            matched = _within(timeout, lambda: check_sympy_equivalent(*ask))
        else:
            done = subprocess.run(
                [sys.executable, "-I", str(_WORKER)],
                input=json.dumps(ask).encode(),
                capture_output=True,
                timeout=max(0.2, timeout) + 15.0,
                check=True,
            )
            matched = json.loads(done.stdout)
    except (_TimedOut, subprocess.TimeoutExpired):
        raise ValueError("symbolic check timed out") from None
    except Exception as exc:
        _LOG.debug("sympy evaluation error: %s", exc)
        raise ValueError("symbolic evaluation error") from None
    if not matched:
        raise ValueError("symbolic mismatch")


def _unit(raw: str) -> str:
    body = _core.plain_fractions_and_roots(
        _core.LATEX_WRAPPER.sub(r"\1", _core.strip_math_delimiters(raw))
    )
    return " ".join(_core.swap(body, _UNIT_WORDS).split())


def _split_quantity(raw: str) -> tuple[str | None, str]:
    cleaned = _core.LATEX_WRAPPER.sub(r"\1", _ASSIGNED.sub("", _core.strip_math_delimiters(raw)))
    text = _core.swap(
        cleaned, {**dict.fromkeys(_core.LATEX_SPACING, " "), "\\times": "*", "\\cdot": "*"}
    )
    match = _QUANTITY.fullmatch(text.replace("\u2212", "-").strip().rstrip("."))
    return (match[1].strip(), _unit(match[2])) if match else (None, "")


def _check_unit(unit: str) -> None:
    if len(unit) > 128 or not _UNIT_CHARS.match(unit):
        raise ValueError("unsafe or malformed unit")
    _check_nesting(unit)
    if "^" in unit or re.search(r"\*\*[^)]*\)\s*\*\*", unit):
        raise ValueError("invalid or chained unit power")
    if "**" not in unit:
        return
    words = _core.swap(unit, {"%": "pct", "°": "deg"})
    try:
        tree = ast.parse(re.sub(r"(?<=[A-Za-z0-9)])\s+(?=[A-Za-z0-9(])", "*", words), mode="eval")
    except SyntaxError as exc:
        raise ValueError("malformed unit exponent") from exc
    for node in ast.walk(tree):
        if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
            _check_power(node, max_pow=12, unit=True)


def _eval_num(safe_expr: str) -> float:
    exact = _core.exact_value(safe_expr)
    if exact is not None:
        return float(exact)
    tree = ast.parse(safe_expr, mode="eval")
    if _core.free_names(tree, _KNOWN):
        raise ValueError("unexpected free variable")
    val = _core.evaluate(tree, functions=_FUNCTIONS, max_power=308)
    if not math.isfinite(val):
        raise ValueError("unparseable magnitude")
    return val


def _close_real(a: float, b: float, rel_tol: float, abs_tol: float) -> bool:
    return (
        math.isfinite(a)
        and math.isfinite(b)
        and math.isclose(a, b, rel_tol=rel_tol, abs_tol=abs_tol)
    )


def _grade_quantity(
    pred: str,
    gold: str,
    unit: str | None,
    rel_tol: float,
    abs_tol: float,
    sig_figs: int | None,
    max_chars: int,
    timeout: float,
) -> None:
    number, pred_unit = _split_quantity(pred)
    if number is None:
        raise ValueError("missing numeric magnitude")
    if pred_unit:
        _check_unit(pred_unit)
    gold_number, gold_unit = _split_quantity(gold)
    gold_unit = _unit(unit) if unit else gold_unit
    if not gold_unit:
        raise ValueError("reference missing unit")
    if sig_figs is not None and count_sig_figs(number) != int(sig_figs):
        raise ValueError(f"expected {sig_figs} sig figs")
    val = _eval_num(validate_safe_math_expr(_normalized(number), max_chars=max_chars))
    want = _eval_num(validate_safe_math_expr(_normalized(gold_number or gold), max_chars=max_chars))
    qty = _units().Quantity
    try:
        target = qty(want, gold_unit)
    except Exception as exc:
        raise ActuatorRefusal(f"env:sci-math: invalid unit {gold_unit!r}: {exc}.") from None
    if not pred_unit and not target.dimensionless:
        raise ValueError("missing required unit")
    stage = "unit check"
    try:
        given = _within(timeout, lambda: qty(val, pred_unit or "dimensionless"))
        if not given.is_compatible_with(target.units):
            raise ValueError("dimensional mismatch")
        stage = "unit conversion"
        conv = float(_within(timeout, lambda: given.to(target.units).magnitude))
    except _TimedOut:
        raise ValueError(f"{stage} timed out") from None
    except ValueError:
        raise
    except Exception as exc:
        _LOG.debug("pint %s failed for %r: %s", stage, pred_unit, exc)
        raise ValueError(
            "unknown unit" if stage == "unit check" else "unit conversion failed"
        ) from None
    if not _close_real(conv, float(target.magnitude), rel_tol, abs_tol):
        raise ValueError("value mismatch")


def _mode_for(gold: str, *, has_unit: bool, has_symbols: bool) -> str:
    if has_unit:
        return "quantity"
    try:
        plain = not has_symbols and not _core.free_names(
            ast.parse(_normalized(gold), mode="eval"), _KNOWN
        )
    except SyntaxError:
        plain = False
    return "numeric" if plain else "symbolic"


def grade_sci_math(
    completion: str,
    reference: Any,
    *,
    mode: str = "auto",
    unit: str | None = None,
    rel_tol: float = 1e-4,
    abs_tol: float = 1e-6,
    sig_figs: int | None = None,
    variables: Sequence[str] = (),
    requires: Sequence[str] = (),
    limits: tuple[int, float] = (MAX_EXPR_CHARS, 5.0),
) -> SciMathOutcome:
    gold = "" if reference is None else str(reference).strip()
    if not gold:
        return SciMathOutcome(False, 0.0, mode, None, "empty reference")
    if mode == "auto":
        mode = _mode_for(
            gold,
            has_unit=bool(unit) or "pint" in requires,
            has_symbols="sympy" in requires or bool(variables),
        )
    if mode == "quantity" or "pint" in requires:
        _units()
    if mode == "symbolic" or "sympy" in requires:
        _require_sympy()
    pred = _core.extract_math_answer(completion, fallback_number=False)
    if pred is None or not pred.strip():
        return SciMathOutcome(False, 0.0, mode, None, "no extractable answer")
    max_chars, timeout = limits
    try:
        if len(pred) > max_chars:
            raise ValueError(f"expression exceeds {max_chars} chars")
        if mode == "quantity":
            _grade_quantity(pred, gold, unit, rel_tol, abs_tol, sig_figs, max_chars, timeout)
            return SciMathOutcome(True, 1.0, mode, pred)
        pe = validate_safe_math_expr(
            _normalized(pred), max_chars=max_chars, allowed_symbols=variables
        )
        try:
            ge = validate_safe_math_expr(
                _normalized(gold), max_chars=max_chars, allowed_symbols=variables
            )
        except ValueError as exc:
            raise ActuatorRefusal(f"env:sci-math: invalid reference: {exc}.") from None
        if mode == "numeric":
            raw_num = _ASSIGNED.sub("", _core.strip_math_delimiters(pred)).strip().rstrip(".")
            if sig_figs is not None and count_sig_figs(raw_num) != int(sig_figs):
                raise ValueError(f"expected {sig_figs} sig figs")
            if not _close_real(_eval_num(pe), _eval_num(ge), rel_tol, abs_tol):
                raise ValueError("numeric mismatch")
        else:
            used = _core.free_names(ast.parse(pe, mode="eval"), _KNOWN) | _core.free_names(
                ast.parse(ge, mode="eval"), _KNOWN
            )
            _symbolic_match(pe, ge, sorted(set(variables) | used), rel_tol, abs_tol, timeout)
    except (ValueError, ZeroDivisionError, OverflowError) as exc:
        return SciMathOutcome(False, 0.0, mode, pred[:max_chars], str(exc))
    return SciMathOutcome(True, 1.0, mode, pred)


class SciMathEnvironment(RolloutEnvironment):
    name = "sci-math"
    title = "Scientific Math & Units"
    description = (
        "Verifies symbolic algebra, calculus, physics/chemistry formulas, significant figures, "
        "and dimensional/SI unit conversions with anti-DoS bounds ([science] SymPy/Pint)."
    )

    def __init__(
        self,
        *,
        rel_tol: float = 1e-4,
        abs_tol: float = 1e-6,
        item_timeout: float = 5.0,
        max_expr_chars: int = MAX_EXPR_CHARS,
    ) -> None:
        self.rel_tol = float(rel_tol)
        self.abs_tol = float(abs_tol)
        self.limits = (int(max_expr_chars), float(item_timeout))

    def tasks(self) -> list[EnvironmentTask]:
        return [
            self._task(
                r["prompt"],
                r["answer"],
                r["id"],
                **{
                    k: tuple(v) if k == "variables" else v
                    for k, v in r.items()
                    if k not in ("prompt", "answer", "id")
                },
            )
            for r in load_env_pack("sci_math")
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        needed: set[str] = set()
        for num, row in enumerate(rows, start=1):
            fields = task_fields(row, answer_fallback="solution")
            answer = str(fields.get("answer") or "")
            if not answer.strip():
                return f"env:sci-math requires 'answer' (or 'solution'), missing on row {num}"
            mode = str(fields.get("mode") or "auto").strip().lower()
            if mode not in _MODES:
                return f"env:sci-math row {num} has unknown mode {mode!r}; expected {_MODES}"
            unit = bool(fields.get("unit") or fields.get("requires_pint"))
            syms = bool(fields.get("requires_sympy") or fields.get("variables"))
            needed.add(
                _mode_for(answer, has_unit=unit, has_symbols=syms) if mode == "auto" else mode
            )
            needed.update({"quantity"} if unit else ())
            needed.update({"symbolic"} if syms else ())
        if "symbolic" in needed:
            _require_sympy()
        if "quantity" in needed:
            _units()
        return None

    def grade_answer(self, text: str, target: Any) -> float:
        fields = task_fields(target, answer_fallback="solution")
        if fields.get("answer") is None:
            return 0.0
        raw = fields.get("variables") or ()
        names = raw.split(",") if isinstance(raw, str) else map(str, raw)
        return grade_sci_math(
            text,
            fields["answer"],
            mode=str(fields.get("mode") or "auto").strip().lower(),
            unit=str(fields["unit"]) if fields.get("unit") else None,
            rel_tol=float(fields.get("rel_tol", self.rel_tol)),
            abs_tol=float(fields.get("abs_tol", self.abs_tol)),
            sig_figs=None if fields.get("sig_figs") is None else int(fields["sig_figs"]),
            variables=[n.strip() for n in names if n.strip()],
            requires=[n for n in ("sympy", "pint") if fields.get(f"requires_{n}")],
            limits=self.limits,
        ).reward
