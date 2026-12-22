"""Built-in ``sci-math`` RL environment: scientific math, calculus, formulas, and SI units.

Pure-stdlib numeric, rational, and sig-fig verification runs out of the box; multivariate symbolic
equivalence (``sympy``) and SI unit conversion (``pint``) are imported lazily from ``[science]``
and fail loudly with ``ActuatorRefusal(code="addon_missing")`` when absent. Strict length, depth,
AST allowlist, exponent-bomb anti-DoS, and per-item timeouts run before any symbolic parser.
"""

from __future__ import annotations

import ast
import json
import logging
import math
import operator
import os
import re
import signal
import subprocess
import sys
import threading
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal, install_command
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    strip_think_block,
)

__all__ = [
    "MAX_EXPR_CHARS",
    "SciMathEnvironment",
    "SciMathOutcome",
    "count_sig_figs",
    "extract_sci_math_answer",
    "grade_sci_math",
    "validate_safe_math_expr",
]

_LOG = logging.getLogger(__name__)
MAX_EXPR_CHARS = 512
_MAX_NESTING_DEPTH = 24
_MAX_AST_NODES = 160
_MAX_NUMERIC_EXPONENT = 100
_MAX_SYMBOLIC_EXPONENT = 20
_MAX_TEN_EXPONENT = 308
_MAX_CONST_FOLD_ABS = 1e12
_MAX_UNIT_CHARS = 128
_MAX_UNIT_EXPONENT = 12

_BOXED = "\\boxed{"
_HASH_ANSWER = re.compile(r"####\s*([^\n]+)")
_FINAL_ANSWER_LINE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*([^\n;]+)", re.IGNORECASE
)
_LATEX_TEXT_WRAPPER = re.compile(
    r"\\(?:text|mathrm|mathbf|mathit|operatorname|unit|si)\{([^{}]*)\}"
)
_FORBIDDEN_SUBSTRINGS = (
    "__",
    "import",
    "eval",
    "exec",
    "open",
    "getattr",
    "setattr",
    "delattr",
    "globals",
    "locals",
    "compile",
    "builtins",
    "lambda",
    ";",
)
_ALLOWED_FUNCS = frozenset(
    {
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
        "ln",
        "sqrt",
        "abs",
        "cbrt",
        "sec",
        "csc",
        "cot",
    }
)
_ALLOWED_CONSTANTS = frozenset({"pi", "e"})
_SAFE_BINOPS: dict[type[ast.operator], Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
_SAFE_UNARY: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_CONST_BINOPS: dict[type[ast.operator], Callable[[float, float], float]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
}
_STDLIB_FUNCS: dict[str, Callable[[float], float]] = {
    "sin": math.sin,
    "cos": math.cos,
    "tan": math.tan,
    "asin": math.asin,
    "acos": math.acos,
    "atan": math.atan,
    "sinh": math.sinh,
    "cosh": math.cosh,
    "tanh": math.tanh,
    "exp": math.exp,
    "log": math.log,
    "ln": math.log,
    "sqrt": math.sqrt,
    "abs": abs,
    "cbrt": lambda x: math.copysign(abs(x) ** (1.0 / 3.0), x),
    "sec": lambda x: 1.0 / math.cos(x),
    "csc": lambda x: 1.0 / math.sin(x),
    "cot": lambda x: 1.0 / math.tan(x),
}
_GREEK_LATEX = (
    ("\\alpha", "alpha"),
    ("\\beta", "beta"),
    ("\\gamma", "gamma"),
    ("\\delta", "delta"),
    ("\\epsilon", "epsilon"),
    ("\\theta", "theta"),
    ("\\lambda", "lam"),
    ("\\mu", "mu"),
    ("\\nu", "nu"),
    ("\\omega", "omega"),
    ("\\rho", "rho"),
    ("\\sigma", "sigma"),
    ("\\tau", "tau"),
    ("\\phi", "phi"),
    ("\\psi", "psi"),
    ("\\Delta", "Delta"),
    ("\\Omega", "Omega"),
)
_LATEX_FUNC_CMDS = (
    "\\arcsin",
    "\\arccos",
    "\\arctan",
    "\\sinh",
    "\\cosh",
    "\\tanh",
    "\\sin",
    "\\cos",
    "\\tan",
    "\\sec",
    "\\csc",
    "\\cot",
    "\\exp",
    "\\log",
    "\\ln",
)
_SCI_NUM_RE = re.compile(r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$")
_QUANTITY_SPLIT_RE = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*(?:\*|x|×)\s*10\s*(?:\*\*|\^)\s*[({]?[+-]?\d+[)}]?)?)\s*(.*?)\s*$"
)
_SAFE_UNIT_RE = re.compile(r"^[A-Za-z0-9_*/^().\-\s%°µμΩ]+$")
_UREG_LOCK = threading.Lock()
_CACHED_UREG: Any = None
_SYMPY_WORKER_SRC = Path(__file__).with_name("_sci_math_worker.py").read_text(encoding="utf-8")
_GRADE_OPTIONS = frozenset({"requires_sympy", "requires_pint", "item_timeout", "max_expr_chars"})


@dataclass(frozen=True)
class SciMathOutcome:
    matched: bool
    reward: float
    mode: str
    predicted: str | None
    reason: str = ""


class _MathTimeout(BaseException):
    """Raised when symbolic verification exceeds its hard per-item wall-clock limit."""


def _fail(mode: str, pred: str | None, reason: str) -> SciMathOutcome:
    return SciMathOutcome(False, 0.0, mode, pred, reason)


def _science_missing_refusal(missing_pkg: str, purpose: str) -> ActuatorRefusal:
    command = install_command("science")
    return ActuatorRefusal(
        f"env:sci-math requires {missing_pkg} for {purpose}, which is not installed here: "
        f"install Science Verifiers from the app, or run {command}.",
        code="addon_missing",
        facts={"addon": "science", "missing": missing_pkg},
        remedies=({"addon": "science"}, {"command": command}),
    )


def _require_sympy() -> Any:
    try:
        import sympy  # noqa: PLC0415
    except ImportError as exc:
        raise _science_missing_refusal("sympy", "symbolic equivalence verification") from exc
    return sympy


def _require_pint_ureg() -> Any:
    global _CACHED_UREG
    with _UREG_LOCK:
        if _CACHED_UREG is not None:
            return _CACHED_UREG
    try:
        import pint  # noqa: PLC0415
    except ImportError as exc:
        raise _science_missing_refusal(
            "pint", "dimensional and unit conversion verification"
        ) from exc
    ureg = pint.UnitRegistry()
    with _UREG_LOCK:
        if _CACHED_UREG is None:
            _CACHED_UREG = ureg
        return _CACHED_UREG


def _extract_boxed(text: str) -> str | None:
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    cursor = start + len(_BOXED)
    depth = 1
    for idx in range(cursor, len(text)):
        depth += (text[idx] == "{") - (text[idx] == "}")
        if depth == 0:
            return text[cursor:idx].strip()
    return None


def extract_sci_math_answer(text: str) -> str | None:
    cleaned = strip_think_block(text)
    if cleaned is None or not cleaned:
        return None
    boxed = _extract_boxed(cleaned)
    if boxed is not None:
        return boxed
    hash_m = _HASH_ANSWER.findall(cleaned)
    if hash_m:
        return hash_m[-1].strip()
    line_m = _FINAL_ANSWER_LINE.findall(cleaned)
    if line_m:
        cand = line_m[-1].strip().rstrip(".")
        if cand:
            return cand
    lines = [ln.strip() for ln in cleaned.splitlines() if ln.strip()]
    return lines[-1].rstrip(".") if lines else None


def _consume_braced(text: str) -> tuple[str | None, str]:
    s = text.lstrip()
    if not s:
        return None, text
    if s[0] != "{":
        return s[0], s[1:]
    depth = 0
    for idx, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return s[1:idx], s[idx + 1 :]
    return None, text


def _replace_frac_and_sqrt(expr: str) -> str:
    out = expr
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while (pos := out.find(cmd)) != -1:
            num, rest = _consume_braced(out[pos + len(cmd) :])
            den, after = _consume_braced(rest) if num is not None else (None, rest)
            if num is None or den is None:
                break
            sep = "+" if pos > 0 and out[pos - 1].isdigit() else ""
            out = f"{out[:pos]}{sep}(({num})/({den})){after}"
    while (pos := out.find("\\sqrt")) != -1:
        arg, after = _consume_braced(out[pos + len("\\sqrt") :])
        if arg is None:
            break
        out = f"{out[:pos]}sqrt({arg}){after}"
    return out


def _strip_math_delimiters(raw: str) -> str:
    text = raw.strip()
    for lo, hi in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if text.startswith(lo) and text.endswith(hi) and len(text) >= len(lo) + len(hi):
            return text[len(lo) : -len(hi)].strip()
    return text


def _strip_assignment(expr: str) -> str:
    m = re.match(r"^(?:[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_,\s]+\))?)\s*=\s*(.+)$", expr.strip())
    return m.group(1).strip() if m else expr.strip()


def _normalize_math_expr(raw: str) -> str:
    text = _LATEX_TEXT_WRAPPER.sub(
        r"\1",
        _strip_assignment(_strip_math_delimiters(raw))
        .replace("\u2212", "-")
        .replace("\u00d7", "*")
        .replace("\u00f7", "/"),
    )
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\$"):
        text = text.replace(token, "")
    text = (
        _replace_frac_and_sqrt(text.replace("$", ""))
        .replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\pi", "pi")
    )
    for latex_name, ascii_name in _GREEK_LATEX:
        text = text.replace(latex_name, ascii_name)
    text = text.replace("\\arcsin", "asin").replace("\\arccos", "acos").replace("\\arctan", "atan")
    for cmd in _LATEX_FUNC_CMDS:
        text = text.replace(cmd, cmd[1:])
    text = (
        re.sub(
            r"(?<=\d),(?=\d{3}(?!\d))",
            "",
            text.replace("\\%", "%").replace("^", "**").replace("{", "(").replace("}", ")"),
        )
        .strip()
        .rstrip(".")
    )
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", text)
    func_alt = "|".join(sorted(_ALLOWED_FUNCS, key=len, reverse=True))
    text = re.sub(
        rf"\b({func_alt})\s+([A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?)\b(?!\s*\()", r"\1(\2)", text
    )
    text = re.sub(r"(\d)\s*(?![eE][+-]?\d)([a-zA-Z(])", r"\1*\2", text)
    text = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", text)
    text = re.sub(r"\b(pi)\s*([0-9(])", r"\1*\2", text)
    for _ in range(4):
        upd = re.sub(
            r"\b([A-Za-z][A-Za-z0-9_]*)\s+([A-Za-z][A-Za-z0-9_]*)\b",
            lambda m: m.group(0) if m.group(1) in _ALLOWED_FUNCS else f"{m.group(1)}*{m.group(2)}",
            text,
        )
        if upd == text:
            break
        text = upd
    return re.sub(
        r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(",
        lambda m: m.group(0) if m.group(1) in _ALLOWED_FUNCS else f"{m.group(1)}*(",
        text,
    ).strip()


def _check_nesting_depth(expr: str) -> None:
    depth = 0
    for ch in expr:
        if ch in "([{":
            depth += 1
            if depth > _MAX_NESTING_DEPTH:
                raise ValueError(f"expression nesting depth exceeds {_MAX_NESTING_DEPTH}")
        elif ch in ")]}":
            depth -= 1
            if depth < 0:
                raise ValueError("unbalanced delimiters")
    if depth != 0:
        raise ValueError("unbalanced delimiters")


def _node_has_names(node: ast.AST) -> bool:
    return any(
        isinstance(s, ast.Name) and s.id not in _ALLOWED_CONSTANTS and s.id not in _ALLOWED_FUNCS
        for s in ast.walk(node)
    )


def _node_has_pow(node: ast.AST) -> bool:
    return any(isinstance(s, ast.BinOp) and isinstance(s.op, ast.Pow) for s in ast.walk(node))


def _pow_depth(node: ast.AST) -> int:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return 1 + max(_pow_depth(node.left), _pow_depth(node.right))
    return max((_pow_depth(c) for c in ast.iter_child_nodes(node)), default=0)


def _const_number(
    node: ast.AST, *, max_abs: float = _MAX_CONST_FOLD_ABS, allow_constants: bool = False
) -> float | None:
    if allow_constants and isinstance(node, ast.Name) and node.id in _ALLOWED_CONSTANTS:
        return math.pi if node.id == "pi" else math.e
    if (
        isinstance(node, ast.Constant)
        and isinstance(node.value, (int, float))
        and not isinstance(node.value, bool)
    ):
        val = float(node.value)
        if not math.isfinite(val) or abs(val) > max_abs:
            raise ValueError("constant magnitude exceeds safe bound")
        return val
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
        inner = _const_number(node.operand, max_abs=max_abs, allow_constants=allow_constants)
        if inner is None:
            return None
        val = -inner if isinstance(node.op, ast.USub) else inner
        if not math.isfinite(val) or abs(val) > max_abs:
            raise ValueError("constant magnitude exceeds safe bound")
        return val
    if isinstance(node, ast.BinOp) and type(node.op) in _CONST_BINOPS:
        left = _const_number(node.left, max_abs=max_abs, allow_constants=allow_constants)
        right = _const_number(node.right, max_abs=max_abs, allow_constants=allow_constants)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ValueError("division by zero in constant expression")
        val = _CONST_BINOPS[type(node.op)](left, right)
        if not math.isfinite(val) or abs(val) > max_abs:
            raise ValueError("constant subexpression exceeds safe bound")
        return val
    return None


def _validate_symbolic_exponent(node: ast.BinOp, base_val: float | None) -> None:
    if (
        _node_has_pow(node.left)
        or (base_val is not None and abs(base_val) > 1e6)
        or any(isinstance(s, ast.Call) for s in ast.walk(node.right))
    ):
        raise ValueError("disallowed symbolic exponentiation")
    for sub in ast.walk(node.right):
        if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
            if (
                not math.isfinite(float(sub.value))
                or abs(float(sub.value)) > _MAX_SYMBOLIC_EXPONENT
            ):
                raise ValueError("numeric constant in symbolic exponent exceeds safe bound")
        elif isinstance(sub, (ast.BinOp, ast.UnaryOp)) and not _node_has_names(sub):
            folded = _const_number(sub, max_abs=_MAX_CONST_FOLD_ABS, allow_constants=True)
            if folded is None or abs(folded) > _MAX_SYMBOLIC_EXPONENT:
                raise ValueError("constant subexpression in symbolic exponent exceeds safe bound")


def _validate_pow_node(node: ast.BinOp) -> None:
    if _node_has_pow(node.right) or _pow_depth(node) > 2:
        raise ValueError("nested exponentiation towers are forbidden")
    exp_val = _const_number(node.right, max_abs=_MAX_CONST_FOLD_ABS, allow_constants=True)
    base_val = _const_number(node.left, max_abs=1e100, allow_constants=True)
    if exp_val is None:
        _validate_symbolic_exponent(node, base_val)
        return
    if _node_has_pow(node.left) and (not _node_has_names(node.left) or abs(exp_val) > 4):
        raise ValueError("chained exponentiation exceeds safe bound")
    if isinstance(node.left, ast.Constant) and base_val == 10.0 and not _node_has_names(node.left):
        if abs(exp_val) > _MAX_TEN_EXPONENT:
            raise ValueError("power-of-ten exponent exceeds bound")
    elif _node_has_names(node.left):
        if abs(exp_val) > _MAX_SYMBOLIC_EXPONENT:
            raise ValueError("symbolic exponent exceeds safe bound")
    elif base_val is not None:
        is_lit = isinstance(node.left, ast.Constant) or (
            isinstance(node.left, ast.UnaryOp) and isinstance(node.left.operand, ast.Constant)
        )
        if (not is_lit and abs(exp_val) > _MAX_SYMBOLIC_EXPONENT) or abs(
            exp_val
        ) > _MAX_NUMERIC_EXPONENT:
            raise ValueError("numeric exponent exceeds safe bound")
        if (abs(base_val) >= 1e6 and abs(exp_val) > 6) or (
            abs(base_val) > 1.0 and abs(exp_val) * math.log10(abs(base_val)) > _MAX_TEN_EXPONENT
        ):
            raise ValueError("numeric power magnitude exceeds safe bound")
    elif abs(exp_val) > _MAX_SYMBOLIC_EXPONENT:
        raise ValueError("compound numeric exponent exceeds safe bound")


def _validate_ast_node(node: ast.AST, extra_syms: set[str]) -> None:
    if isinstance(
        node,
        (
            ast.Expression,
            ast.Load,
            ast.Add,
            ast.Sub,
            ast.Mult,
            ast.Div,
            ast.Pow,
            ast.UAdd,
            ast.USub,
        ),
    ):
        return
    if isinstance(node, ast.Constant):
        if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
            raise ValueError("only numeric literals are allowed")
        if (isinstance(node.value, int) and node.value.bit_length() > 256) or (
            isinstance(node.value, float) and not math.isfinite(node.value)
        ):
            raise ValueError("numeric literal out of safe range")
    elif isinstance(node, ast.Name):
        ident = node.id
        if (
            ident.startswith("_")
            or len(ident) > 16
            or (
                ident not in _ALLOWED_FUNCS
                and ident not in _ALLOWED_CONSTANTS
                and ident not in extra_syms
                and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,11}", ident)
            )
        ):
            raise ValueError(f"disallowed identifier {ident!r}")
    elif isinstance(node, ast.UnaryOp):
        if type(node.op) not in _SAFE_UNARY:
            raise ValueError("unsupported unary operator")
    elif isinstance(node, ast.BinOp):
        if type(node.op) not in _SAFE_BINOPS:
            raise ValueError("unsupported binary operator")
        if isinstance(node.op, ast.Pow):
            _validate_pow_node(node)
    elif isinstance(node, ast.Call):
        if (
            not isinstance(node.func, ast.Name)
            or node.func.id not in _ALLOWED_FUNCS
            or node.keywords
            or len(node.args) not in (1, 2)
        ):
            raise ValueError("disallowed function call")
        if len(node.args) == 2 and node.func.id != "log":
            raise ValueError("only log supports 2 arguments")
    else:
        raise ValueError(f"disallowed syntax node {type(node).__name__}")


def validate_safe_math_expr(
    expr: str, *, max_chars: int = MAX_EXPR_CHARS, allowed_symbols: Iterable[str] = ()
) -> str:
    """Validate ``expr`` against strict length, depth, AST allowlist, and anti-DoS bounds."""
    if not isinstance(expr, str):
        raise ValueError("expression must be text")
    stripped = expr.strip()
    if not stripped or len(stripped) > max_chars:
        raise ValueError(f"expression empty or length exceeds {max_chars} characters")
    low = stripped.lower()
    for bad in _FORBIDDEN_SUBSTRINGS:
        if bad in low:
            raise ValueError(f"forbidden token {bad!r} in math expression")
    _check_nesting_depth(stripped)
    try:
        tree = ast.parse(stripped, mode="eval")
    except (SyntaxError, RecursionError, MemoryError) as exc:
        raise ValueError(f"unparseable math expression: {exc}") from None
    extra_syms = set(allowed_symbols)
    for count, node in enumerate(ast.walk(tree), start=1):
        if count > _MAX_AST_NODES:
            raise ValueError(f"expression complexity exceeds {_MAX_AST_NODES} AST nodes")
        _validate_ast_node(node, extra_syms)
    return stripped


def count_sig_figs(num_text: str) -> int | None:
    cleaned = num_text.strip().replace(",", "")
    if not cleaned:
        return None
    m = re.match(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\*|x|×)\s*10\s*(?:\*\*|\^)\s*[({]?[+-]?\d+[)}]?$",
        cleaned,
    )
    if m:
        mantissa = m.group(1)
    elif _SCI_NUM_RE.match(cleaned):
        mantissa = re.split(r"[eE]", cleaned, maxsplit=1)[0]
    else:
        return None
    mantissa = mantissa.lstrip("+-")
    if not mantissa:
        return None
    digits = (
        mantissa.replace(".", "").lstrip("0")
        if "." in mantissa
        else mantissa.lstrip("0").rstrip("0")
    )
    return len(digits) if digits else 1


def _eval_stdlib_ast(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_stdlib_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id in ("pi", "e"):
            return math.pi if node.id == "pi" else math.e
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"unknown symbol {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return float(_SAFE_UNARY[type(node.op)](_eval_stdlib_ast(node.operand, env)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_stdlib_ast(node.left, env)
        right = _eval_stdlib_ast(node.right, env)
        if isinstance(node.op, ast.Pow) and (
            abs(right) > _MAX_TEN_EXPONENT or (left < 0 and not float(right).is_integer())
        ):
            raise ValueError("invalid power")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _STDLIB_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError("unsupported function")
        if len(node.args) == 1:
            return float(fn(_eval_stdlib_ast(node.args[0], env)))
        if len(node.args) == 2 and node.func.id == "log":
            return float(
                math.log(_eval_stdlib_ast(node.args[0], env), _eval_stdlib_ast(node.args[1], env))
            )
    raise ValueError("unsupported AST node")


_FRAC_BINOPS: dict[type[ast.operator], Callable[[Fraction, Fraction], Fraction]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
}


def _eval_fraction(expr: str) -> Fraction | None:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if (
            isinstance(node, ast.Constant)
            and isinstance(node.value, (int, float))
            and not isinstance(node.value, bool)
        ):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            v = _walk(node.operand)
            return -v if isinstance(node.op, ast.USub) else v
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
            if type(node.op) in _FRAC_BINOPS:
                if isinstance(node.op, ast.Div) and right == 0:
                    raise ZeroDivisionError
                return _FRAC_BINOPS[type(node.op)](left, right)
            if (
                isinstance(node.op, ast.Pow)
                and right.denominator == 1
                and abs(right.numerator) <= 20
            ):
                return left**right.numerator
        raise ValueError("non-rational")

    try:
        return _walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _free_vars(tree: ast.AST) -> set[str]:
    return {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id not in _ALLOWED_FUNCS and n.id not in _ALLOWED_CONSTANTS
    }


def _run_with_timeout(timeout: float, fn: Callable[[], Any]) -> Any:
    if not (
        os.name == "posix"
        and threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
        and hasattr(signal, "ITIMER_REAL")
        and hasattr(signal, "SIGALRM")
    ):
        return fn()

    def _handler(_signum: int, _frame: Any) -> None:
        raise _MathTimeout()

    old_h = signal.getsignal(signal.SIGALRM)
    old_t = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, max(0.05, float(timeout)))
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_h)
        if old_t[0] > 0.0 or old_t[1] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, old_t[0], old_t[1])


def _sympy_equivalent_in_process(
    pred_norm: str,
    gold_norm: str,
    var_names: Sequence[str],
    *,
    rel_tol: float,
    abs_tol: float,
    timeout: float,
) -> tuple[bool, str]:
    _require_sympy()
    if not (
        os.name == "posix"
        and threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
    ):
        payload = json.dumps(
            {
                "pred": pred_norm,
                "gold": gold_norm,
                "vars": list(var_names),
                "rel_tol": rel_tol,
                "abs_tol": abs_tol,
            }
        ).encode("utf-8")
        try:
            proc = subprocess.run(
                [sys.executable, "-I", "-c", _SYMPY_WORKER_SRC],
                input=payload,
                capture_output=True,
                timeout=max(0.2, float(timeout)),
                check=False,
            )
        except subprocess.TimeoutExpired:
            return False, "symbolic check timed out"
        if proc.returncode != 0:
            return False, "symbolic evaluation failed"
        try:
            return bool(json.loads(proc.stdout.decode("utf-8")).get("matched", False)), ""
        except ValueError:
            return False, "symbolic worker malformed output"

    from actuator.probes.envs._sci_math_worker import check_sympy_equivalent  # noqa: PLC0415

    try:
        ok = bool(
            _run_with_timeout(
                timeout,
                lambda: check_sympy_equivalent(pred_norm, gold_norm, var_names, rel_tol, abs_tol),
            )
        )
        return ok, "" if ok else "symbolic mismatch"
    except _MathTimeout:
        return False, "symbolic check timed out"
    except Exception as exc:
        _LOG.debug("sympy evaluation error: %s", exc)
        return False, "symbolic evaluation error"


def _normalize_unit_text(raw_unit: str) -> str:
    text = _replace_frac_and_sqrt(_LATEX_TEXT_WRAPPER.sub(r"\1", _strip_math_delimiters(raw_unit)))
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ "):
        text = text.replace(tok, " ")
    for old, new in (
        ("\\cdot", "*"),
        ("·", "*"),
        ("×", "*"),
        ("\u2212", "-"),
        ("\\mu", "u"),
        ("µ", "u"),
        ("μ", "u"),
        ("\\Omega", "ohm"),
        ("Ω", "ohm"),
        ("°C", "degC"),
        ("°F", "degF"),
        ("°", "deg"),
        ("Å", "angstrom"),
        ("{", "("),
        ("}", ")"),
        ("^", "**"),
    ):
        text = text.replace(old, new)
    return re.sub(r"\s+", " ", text).strip()


def _split_quantity(raw: str) -> tuple[str | None, str]:
    text = _LATEX_TEXT_WRAPPER.sub(r"\1", _strip_assignment(_strip_math_delimiters(raw)))
    for tok in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ "):
        text = text.replace(tok, " ")
    m = _QUANTITY_SPLIT_RE.match(
        text.replace("\\times", "*")
        .replace("\\cdot", "*")
        .replace("\u2212", "-")
        .strip()
        .rstrip(".")
    )
    return (m.group(1).strip(), _normalize_unit_text(m.group(2))) if m else (None, "")


def _eval_numeric_scalar(expr: str, *, max_chars: int = MAX_EXPR_CHARS) -> float | None:
    norm = _normalize_math_expr(expr)
    try:
        validate_safe_math_expr(norm, max_chars=max_chars)
        tree = ast.parse(norm, mode="eval")
        val = None if _free_vars(tree) else _eval_stdlib_ast(tree, {})
    except (ValueError, SyntaxError, ZeroDivisionError, OverflowError):
        return None
    return val if (val is not None and math.isfinite(val)) else None


def _scan_unit_exponent(unit_str: str, cursor: int) -> int:
    length = len(unit_str)
    while cursor < length and unit_str[cursor].isspace():
        cursor += 1
    if cursor >= length:
        raise ValueError("dangling exponent in unit")
    if unit_str[cursor] == "(":
        depth = 0
        end = -1
        for scan in range(cursor, length):
            depth += (unit_str[scan] == "(") - (unit_str[scan] == ")")
            if depth == 0:
                end = scan
                break
        if end == -1:
            raise ValueError("unbalanced exponent parenthesis in unit")
        inner = unit_str[cursor + 1 : end].strip()
        if not inner or "**" in inner or "^" in inner:
            raise ValueError("nested power in unit exponent is forbidden")
        try:
            exp_val = _const_number(ast.parse(inner, mode="eval").body)
        except SyntaxError:
            raise ValueError("malformed unit exponent") from None
        after = end + 1
    else:
        m = re.match(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", unit_str[cursor:])
        if not m:
            raise ValueError("non-numeric unit exponent is forbidden")
        exp_val = float(m.group(0))
        after = cursor + m.end()
    if exp_val is None or not math.isfinite(exp_val) or abs(exp_val) > _MAX_UNIT_EXPONENT:
        raise ValueError("unit exponent exceeds safe bound")
    while after < length and unit_str[after].isspace():
        after += 1
    if unit_str[after : after + 2] == "**":
        raise ValueError("chained unit exponent is forbidden")
    return after


def _validate_safe_unit_expr(unit_str: str) -> None:
    if not unit_str:
        return
    if len(unit_str) > _MAX_UNIT_CHARS or not _SAFE_UNIT_RE.match(unit_str):
        raise ValueError("unsafe or malformed unit")
    _check_nesting_depth(unit_str)
    if "^" in unit_str or re.search(r"\*\*[^)]*\)\s*\*\*", unit_str):
        raise ValueError("invalid or chained unit power")
    try:
        unit_tree = ast.parse(unit_str, mode="eval")
    except SyntaxError:
        unit_tree = None
    if unit_tree is not None:
        for unode in ast.walk(unit_tree):
            if (
                isinstance(unode, ast.BinOp)
                and isinstance(unode.op, ast.Pow)
                and (
                    _node_has_pow(unode.left) or _node_has_pow(unode.right) or _pow_depth(unode) > 2
                )
            ):
                raise ValueError("nested or chained unit exponent is forbidden")
    idx = 0
    while (pos := unit_str.find("**", idx)) != -1:
        idx = _scan_unit_exponent(unit_str, pos + 2)


def _grade_quantity(
    predicted_raw: str,
    gold_val_raw: str,
    gold_unit_raw: str | None,
    *,
    rel_tol: float,
    abs_tol: float,
    sig_figs: int | None,
    max_chars: int,
    item_timeout: float = 2.0,
) -> SciMathOutcome:
    ureg = _require_pint_ureg()
    if len(predicted_raw) > max_chars:
        return _fail("quantity", predicted_raw[:80], "expression too long")
    pred_num_str, pred_unit_str = _split_quantity(predicted_raw)
    if pred_num_str is None:
        return _fail("quantity", predicted_raw, "missing numeric magnitude")
    try:
        _validate_safe_unit_expr(pred_unit_str)
    except ValueError as exc:
        return _fail("quantity", predicted_raw, str(exc))
    gold_num_str, gold_unit_in_ans = _split_quantity(gold_val_raw)
    target_unit = _normalize_unit_text(gold_unit_raw) if gold_unit_raw else gold_unit_in_ans
    if not target_unit:
        return _fail("quantity", predicted_raw, "reference missing unit")
    pred_mag = _eval_numeric_scalar(pred_num_str, max_chars=max_chars)
    gold_mag = _eval_numeric_scalar(gold_num_str or gold_val_raw, max_chars=max_chars)
    if pred_mag is None or gold_mag is None:
        return _fail("quantity", predicted_raw, "unparseable magnitude")
    if sig_figs is not None and count_sig_figs(pred_num_str) != int(sig_figs):
        return _fail(
            "quantity",
            predicted_raw,
            f"expected {sig_figs} sig figs, got {count_sig_figs(pred_num_str)}",
        )
    try:
        gold_q = ureg.Quantity(gold_mag, target_unit)
    except Exception as exc:
        raise ActuatorRefusal(
            f"env:sci-math: invalid reference unit {target_unit!r}: {exc}."
        ) from None
    if not pred_unit_str:
        if not gold_q.dimensionless:
            return _fail("quantity", predicted_raw, "missing required unit")
        pred_q = ureg.Quantity(pred_mag, "dimensionless")
    else:
        try:
            pred_q = _run_with_timeout(item_timeout, lambda: ureg.Quantity(pred_mag, pred_unit_str))
        except _MathTimeout:
            return _fail("quantity", predicted_raw, "unit check timed out")
        except Exception as exc:
            _LOG.debug("pint unit parse failed for %r: %s", pred_unit_str, exc)
            return _fail("quantity", predicted_raw, "unknown unit")
    if not pred_q.is_compatible_with(gold_q.units):
        return _fail("quantity", predicted_raw, "dimensional mismatch")
    try:
        converted = float(
            _run_with_timeout(item_timeout, lambda: pred_q.to(gold_q.units).magnitude)
        )
    except _MathTimeout:
        return _fail("quantity", predicted_raw, "unit conversion timed out")
    except Exception as exc:
        _LOG.debug("pint unit conversion failed: %s", exc)
        return _fail("quantity", predicted_raw, "unit conversion failed")
    ok = math.isfinite(converted) and math.isclose(
        converted, float(gold_q.magnitude), rel_tol=rel_tol, abs_tol=abs_tol
    )
    return SciMathOutcome(
        ok, 1.0 if ok else 0.0, "quantity", predicted_raw, "" if ok else "value mismatch"
    )


def _grade_numeric(
    predicted: str,
    pred_norm: str,
    gold_norm: str,
    *,
    rel_tol: float,
    abs_tol: float,
    sig_figs: int | None,
) -> SciMathOutcome:
    if sig_figs is not None:
        got_sf = count_sig_figs(
            _strip_assignment(_strip_math_delimiters(predicted)).strip().rstrip(".")
        )
        if got_sf is None or got_sf != int(sig_figs):
            return _fail("numeric", predicted, f"expected {sig_figs} sig figs, got {got_sf}")
    frac_p = _eval_fraction(pred_norm)
    frac_g = _eval_fraction(gold_norm)
    if frac_p is not None and frac_g is not None:
        ok = frac_p == frac_g or math.isclose(
            float(frac_p), float(frac_g), rel_tol=rel_tol, abs_tol=abs_tol
        )
        return SciMathOutcome(
            ok, 1.0 if ok else 0.0, "numeric", predicted, "" if ok else "numeric mismatch"
        )
    try:
        tree_p = ast.parse(pred_norm, mode="eval")
        tree_g = ast.parse(gold_norm, mode="eval")
        if _free_vars(tree_p) or _free_vars(tree_g):
            return _fail("numeric", predicted, "unexpected free variable")
        val_p = _eval_stdlib_ast(tree_p, {})
        val_g = _eval_stdlib_ast(tree_g, {})
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return _fail("numeric", predicted, "numeric evaluation failed")
    ok = (
        math.isfinite(val_p)
        and math.isfinite(val_g)
        and math.isclose(val_p, val_g, rel_tol=rel_tol, abs_tol=abs_tol)
    )
    return SciMathOutcome(
        ok, 1.0 if ok else 0.0, "numeric", predicted, "" if ok else "numeric mismatch"
    )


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
    **options: Any,
) -> SciMathOutcome:
    """Deterministically grade a scientific math completion against ``reference``.

    Options: ``requires_sympy``, ``requires_pint``, ``item_timeout`` (2.0), ``max_expr_chars``.
    """
    bad = set(options) - _GRADE_OPTIONS
    if bad:
        raise TypeError(
            f"grade_sci_math() got unexpected keyword argument(s): {', '.join(sorted(bad))}"
        )
    req_sym = bool(options.get("requires_sympy", False))
    req_pint = bool(options.get("requires_pint", False))
    item_timeout = float(options.get("item_timeout", 2.0))
    max_expr_chars = int(options.get("max_expr_chars", MAX_EXPR_CHARS))
    gold_raw = str(reference).strip() if reference is not None else ""
    if not gold_raw:
        return _fail(mode, None, "empty reference")
    resolved = mode
    if resolved == "auto":
        if unit or req_pint:
            resolved = "quantity"
        elif req_sym or variables:
            resolved = "symbolic"
        else:
            try:
                resolved = (
                    "symbolic"
                    if _free_vars(ast.parse(_normalize_math_expr(gold_raw), mode="eval"))
                    else "numeric"
                )
            except SyntaxError:
                resolved = "symbolic"
    if resolved == "quantity" or req_pint:
        _require_pint_ureg()
    if resolved == "symbolic" or req_sym:
        _require_sympy()
    predicted = extract_sci_math_answer(completion)
    if predicted is None or not predicted.strip():
        return _fail(resolved, None, "no extractable answer")
    if len(predicted) > max_expr_chars:
        return _fail(resolved, predicted[:80], f"expression exceeds {max_expr_chars} chars")
    if resolved == "quantity":
        return _grade_quantity(
            predicted,
            gold_raw,
            unit,
            rel_tol=rel_tol,
            abs_tol=abs_tol,
            sig_figs=sig_figs,
            max_chars=max_expr_chars,
            item_timeout=item_timeout,
        )
    pred_norm = _normalize_math_expr(predicted)
    gold_norm = _normalize_math_expr(gold_raw)
    try:
        validate_safe_math_expr(pred_norm, max_chars=max_expr_chars, allowed_symbols=variables)
    except ValueError as exc:
        return _fail(resolved, predicted, str(exc))
    try:
        validate_safe_math_expr(gold_norm, max_chars=max_expr_chars, allowed_symbols=variables)
    except ValueError as exc:
        raise ActuatorRefusal(
            f"env:sci-math: unsafe or invalid reference expression: {exc}."
        ) from None
    if resolved == "numeric":
        return _grade_numeric(
            predicted, pred_norm, gold_norm, rel_tol=rel_tol, abs_tol=abs_tol, sig_figs=sig_figs
        )
    all_vars = sorted(
        _free_vars(ast.parse(pred_norm, mode="eval"))
        | _free_vars(ast.parse(gold_norm, mode="eval"))
        | set(variables)
    )
    ok, reason = _sympy_equivalent_in_process(
        pred_norm, gold_norm, all_vars, rel_tol=rel_tol, abs_tol=abs_tol, timeout=item_timeout
    )
    return SciMathOutcome(ok, 1.0 if ok else 0.0, "symbolic", predicted, reason)


_SYSTEM_PROMPT = (
    "Solve the scientific mathematics problem carefully. Put your final expression, "
    "numerical value, or value with units inside \\boxed{...}."
)


def _num_t(
    tid: str, prompt: str, answer: str, rel_tol: float, sig_figs: int | None = None
) -> dict[str, Any]:
    return {
        "id": tid,
        "prompt": prompt,
        "answer": answer,
        "mode": "numeric",
        "rel_tol": rel_tol,
        **({"sig_figs": sig_figs} if sig_figs is not None else {}),
    }


def _sym_t(tid: str, prompt: str, answer: str, variables: tuple[str, ...]) -> dict[str, Any]:
    return {
        "id": tid,
        "prompt": prompt,
        "answer": answer,
        "mode": "symbolic",
        "variables": variables,
        "requires_sympy": True,
    }


def _unit_t(tid: str, prompt: str, answer: str, unit: str) -> dict[str, Any]:
    return {
        "id": tid,
        "prompt": prompt,
        "answer": answer,
        "unit": unit,
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    }


_STARTER_TASKS: tuple[dict[str, Any], ...] = (
    _num_t(
        "scimath_num_01",
        (
            "Compute the kinetic energy (in joules) of a 4.0 kg mass moving at 5.0 m/s. "
            "Reply with only the numeric value in \\boxed{...}."
        ),
        "50",
        1e-4,
    ),
    _num_t(
        "scimath_num_02",
        (
            "A solution has hydrogen ion concentration 1.0e-4 mol/L. What is its pH? Put "
            "only the number inside \\boxed{...}."
        ),
        "4",
        1e-4,
    ),
    _num_t(
        "scimath_num_03",
        (
            "A radioactive isotope has a half-life of 6 hours. What fraction of the original "
            "sample remains after 18 hours? Give an exact fraction or decimal in "
            "\\boxed{...}."
        ),
        "1/8",
        1e-6,
    ),
    _num_t(
        "scimath_num_04",
        (
            "Two resistors of 6 ohms and 3 ohms are connected in parallel. What is their "
            "equivalent resistance in ohms? Reply with only the number in \\boxed{...}."
        ),
        "2",
        1e-6,
    ),
    _num_t(
        "scimath_num_05",
        (
            "An ideal gas at 300 K and 2.0 atm occupies 6.0 L. If compressed isothermally to "
            "4.0 L, what is the final pressure in atm? Put only the number in \\boxed{...}."
        ),
        "3",
        1e-4,
    ),
    _num_t(
        "scimath_num_06",
        (
            "Calculate the molarity (mol/L) of a solution made by dissolving 0.75 mol of "
            "solute in 250 mL of total solution. Put only the number in \\boxed{...}."
        ),
        "3",
        1e-4,
    ),
    _num_t(
        "scimath_num_07",
        (
            "Using g = 9.81 m/s^2, compute the gravitational potential energy (in joules) of "
            "a 2.50 kg block raised by 4.00 m. Give your answer to exactly 3 significant "
            "figures inside \\boxed{...}."
        ),
        "98.1",
        1e-3,
        3,
    ),
    _num_t(
        "scimath_num_08",
        (
            "A laser emits light of wavelength 500 nm (5.00e-7 m). Using c = 3.00e8 m/s, "
            "what is the frequency in Hz? Put only the number in \\boxed{...}."
        ),
        "6e14",
        1e-3,
    ),
    _num_t(
        "scimath_num_09",
        (
            "A sample of density 2.70 g/cm^3 has volume 15.0 cm^3. What is its mass in grams "
            "to 3 significant figures? Put only the number in \\boxed{...}."
        ),
        "40.5",
        1e-3,
        3,
    ),
    _num_t(
        "scimath_num_10",
        (
            "A Carnot heat engine operates between a hot reservoir at 600 K and a cold "
            "reservoir at 300 K. What is its maximum theoretical efficiency as a decimal or "
            "fraction? Put it in \\boxed{...}."
        ),
        "0.5",
        1e-6,
    ),
    _num_t(
        "scimath_num_11",
        (
            "Compute the exact value of the definite integral of 3*x^2 from x = 0 to x = 4. "
            "Put only the number in \\boxed{...}."
        ),
        "64",
        1e-6,
    ),
    _num_t(
        "scimath_num_12",
        (
            "A dilution lowers a 12.0 mol/L stock solution to 0.60 mol/L in a final volume "
            "of 500 mL. How many mL of stock solution are required? Put only the number in "
            "\\boxed{...}."
        ),
        "25",
        1e-4,
    ),
    _sym_t(
        "scimath_sym_01",
        (
            "Differentiate f(x) = x^3 * exp(2*x) with respect to x. Put the simplified "
            "expression in \\boxed{...}."
        ),
        "(3*x**2 + 2*x**3)*exp(2*x)",
        ("x",),
    ),
    _sym_t(
        "scimath_sym_02",
        (
            "Solve the ideal gas equation P*V = n*R*T for T in terms of P, V, n, and R. Put "
            "the expression in \\boxed{...}."
        ),
        "P*V/(n*R)",
        ("P", "V", "n", "R"),
    ),
    _sym_t(
        "scimath_sym_03",
        (
            "Compute the partial derivative of U(x, y) = 3*x^2*y + sin(x*y) with respect to "
            "x. Put the expression in \\boxed{...}."
        ),
        "6*x*y + y*cos(x*y)",
        ("x", "y"),
    ),
    _sym_t(
        "scimath_sym_04",
        (
            "Solve the thin-lens equation 1/f = 1/u + 1/v for the focal length f in terms of "
            "u and v. Put the expression in \\boxed{...}."
        ),
        "(u*v)/(u + v)",
        ("u", "v"),
    ),
    _sym_t(
        "scimath_sym_05",
        (
            "Simplify the trigonometric expression (sin(x) + cos(x))^2 - 2*sin(x)*cos(x) for "
            "real x. Put the simplified result in \\boxed{...}."
        ),
        "1",
        ("x",),
    ),
    _sym_t(
        "scimath_sym_06",
        (
            "Express the escape velocity v from a planet of mass M and radius r with "
            "gravitational constant G, solving (1/2)*m*v^2 = G*M*m/r for v > 0. Put the "
            "expression in \\boxed{...}."
        ),
        "sqrt(2*G*M/r)",
        ("G", "M", "r"),
    ),
    _sym_t(
        "scimath_sym_07",
        (
            "Find the derivative with respect to t of the damped oscillation position x(t) = "
            "A*exp(-k*t)*cos(w*t). Put the expression in \\boxed{...}."
        ),
        "-A*exp(-k*t)*(k*cos(w*t) + w*sin(w*t))",
        ("A", "k", "t", "w"),
    ),
    _sym_t(
        "scimath_sym_08",
        (
            "Compute the indefinite integral of (2*x) / (x^2 + a^2) with respect to x (omit "
            "the constant of integration, assume a > 0). Put the expression in \\boxed{...}."
        ),
        "log(x**2 + a**2)",
        ("x", "a"),
    ),
    _sym_t(
        "scimath_sym_09",
        (
            "From the first-order kinetic decay N(t) = N_0*exp(-k*t), solve for the "
            "half-life t_half where N(t_half) = N_0/2 in terms of k. Put the expression in "
            "\\boxed{...}."
        ),
        "log(2)/k",
        ("k",),
    ),
    _sym_t(
        "scimath_sym_10",
        (
            "Simplify the algebraic difference of squares fraction (a^2 - b^2)/(a - b) + (a "
            "- b) for a != b. Put the simplified expression in \\boxed{...}."
        ),
        "2*a",
        ("a", "b"),
    ),
    _unit_t(
        "scimath_unit_01",
        (
            "Convert a speed of 90 km/h into meters per second (m/s). Include the unit "
            "inside \\boxed{...}."
        ),
        "25 m/s",
        "m/s",
    ),
    _unit_t(
        "scimath_unit_02",
        (
            "A constant force of 15 N moves an object 4.0 m in the direction of the force. "
            "Give the work done with an appropriate energy unit inside \\boxed{...}."
        ),
        "60 J",
        "J",
    ),
    _unit_t(
        "scimath_unit_03",
        (
            "Convert a pressure of 2.0 atm into kilopascals (kPa). Include the unit inside "
            "\\boxed{...}."
        ),
        "202.65 kPa",
        "kPa",
    ),
    _unit_t(
        "scimath_unit_04",
        "Convert a density of 1.25 g/cm^3 into kg/m^3. Include the unit inside \\boxed{...}.",
        "1250 kg/m**3",
        "kg/m**3",
    ),
    _unit_t(
        "scimath_unit_05",
        (
            "A heater supplies 1.5 kW of power for 20 seconds. Give the total energy "
            "delivered with an energy unit inside \\boxed{...}."
        ),
        "30 kJ",
        "kJ",
    ),
    _unit_t(
        "scimath_unit_06",
        (
            "A mass of 3.0 kg accelerates at 4.0 m/s^2. What net force acts on it? Include "
            "the unit inside \\boxed{...}."
        ),
        "12 N",
        "N",
    ),
    _unit_t(
        "scimath_unit_07",
        "Convert a temperature of 25 degC into kelvin (K). Include the unit inside \\boxed{...}.",
        "298.15 K",
        "K",
    ),
    _unit_t(
        "scimath_unit_08",
        (
            "Convert an optical wavelength of 650 nm into micrometers (um). Include the unit "
            "inside \\boxed{...}."
        ),
        "0.65 um",
        "um",
    ),
    _unit_t(
        "scimath_unit_09",
        (
            "Convert a radio frequency of 2.4 GHz into megahertz (MHz). Include the unit "
            "inside \\boxed{...}."
        ),
        "2400 MHz",
        "MHz",
    ),
    _unit_t(
        "scimath_unit_10",
        (
            "Convert a molar concentration of 0.25 mol/L into mmol/L. Include the unit "
            "inside \\boxed{...}."
        ),
        "250 mmol/L",
        "mmol/L",
    ),
)


def _extract_task_fields(target: EnvironmentTask | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        meta = dict(target.metadata)
        return {
            **meta,
            "answer": target.answer if target.answer is not None else meta.get("answer"),
        }
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        merged = {**(dict(raw_meta) if isinstance(raw_meta, Mapping) else {}), **dict(target)}
        if merged.get("answer") is None and merged.get("solution") is not None:
            merged["answer"] = merged["solution"]
        return merged
    return {}


class SciMathEnvironment(RolloutEnvironment):
    """Deterministic scientific math, symbolic equivalence, and SI unit verifier (``env:sci-math``)."""

    name = "sci-math"
    title = "Scientific Math & Units"
    multi_turn = False
    max_turns = 1
    description = (
        "Verifies symbolic algebra, calculus, physics/chemistry formulas, significant figures, "
        "and dimensional/SI unit conversions with anti-DoS bounds and optional [science] SymPy/Pint."
    )

    def __init__(
        self,
        *,
        rel_tol: float = 1e-4,
        abs_tol: float = 1e-6,
        item_timeout: float = 2.0,
        max_expr_chars: int = MAX_EXPR_CHARS,
    ) -> None:
        self.rel_tol = float(rel_tol)
        self.abs_tol = float(abs_tol)
        self.item_timeout = float(item_timeout)
        self.max_expr_chars = int(max_expr_chars)

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=str(e["id"]),
                prompt=str(e["prompt"]),
                answer=str(e["answer"]),
                metadata={k: v for k, v in e.items() if k not in ("id", "prompt", "answer")},
                system_prompt=_SYSTEM_PROMPT,
            )
            for e in _STARTER_TASKS
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        needs_sympy = needs_pint = False
        for number, row in enumerate(rows, start=1):
            fields = _extract_task_fields(row)
            answer = fields.get("answer")
            if answer is None or not str(answer).strip():
                return (
                    "env:sci-math scores each row against 'answer' (or 'solution'), and row "
                    f"{number} has none"
                )
            mode = str(fields.get("mode") or "auto").strip().lower()
            if mode not in ("auto", "numeric", "symbolic", "quantity"):
                return (
                    f"env:sci-math row {number} has unknown mode {mode!r}; expected 'auto', "
                    "'numeric', 'symbolic', or 'quantity'"
                )
            if mode == "quantity" or fields.get("unit") or fields.get("requires_pint"):
                needs_pint = True
            elif mode == "symbolic" or fields.get("requires_sympy") or fields.get("variables"):
                needs_sympy = True
            elif mode == "auto":
                try:
                    needs_sympy = needs_sympy or bool(
                        _free_vars(ast.parse(_normalize_math_expr(str(answer)), mode="eval"))
                    )
                except SyntaxError:
                    needs_sympy = True
        if needs_sympy:
            _require_sympy()
        if needs_pint:
            _require_pint_ureg()
        return None

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        fields = _extract_task_fields(target)
        answer = fields.get("answer")
        if answer is None:
            return 0.0
        vr = fields.get("variables") or ()
        variables = (
            tuple(v.strip() for v in vr.split(",") if v.strip())
            if isinstance(vr, str)
            else tuple(str(v) for v in vr)
        )
        outcome = grade_sci_math(
            completion_text(completion),
            answer,
            mode=str(fields.get("mode") or "auto"),
            unit=str(fields["unit"]) if fields.get("unit") else None,
            rel_tol=float(fields.get("rel_tol", self.rel_tol)),
            abs_tol=float(fields.get("abs_tol", self.abs_tol)),
            sig_figs=int(fields["sig_figs"]) if fields.get("sig_figs") is not None else None,
            variables=variables,
            requires_sympy=bool(fields.get("requires_sympy", False)),
            requires_pint=bool(fields.get("requires_pint", False)),
            item_timeout=self.item_timeout,
            max_expr_chars=self.max_expr_chars,
        )
        return max(0.0, min(1.0, float(outcome.reward)))
