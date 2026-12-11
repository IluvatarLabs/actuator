"""Built-in ``sci-math`` RL environment: scientific math, calculus, formulas, and SI units.

Stdlib numeric, rational, and significant-figure verification works out of the box with zero
extra packages. Full multivariate symbolic equivalence (``sympy``) and dimensional/unit
conversion (``pint``) are imported lazily from the optional ``[science]`` extra; tasks that
require ``sympy`` or ``pint`` fail loudly with ``ActuatorRefusal(..., code="addon_missing",
facts={"addon": "science"})`` when those packages are absent rather than silently returning 0.

Security and anti-DoS guards run before any symbolic parser sees model output:
- strict candidate expression length cap (:data:`MAX_EXPR_CHARS`, 512 chars),
- parenthesis nesting depth and token count bounds,
- AST allowlist blocking dunders, attribute access, subscripts, huge exponents, and nested
  exponentiation towers (such as ``9**9**9``),
- hard per-item wall-clock timeout via POSIX ``ITIMER_REAL`` (or a bounded subprocess worker
  when invoked off the main thread / on Windows) so adversarial model output cannot hang SymPy.
"""

from __future__ import annotations

import ast
import json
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
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*([^\n;]+)",
    re.IGNORECASE,
)
_LATEX_TEXT_WRAPPER = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname|unit|si)\{([^{}]*)\}")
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
_SAFE_UNARY: dict[type[ast.unaryop], Any] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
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

_SCI_NUM_RE = re.compile(
    r"^[+-]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][+-]?\d+)?$"
)
_QUANTITY_SPLIT_RE = re.compile(
    r"^\s*([+-]?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+)?(?:\s*(?:\*|x|×)\s*10\s*(?:\*\*|\^)\s*[({]?[+-]?\d+[)}]?)?)\s*(.*?)\s*$"
)
_SAFE_UNIT_RE = re.compile(r"^[A-Za-z0-9_*/^().\-\s%°µμΩ]+$")

_UREG_LOCK = threading.Lock()
_CACHED_UREG: Any = None


@dataclass(frozen=True)
class SciMathOutcome:
    """Detailed deterministic grading result for one ``env:sci-math`` answer."""

    matched: bool
    reward: float
    mode: str
    predicted: str | None
    reason: str = ""


class _MathTimeout(BaseException):
    """Raised when symbolic verification exceeds its hard per-item wall-clock limit."""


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
        import sympy
    except ImportError as exc:
        raise _science_missing_refusal("sympy", "symbolic equivalence verification") from exc
    return sympy


def _require_pint_ureg() -> Any:
    global _CACHED_UREG
    with _UREG_LOCK:
        if _CACHED_UREG is not None:
            return _CACHED_UREG
    try:
        import pint
    except ImportError as exc:
        raise _science_missing_refusal("pint", "dimensional and unit conversion verification") from exc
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
        ch = text[idx]
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return text[cursor:idx].strip()
    return None


def extract_sci_math_answer(text: str) -> str | None:
    """Extract the final mathematical expression or dimensional quantity from a completion."""
    cleaned = strip_think_block(text)
    if cleaned is None or not cleaned:
        return None
    boxed = _extract_boxed(cleaned)
    if boxed is not None:
        return boxed
    hash_matches = _HASH_ANSWER.findall(cleaned)
    if hash_matches:
        return hash_matches[-1].strip()
    line_matches = _FINAL_ANSWER_LINE.findall(cleaned)
    if line_matches:
        candidate = line_matches[-1].strip().rstrip(".")
        if candidate:
            return candidate
    lines = [line.strip() for line in cleaned.splitlines() if line.strip()]
    return lines[-1].rstrip(".") if lines else None


def _consume_braced(text: str) -> tuple[str | None, str]:
    stripped = text.lstrip()
    if not stripped:
        return None, text
    if stripped[0] != "{":
        return stripped[0], stripped[1:]
    depth = 0
    for idx, ch in enumerate(stripped):
        if ch == "{":
            depth += 1
        elif ch == "}":
            depth -= 1
            if depth == 0:
                return stripped[1:idx], stripped[idx + 1 :]
    return None, text


def _replace_frac(expr: str) -> str:
    out = expr
    for cmd in ("\\dfrac", "\\tfrac", "\\frac"):
        while cmd in out:
            pos = out.find(cmd)
            rest = out[pos + len(cmd) :]
            num, after_num = _consume_braced(rest)
            if num is None:
                break
            den, after_den = _consume_braced(after_num)
            if den is None:
                break
            prefix = out[:pos]
            if prefix and prefix[-1].isdigit():
                out = f"{prefix}+(({num})/({den})){after_den}"
            else:
                out = f"{prefix}(({num})/({den})){after_den}"
    return out


def _replace_sqrt(expr: str) -> str:
    out = expr
    while "\\sqrt" in out:
        pos = out.find("\\sqrt")
        rest = out[pos + len("\\sqrt") :]
        arg, after = _consume_braced(rest)
        if arg is None:
            break
        out = f"{out[:pos]}sqrt({arg}){after}"
    return out


def _strip_math_delimiters(raw: str) -> str:
    text = raw.strip()
    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        text = text[2:-2].strip()
    elif text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text[1:-1].strip()
    elif (text.startswith("\\(") and text.endswith("\\)")) or (
        text.startswith("\\[") and text.endswith("\\]")
    ):
        text = text[2:-2].strip()
    return text


def _strip_assignment(expr: str) -> str:
    # Strip simple LHS assignment like "y = ..." or "f'(x) = ..." or "v = ...".
    match = re.match(r"^(?:[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_,\s]+\))?)\s*=\s*(.+)$", expr.strip())
    return match.group(1).strip() if match else expr.strip()


def _normalize_math_expr(raw: str) -> str:
    text = _strip_math_delimiters(raw)
    text = _strip_assignment(text)
    text = text.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    text = _LATEX_TEXT_WRAPPER.sub(r"\1", text)
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\$"):
        text = text.replace(token, "")
    text = text.replace("$", "")
    text = _replace_frac(text)
    text = _replace_sqrt(text)
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    text = text.replace("\\pi", "pi")
    for latex_name, ascii_name in _GREEK_LATEX:
        text = text.replace(latex_name, ascii_name)
    text = text.replace("\\arcsin", "asin").replace("\\arccos", "acos").replace("\\arctan", "atan")
    for cmd in _LATEX_FUNC_CMDS:
        text = text.replace(cmd, cmd[1:])
    text = text.replace("\\%", "%")
    text = text.replace("^", "**")
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    text = text.strip().rstrip(".")
    # Percent suffix: 50% -> ((50)/100)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", text)
    # Implicit function application like "sin x" or "ln 2" (when not already followed by "(").
    func_alt = "|".join(sorted(_ALLOWED_FUNCS, key=len, reverse=True))
    text = re.sub(
        rf"\b({func_alt})\s+([A-Za-z][A-Za-z0-9_]*|\d+(?:\.\d+)?)\b(?!\s*\()",
        r"\1(\2)",
        text,
    )
    # Implicit multiplication (preserve scientific notation like 1.5e-4 or 3e8).
    text = re.sub(r"(\d)\s*(?![eE][+-]?\d)([a-zA-Z(])", r"\1*\2", text)
    text = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", text)
    text = re.sub(r"\b(pi)\s*([0-9(])", r"\1*\2", text)
    # Space-separated implicit multiplication between identifiers (e.g. "V P" -> "V*P", "a b c" -> "a*b*c").
    for _ in range(4):
        updated = re.sub(
            r"\b([A-Za-z][A-Za-z0-9_]*)\s+([A-Za-z][A-Za-z0-9_]*)\b",
            lambda m: m.group(0) if m.group(1) in _ALLOWED_FUNCS else f"{m.group(1)}*{m.group(2)}",
            text,
        )
        if updated == text:
            break
        text = updated
    # Insert multiplication between known variable/constant and "(" when not an allowed function.
    def _fix_implicit_call(match: re.Match[str]) -> str:
        ident = match.group(1)
        if ident in _ALLOWED_FUNCS:
            return match.group(0)
        return f"{ident}*("

    text = re.sub(r"\b([A-Za-z_][A-Za-z0-9_]*)\s*\(", _fix_implicit_call, text)
    return text.strip()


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
    for sub in ast.walk(node):
        if isinstance(sub, ast.Name) and sub.id not in _ALLOWED_CONSTANTS and sub.id not in _ALLOWED_FUNCS:
            return True
    return False


def _node_has_pow(node: ast.AST) -> bool:
    return any(isinstance(sub, ast.BinOp) and isinstance(sub.op, ast.Pow) for sub in ast.walk(node))


def _pow_depth(node: ast.AST) -> int:
    if isinstance(node, ast.BinOp) and isinstance(node.op, ast.Pow):
        return 1 + max(_pow_depth(node.left), _pow_depth(node.right))
    return max((_pow_depth(child) for child in ast.iter_child_nodes(node)), default=0)


def _const_number(
    node: ast.AST,
    *,
    max_abs: float = _MAX_CONST_FOLD_ABS,
    allow_constants: bool = False,
) -> float | None:
    """Safely constant-fold pure-numeric arithmetic subtrees with strict magnitude bounds.

    Returns ``None`` if the subtree is non-constant (contains variables, calls, or nested powers),
    and raises ``ValueError`` if intermediate arithmetic overflows ``max_abs`` or divides by zero.
    """
    if (
        allow_constants
        and isinstance(node, ast.Name)
        and node.id in _ALLOWED_CONSTANTS
    ):
        return math.pi if node.id == "pi" else math.e
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
        val = float(node.value)
        if not math.isfinite(val):
            raise ValueError("non-finite numeric literal")
        if abs(val) > max_abs:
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
    if isinstance(node, ast.BinOp) and isinstance(
        node.op, (ast.Add, ast.Sub, ast.Mult, ast.Div, ast.FloorDiv, ast.Mod)
    ):
        left = _const_number(node.left, max_abs=max_abs, allow_constants=allow_constants)
        right = _const_number(node.right, max_abs=max_abs, allow_constants=allow_constants)
        if left is None or right is None:
            return None
        if isinstance(node.op, (ast.Div, ast.FloorDiv, ast.Mod)) and right == 0.0:
            raise ValueError("division by zero in constant expression")
        if isinstance(node.op, ast.Add):
            val = left + right
        elif isinstance(node.op, ast.Sub):
            val = left - right
        elif isinstance(node.op, ast.Mult):
            val = left * right
        elif isinstance(node.op, ast.Div):
            val = left / right
        elif isinstance(node.op, ast.FloorDiv):
            val = left // right
        else:
            val = left % right
        if not math.isfinite(val) or abs(val) > max_abs:
            raise ValueError("constant subexpression exceeds safe bound")
        return val
    return None


def validate_safe_math_expr(
    expr: str,
    *,
    max_chars: int = MAX_EXPR_CHARS,
    allowed_symbols: Iterable[str] = (),
) -> str:
    """Validate ``expr`` against strict length, depth, AST allowlist, and anti-DoS bounds.

    Raises ``ValueError`` if ``expr`` exceeds length/depth/node limits, uses disallowed Python
    constructs (dunders, attributes, subscripts, imports, eval/exec), or contains huge/nested
    exponents (such as ``9**9**9``) that could stall or exhaust memory in SymPy.
    """
    if not isinstance(expr, str):
        raise ValueError("expression must be text")  # noqa: TRY004
    stripped = expr.strip()
    if not stripped:
        raise ValueError("empty expression")
    if len(stripped) > max_chars:
        raise ValueError(f"expression length {len(stripped)} exceeds cap of {max_chars} characters")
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
    node_count = 0
    for node in ast.walk(tree):
        node_count += 1
        if node_count > _MAX_AST_NODES:
            raise ValueError(f"expression complexity exceeds {_MAX_AST_NODES} AST nodes")
        if isinstance(node, ast.Expression):
            continue
        if isinstance(node, ast.Constant):
            if isinstance(node.value, bool) or not isinstance(node.value, (int, float)):
                raise ValueError("only numeric literals are allowed")  # noqa: TRY004
            if isinstance(node.value, int) and node.value.bit_length() > 256:
                raise ValueError("integer literal too large")
            if isinstance(node.value, float) and not math.isfinite(node.value):
                raise ValueError("non-finite float literal")
            continue
        if isinstance(node, ast.Name):
            ident = node.id
            if ident.startswith("_") or len(ident) > 16:
                raise ValueError(f"disallowed identifier {ident!r}")
            if (
                ident not in _ALLOWED_FUNCS
                and ident not in _ALLOWED_CONSTANTS
                and ident not in extra_syms
                and not re.fullmatch(r"[A-Za-z][A-Za-z0-9_]{0,11}", ident)
            ):
                raise ValueError(f"disallowed identifier {ident!r}")
            continue
        if isinstance(node, ast.UnaryOp):
            if type(node.op) not in _SAFE_UNARY:
                raise ValueError("unsupported unary operator")
            continue
        if isinstance(node, ast.BinOp):
            if type(node.op) not in _SAFE_BINOPS:
                raise ValueError("unsupported binary operator")
            if isinstance(node.op, ast.Pow):
                # Block right-nested exponent towers (e.g. 9**9**9), chained numeric powers
                # (e.g. (10**100)**100), dangerous symbolic exponent bombs
                # (e.g. 9**(999999999+x), 2**exp(1000), (2**10)**x), and compound huge
                # exponents (e.g. 9**(999999999+1), (x+1)**(5000+1)) before SymPy sees them.
                if _node_has_pow(node.right):
                    raise ValueError("nested exponentiation towers are forbidden")
                if _pow_depth(node) > 2:
                    raise ValueError("nested exponentiation depth exceeds safe bound")
                exp_val = _const_number(node.right, max_abs=_MAX_CONST_FOLD_ABS, allow_constants=True)
                base_val = _const_number(node.left, max_abs=1e100, allow_constants=True)
                if exp_val is None:
                    # Allow clean symbolic exponentials such as e**(2*x), e**(-k*t), 2**n,
                    # x**(n-1), 2**pi while blocking DoS vectors in non-constant exponents.
                    if _node_has_pow(node.left):
                        raise ValueError("chained symbolic exponentiation is forbidden")
                    if base_val is not None and abs(base_val) > 1e6:
                        raise ValueError("large base with non-constant exponent is forbidden")
                    if any(isinstance(sub, ast.Call) for sub in ast.walk(node.right)):
                        raise ValueError("function call inside exponent is forbidden")
                    for sub in ast.walk(node.right):
                        if isinstance(sub, ast.Constant) and isinstance(sub.value, (int, float)):
                            if not math.isfinite(float(sub.value)) or abs(float(sub.value)) > _MAX_SYMBOLIC_EXPONENT:
                                raise ValueError("numeric constant in symbolic exponent exceeds safe bound")
                        elif isinstance(sub, (ast.BinOp, ast.UnaryOp)) and not _node_has_names(sub):
                            folded = _const_number(sub, max_abs=_MAX_CONST_FOLD_ABS, allow_constants=True)
                            if folded is None or abs(folded) > _MAX_SYMBOLIC_EXPONENT:
                                raise ValueError("constant subexpression in symbolic exponent exceeds safe bound")
                    continue
                if _node_has_pow(node.left):
                    if not _node_has_names(node.left):
                        raise ValueError("chained numeric exponentiation is forbidden")
                    if abs(exp_val) > 4:
                        raise ValueError("chained symbolic exponent exceeds safe bound")
                if (
                    isinstance(node.left, ast.Constant)
                    and base_val == 10.0
                    and not _node_has_names(node.left)
                ):
                    if abs(exp_val) > _MAX_TEN_EXPONENT:
                        raise ValueError("power-of-ten exponent exceeds bound")
                elif _node_has_names(node.left):
                    if abs(exp_val) > _MAX_SYMBOLIC_EXPONENT:
                        raise ValueError("symbolic exponent exceeds safe bound")
                elif base_val is not None:
                    is_literal_base = isinstance(node.left, ast.Constant) or (
                        isinstance(node.left, ast.UnaryOp)
                        and isinstance(node.left.operand, ast.Constant)
                    )
                    if not is_literal_base and abs(exp_val) > _MAX_SYMBOLIC_EXPONENT:
                        raise ValueError("compound numeric exponent exceeds safe bound")
                    if abs(exp_val) > _MAX_NUMERIC_EXPONENT:
                        raise ValueError("numeric exponent exceeds safe bound")
                    if abs(base_val) >= 1e6 and abs(exp_val) > 6:
                        raise ValueError("base and exponent magnitude exceed safe bound")
                    if abs(base_val) > 1.0 and abs(exp_val) * math.log10(abs(base_val)) > _MAX_TEN_EXPONENT:
                        raise ValueError("numeric power magnitude exceeds safe bound")
                else:
                    # Non-constant numeric subexpression raised to a power, e.g. (1000+1)**50.
                    if abs(exp_val) > _MAX_SYMBOLIC_EXPONENT:
                        raise ValueError("compound numeric exponent exceeds safe bound")
            continue
        if isinstance(node, ast.Call):
            if (
                not isinstance(node.func, ast.Name)
                or node.func.id not in _ALLOWED_FUNCS
                or node.keywords
                or len(node.args) not in (1, 2)
            ):
                raise ValueError("disallowed function call")
            if len(node.args) == 2 and node.func.id != "log":
                raise ValueError("only log supports 2 arguments")
            continue
        if isinstance(node, (ast.Load, ast.Add, ast.Sub, ast.Mult, ast.Div, ast.Pow, ast.UAdd, ast.USub)):
            continue
        raise ValueError(f"disallowed syntax node {type(node).__name__}")
    return stripped


def count_sig_figs(num_text: str) -> int | None:
    """Count significant figures in a numeric literal (decimal or scientific notation)."""
    cleaned = num_text.strip().replace(",", "")
    if not cleaned:
        return None
    # Convert "1.23 * 10**4" style into "1.23e4" for counting.
    sci_match = re.match(
        r"^([+-]?(?:\d+(?:\.\d*)?|\.\d+))\s*(?:\*|x|×)\s*10\s*(?:\*\*|\^)\s*[({]?[+-]?\d+[)}]?$",
        cleaned,
    )
    if sci_match:
        mantissa = sci_match.group(1)
    else:
        if not _SCI_NUM_RE.match(cleaned):
            return None
        mantissa = re.split(r"[eE]", cleaned, maxsplit=1)[0]
    mantissa = mantissa.lstrip("+-")
    if not mantissa:
        return None
    if "." in mantissa:
        digits = mantissa.replace(".", "").lstrip("0")
        return len(digits) if digits else 1
    digits = mantissa.lstrip("0").rstrip("0")
    return len(digits) if digits else 1


def _eval_stdlib_ast(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_stdlib_ast(node.body, env)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return float(node.value)
    if isinstance(node, ast.Name):
        if node.id == "pi":
            return math.pi
        if node.id == "e":
            return math.e
        if node.id in env:
            return float(env[node.id])
        raise ValueError(f"unknown symbol {node.id!r}")
    if isinstance(node, ast.UnaryOp) and type(node.op) in _SAFE_UNARY:
        return float(_SAFE_UNARY[type(node.op)](_eval_stdlib_ast(node.operand, env)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_stdlib_ast(node.left, env)
        right = _eval_stdlib_ast(node.right, env)
        if isinstance(node.op, ast.Pow):
            if abs(right) > _MAX_TEN_EXPONENT:
                raise ValueError("exponent too large")
            if left < 0 and not float(right).is_integer():
                raise ValueError("complex fractional power")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _STDLIB_FUNCS.get(node.func.id)
        if fn is None or node.keywords:
            raise ValueError("unsupported function")
        if len(node.args) == 1:
            return float(fn(_eval_stdlib_ast(node.args[0], env)))
        if len(node.args) == 2 and node.func.id == "log":
            return float(math.log(_eval_stdlib_ast(node.args[0], env), _eval_stdlib_ast(node.args[1], env)))
    raise ValueError("unsupported AST node")


def _eval_fraction(expr: str) -> Fraction | None:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)) and not isinstance(node.value, bool):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.USub):
            return -_walk(node.operand)
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.UAdd):
            return _walk(node.operand)
        if isinstance(node, ast.BinOp):
            left, right = _walk(node.left), _walk(node.right)
            if isinstance(node.op, ast.Add):
                return left + right
            if isinstance(node.op, ast.Sub):
                return left - right
            if isinstance(node.op, ast.Mult):
                return left * right
            if isinstance(node.op, ast.Div):
                if right == 0:
                    raise ZeroDivisionError
                return left / right
            if isinstance(node.op, ast.Pow) and right.denominator == 1 and abs(right.numerator) <= 20:
                return left ** right.numerator
        raise ValueError("non-rational")

    try:
        return _walk(tree)
    except (ValueError, ZeroDivisionError, OverflowError):
        return None


def _free_vars(tree: ast.AST) -> set[str]:
    out: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in _ALLOWED_FUNCS and node.id not in _ALLOWED_CONSTANTS:
            out.add(node.id)
    return out


def _run_with_timeout(timeout: float, fn: Callable[[], Any]) -> Any:
    """Execute ``fn`` under a hard ``ITIMER_REAL`` timer on POSIX main thread."""
    use_alarm = (
        os.name == "posix"
        and threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
        and hasattr(signal, "ITIMER_REAL")
        and hasattr(signal, "SIGALRM")
    )
    if not use_alarm:
        return fn()

    def _handler(_signum: int, _frame: Any) -> None:
        raise _MathTimeout()

    old_handler = signal.getsignal(signal.SIGALRM)
    old_timer = signal.getitimer(signal.ITIMER_REAL)
    try:
        signal.signal(signal.SIGALRM, _handler)
        signal.setitimer(signal.ITIMER_REAL, max(0.05, float(timeout)))
        return fn()
    finally:
        signal.setitimer(signal.ITIMER_REAL, 0.0)
        signal.signal(signal.SIGALRM, old_handler)
        if old_timer[0] > 0.0 or old_timer[1] > 0.0:
            signal.setitimer(signal.ITIMER_REAL, old_timer[0], old_timer[1])


_SYMPY_WORKER_CODE = r"""
import contextlib, json, math, os, sys
if os.name == "posix":
    with contextlib.suppress(Exception):
        import resource

        def _cap(limit_kind, value):
            soft, hard = resource.getrlimit(limit_kind)
            cap_val = value if hard in (-1, resource.RLIM_INFINITY) else min(value, hard)
            resource.setrlimit(limit_kind, (cap_val, cap_val))

        _cap(resource.RLIMIT_CPU, 5)
        if sys.platform.startswith("linux"):
            _cap(resource.RLIMIT_AS, 1024 * 1024 * 1024)

import sympy
from sympy.parsing.sympy_parser import parse_expr

payload = json.loads(sys.stdin.read())
pred_expr = payload["pred"]
gold_expr = payload["gold"]
var_names = payload["vars"]
rel_tol = float(payload["rel_tol"])
abs_tol = float(payload["abs_tol"])

safe_globals = {
    "__builtins__": {},
    "Symbol": sympy.Symbol,
    "Integer": sympy.Integer,
    "Float": sympy.Float,
    "Rational": sympy.Rational,
    "Pow": sympy.Pow,
    "Add": sympy.Add,
    "Mul": sympy.Mul,
}
safe_locals = {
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

matched = False
if diff == 0:
    matched = True
else:
    free = sorted(p_sym.free_symbols | g_sym.free_symbols, key=lambda s: s.name)
    numeric_ok = True
    checked = 0
    for trial in range(5):
        subs = {sym: 1.37 + 0.59 * idx + 0.83 * trial for idx, sym in enumerate(free)}
        try:
            pv = complex(p_sym.subs(subs).evalf())
            gv = complex(g_sym.subs(subs).evalf())
        except Exception:
            continue
        if abs(pv.imag) > 1e-6 or abs(gv.imag) > 1e-6:
            numeric_ok = False
            break
        if not (math.isfinite(pv.real) and math.isfinite(gv.real)):
            continue
        checked += 1
        if not math.isclose(pv.real, gv.real, rel_tol=max(rel_tol, 1e-4), abs_tol=max(abs_tol, 1e-5)):
            numeric_ok = False
            break
    if numeric_ok:
        try:
            if sympy.simplify(diff) == 0:
                matched = True
            elif sympy.expand(diff) == 0:
                matched = True
            elif checked >= 4:
                matched = True
        except Exception:
            matched = False

print(json.dumps({"matched": bool(matched)}))
"""


def _sympy_equivalent_in_process(
    pred_norm: str,
    gold_norm: str,
    var_names: Sequence[str],
    *,
    rel_tol: float,
    abs_tol: float,
    timeout: float,
) -> tuple[bool, str]:
    sympy = _require_sympy()
    from sympy.parsing.sympy_parser import parse_expr

    use_alarm = (
        os.name == "posix"
        and threading.current_thread() is threading.main_thread()
        and hasattr(signal, "setitimer")
    )
    if not use_alarm:
        # Off main thread or Windows: use a hard-killable isolated subprocess.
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
                [sys.executable, "-I", "-c", _SYMPY_WORKER_CODE],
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
            data = json.loads(proc.stdout.decode("utf-8"))
            return bool(data.get("matched", False)), ""
        except ValueError:
            return False, "symbolic worker malformed output"

    safe_globals = {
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

    def _check() -> bool:
        p_sym = parse_expr(pred_norm, local_dict=safe_locals, global_dict=safe_globals, evaluate=True)
        g_sym = parse_expr(gold_norm, local_dict=safe_locals, global_dict=safe_globals, evaluate=True)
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
                pv.real,
                gv.real,
                rel_tol=max(rel_tol, 1e-4),
                abs_tol=max(abs_tol, 1e-5),
            ):
                return False
        if sympy.expand(diff) == 0:
            return True
        if sympy.simplify(diff) == 0:
            return True
        return checked >= 4

    try:
        ok = bool(_run_with_timeout(timeout, _check))
        return ok, "" if ok else "symbolic mismatch"
    except _MathTimeout:
        return False, "symbolic check timed out"
    except Exception:  # noqa: BLE001 - SymPy raises varied internal exception classes on bad inputs
        return False, "symbolic evaluation error"


def _normalize_unit_text(raw_unit: str) -> str:
    text = _strip_math_delimiters(raw_unit)
    text = _LATEX_TEXT_WRAPPER.sub(r"\1", text)
    text = _replace_frac(text)
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ "):
        text = text.replace(token, " ")
    text = text.replace("\\cdot", "*").replace("·", "*").replace("×", "*")
    text = text.replace("\u2212", "-")
    text = text.replace("\\mu", "u").replace("µ", "u").replace("μ", "u")
    text = text.replace("\\Omega", "ohm").replace("Ω", "ohm")
    text = text.replace("°C", "degC").replace("°F", "degF").replace("°", "deg")
    text = text.replace("Å", "angstrom")
    text = text.replace("{", "(").replace("}", ")")
    text = text.replace("^", "**")
    text = re.sub(r"\s+", " ", text).strip()
    return text


def _split_quantity(raw: str) -> tuple[str | None, str]:
    """Split ``'9.81 m/s^2'`` into ``('9.81', 'm/s**2')``."""
    text = _strip_math_delimiters(raw)
    text = _strip_assignment(text)
    text = _LATEX_TEXT_WRAPPER.sub(r"\1", text)
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ "):
        text = text.replace(token, " ")
    text = text.replace("\\times", "*").replace("\\cdot", "*").replace("\u2212", "-")
    text = text.strip().rstrip(".")
    match = _QUANTITY_SPLIT_RE.match(text)
    if not match:
        return None, ""
    num_part = match.group(1).strip()
    unit_part = _normalize_unit_text(match.group(2))
    return num_part, unit_part


def _eval_numeric_scalar(expr: str, *, max_chars: int = MAX_EXPR_CHARS) -> float | None:
    norm = _normalize_math_expr(expr)
    try:
        validate_safe_math_expr(norm, max_chars=max_chars)
        tree = ast.parse(norm, mode="eval")
    except (ValueError, SyntaxError):
        return None
    if _free_vars(tree):
        return None
    try:
        val = _eval_stdlib_ast(tree, {})
    except (ValueError, ZeroDivisionError, OverflowError):
        return None
    return val if math.isfinite(val) else None


def _validate_safe_unit_expr(unit_str: str) -> None:
    """Validate a normalized Pint unit expression against length, nesting, and exponent DoS."""
    if not unit_str:
        return
    if len(unit_str) > _MAX_UNIT_CHARS or not _SAFE_UNIT_RE.match(unit_str):
        raise ValueError("unsafe or malformed unit")
    _check_nesting_depth(unit_str)
    if "^" in unit_str:
        raise ValueError("unnormalized power operator in unit")
    if re.search(r"\*\*[^)]*\)\s*\*\*", unit_str):
        raise ValueError("chained parenthesized unit power is forbidden")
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
                    _node_has_pow(unode.left)
                    or _node_has_pow(unode.right)
                    or _pow_depth(unode) > 2
                )
            ):
                raise ValueError("nested or chained unit exponent is forbidden")
    idx = 0
    length = len(unit_str)
    while True:
        pos = unit_str.find("**", idx)
        if pos == -1:
            break
        cursor = pos + 2
        while cursor < length and unit_str[cursor].isspace():
            cursor += 1
        if cursor >= length:
            raise ValueError("dangling exponent in unit")
        if unit_str[cursor] == "(":
            depth = 0
            end = -1
            for scan in range(cursor, length):
                if unit_str[scan] == "(":
                    depth += 1
                elif unit_str[scan] == ")":
                    depth -= 1
                    if depth == 0:
                        end = scan
                        break
            if end == -1:
                raise ValueError("unbalanced exponent parenthesis in unit")
            inner = unit_str[cursor + 1 : end].strip()
            if not inner or "**" in inner or "^" in inner:
                raise ValueError("nested power in unit exponent is forbidden")
            try:
                tree = ast.parse(inner, mode="eval")
            except SyntaxError:
                raise ValueError("malformed unit exponent") from None
            exp_val = _const_number(tree.body)
            if exp_val is None or not math.isfinite(exp_val) or abs(exp_val) > _MAX_UNIT_EXPONENT:
                raise ValueError("unit exponent exceeds safe bound")
            after = end + 1
            while after < length and unit_str[after].isspace():
                after += 1
            if unit_str[after : after + 2] == "**":
                raise ValueError("chained unit exponent is forbidden")
            idx = after
        else:
            match = re.match(r"[+-]?(?:\d+(?:\.\d+)?|\.\d+)", unit_str[cursor:])
            if not match:
                raise ValueError("non-numeric unit exponent is forbidden")
            exp_val = float(match.group(0))
            if not math.isfinite(exp_val) or abs(exp_val) > _MAX_UNIT_EXPONENT:
                raise ValueError("unit exponent exceeds safe bound")
            after = cursor + match.end()
            while after < length and unit_str[after].isspace():
                after += 1
            if unit_str[after : after + 2] == "**":
                raise ValueError("chained unit exponent is forbidden")
            idx = after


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
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw[:80], "expression too long")

    pred_num_str, pred_unit_str = _split_quantity(predicted_raw)
    if pred_num_str is None:
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "missing numeric magnitude")
    try:
        _validate_safe_unit_expr(pred_unit_str)
    except ValueError as exc:
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, str(exc))

    gold_num_str, gold_unit_in_ans = _split_quantity(gold_val_raw)
    target_unit = _normalize_unit_text(gold_unit_raw) if gold_unit_raw else gold_unit_in_ans
    if not target_unit:
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "reference missing unit")

    pred_mag = _eval_numeric_scalar(pred_num_str, max_chars=max_chars)
    gold_mag = _eval_numeric_scalar(gold_num_str or gold_val_raw, max_chars=max_chars)
    if pred_mag is None or gold_mag is None:
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "unparseable magnitude")

    if sig_figs is not None:
        got_sf = count_sig_figs(pred_num_str)
        if got_sf is None or got_sf != int(sig_figs):
            return SciMathOutcome(
                False, 0.0, "quantity", predicted_raw, f"expected {sig_figs} sig figs, got {got_sf}"
            )

    try:
        gold_q = ureg.Quantity(gold_mag, target_unit)
    except Exception as exc:  # noqa: BLE001 - pint exception hierarchy is lazily imported
        raise ActuatorRefusal(f"env:sci-math: invalid reference unit {target_unit!r}: {exc}.") from None

    if not pred_unit_str:
        # Dimensionless prediction cannot match a dimensioned reference quantity.
        if not gold_q.dimensionless:
            return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "missing required unit")
        pred_q = ureg.Quantity(pred_mag, "dimensionless")
    else:
        try:
            pred_q = _run_with_timeout(item_timeout, lambda: ureg.Quantity(pred_mag, pred_unit_str))
        except _MathTimeout:
            return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "unit check timed out")
        except Exception:  # noqa: BLE001 - pint raises UndefinedUnitError / TokenError on bad units
            return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "unknown unit")

    # Strict dimensional compatibility gate: e.g. m/s vs m/s^2 is always rejected.
    if not pred_q.is_compatible_with(gold_q.units):
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "dimensional mismatch")

    try:
        converted = float(
            _run_with_timeout(item_timeout, lambda: pred_q.to(gold_q.units).magnitude)
        )
    except _MathTimeout:
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "unit conversion timed out")
    except Exception:  # noqa: BLE001 - pint raises DimensionalityError / OffsetUnitCalculusError
        return SciMathOutcome(False, 0.0, "quantity", predicted_raw, "unit conversion failed")

    ok = math.isfinite(converted) and math.isclose(
        converted, float(gold_q.magnitude), rel_tol=rel_tol, abs_tol=abs_tol
    )
    return SciMathOutcome(ok, 1.0 if ok else 0.0, "quantity", predicted_raw, "" if ok else "value mismatch")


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
    requires_sympy: bool = False,
    requires_pint: bool = False,
    item_timeout: float = 2.0,
    max_expr_chars: int = MAX_EXPR_CHARS,
) -> SciMathOutcome:
    """Deterministically grade a scientific math completion against ``reference``.

    Modes:
    - ``"numeric"``: pure stdlib exact rational / float / sig-fig verification.
    - ``"symbolic"``: anti-DoS AST check + lazy SymPy symbolic simplification & numeric spot-checks.
    - ``"quantity"``: lazy Pint dimensional compatibility + unit conversion + tolerance check.
    - ``"auto"``: selects ``quantity`` if ``unit`` or ``requires_pint`` is set, ``symbolic`` if
      ``requires_sympy`` or reference contains free variables, else ``numeric``.
    """
    gold_raw = str(reference).strip() if reference is not None else ""
    if not gold_raw:
        return SciMathOutcome(False, 0.0, mode, None, "empty reference")

    resolved_mode = mode
    if resolved_mode == "auto":
        if unit or requires_pint:
            resolved_mode = "quantity"
        elif requires_sympy or variables:
            resolved_mode = "symbolic"
        else:
            gold_norm_probe = _normalize_math_expr(gold_raw)
            try:
                probe_tree = ast.parse(gold_norm_probe, mode="eval")
                resolved_mode = "symbolic" if _free_vars(probe_tree) else "numeric"
            except SyntaxError:
                resolved_mode = "symbolic"

    # Fail loudly on missing optional dependencies BEFORE short-circuiting on empty completions
    # so a missing [science] extra is never disguised as a 0.0 reward.
    if resolved_mode == "quantity" or requires_pint:
        _require_pint_ureg()
    if resolved_mode == "symbolic" or requires_sympy:
        _require_sympy()

    predicted = extract_sci_math_answer(completion)
    if predicted is None or not predicted.strip():
        return SciMathOutcome(False, 0.0, resolved_mode, None, "no extractable answer")
    if len(predicted) > max_expr_chars:
        return SciMathOutcome(
            False, 0.0, resolved_mode, predicted[:80], f"expression exceeds {max_expr_chars} chars"
        )

    if resolved_mode == "quantity":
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
        return SciMathOutcome(False, 0.0, resolved_mode, predicted, str(exc))

    try:
        validate_safe_math_expr(gold_norm, max_chars=max_expr_chars, allowed_symbols=variables)
    except ValueError as exc:
        raise ActuatorRefusal(f"env:sci-math: unsafe or invalid reference expression: {exc}.") from None

    if resolved_mode == "numeric":
        if sig_figs is not None:
            num_token = _strip_assignment(_strip_math_delimiters(predicted)).strip().rstrip(".")
            got_sf = count_sig_figs(num_token)
            if got_sf is None or got_sf != int(sig_figs):
                return SciMathOutcome(
                    False,
                    0.0,
                    "numeric",
                    predicted,
                    f"expected {sig_figs} sig figs, got {got_sf}",
                )
        frac_p, frac_g = _eval_fraction(pred_norm), _eval_fraction(gold_norm)
        if frac_p is not None and frac_g is not None:
            if frac_p == frac_g:
                return SciMathOutcome(True, 1.0, "numeric", predicted)
            ok = math.isclose(float(frac_p), float(frac_g), rel_tol=rel_tol, abs_tol=abs_tol)
            return SciMathOutcome(ok, 1.0 if ok else 0.0, "numeric", predicted, "" if ok else "numeric mismatch")
        try:
            tree_p = ast.parse(pred_norm, mode="eval")
            tree_g = ast.parse(gold_norm, mode="eval")
            if _free_vars(tree_p) or _free_vars(tree_g):
                return SciMathOutcome(False, 0.0, "numeric", predicted, "unexpected free variable")
            val_p = _eval_stdlib_ast(tree_p, {})
            val_g = _eval_stdlib_ast(tree_g, {})
        except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
            return SciMathOutcome(False, 0.0, "numeric", predicted, "numeric evaluation failed")
        ok = math.isfinite(val_p) and math.isfinite(val_g) and math.isclose(
            val_p, val_g, rel_tol=rel_tol, abs_tol=abs_tol
        )
        return SciMathOutcome(ok, 1.0 if ok else 0.0, "numeric", predicted, "" if ok else "numeric mismatch")

    # Symbolic mode (SymPy + anti-DoS + hard timeout).
    tree_p = ast.parse(pred_norm, mode="eval")
    tree_g = ast.parse(gold_norm, mode="eval")
    all_vars = sorted(_free_vars(tree_p) | _free_vars(tree_g) | set(variables))
    ok, reason = _sympy_equivalent_in_process(
        pred_norm,
        gold_norm,
        all_vars,
        rel_tol=rel_tol,
        abs_tol=abs_tol,
        timeout=item_timeout,
    )
    return SciMathOutcome(ok, 1.0 if ok else 0.0, "symbolic", predicted, reason)


_SYSTEM_PROMPT = (
    "Solve the scientific mathematics problem carefully. "
    "Put your final expression, numerical value, or value with units inside \\boxed{...}."
)

# 32 curated verified starter tasks spanning:
# - 12 pure-stdlib numeric / rational / sig-fig scientific calculations
# - 10 multivariate symbolic algebra, calculus, and physics/chemistry formulas (SymPy)
# - 10 dimensional analysis & SI unit conversions (Pint)
_STARTER_TASKS: tuple[dict[str, Any], ...] = (
    # --- Pure-stdlib scientific numeric, tolerance & significant-figure tasks (12) ---
    {
        "id": "scimath_num_01",
        "prompt": "Compute the kinetic energy (in joules) of a 4.0 kg mass moving at 5.0 m/s. Reply with only the numeric value in \\boxed{...}.",
        "answer": "50",
        "mode": "numeric",
        "rel_tol": 1e-4,
    },
    {
        "id": "scimath_num_02",
        "prompt": "A solution has hydrogen ion concentration 1.0e-4 mol/L. What is its pH? Put only the number inside \\boxed{...}.",
        "answer": "4",
        "mode": "numeric",
        "rel_tol": 1e-4,
    },
    {
        "id": "scimath_num_03",
        "prompt": "A radioactive isotope has a half-life of 6 hours. What fraction of the original sample remains after 18 hours? Give an exact fraction or decimal in \\boxed{...}.",
        "answer": "1/8",
        "mode": "numeric",
        "rel_tol": 1e-6,
    },
    {
        "id": "scimath_num_04",
        "prompt": "Two resistors of 6 ohms and 3 ohms are connected in parallel. What is their equivalent resistance in ohms? Reply with only the number in \\boxed{...}.",
        "answer": "2",
        "mode": "numeric",
        "rel_tol": 1e-6,
    },
    {
        "id": "scimath_num_05",
        "prompt": "An ideal gas at 300 K and 2.0 atm occupies 6.0 L. If compressed isothermally to 4.0 L, what is the final pressure in atm? Put only the number in \\boxed{...}.",
        "answer": "3",
        "mode": "numeric",
        "rel_tol": 1e-4,
    },
    {
        "id": "scimath_num_06",
        "prompt": "Calculate the molarity (mol/L) of a solution made by dissolving 0.75 mol of solute in 250 mL of total solution. Put only the number in \\boxed{...}.",
        "answer": "3",
        "mode": "numeric",
        "rel_tol": 1e-4,
    },
    {
        "id": "scimath_num_07",
        "prompt": "Using g = 9.81 m/s^2, compute the gravitational potential energy (in joules) of a 2.50 kg block raised by 4.00 m. Give your answer to exactly 3 significant figures inside \\boxed{...}.",
        "answer": "98.1",
        "mode": "numeric",
        "rel_tol": 1e-3,
        "sig_figs": 3,
    },
    {
        "id": "scimath_num_08",
        "prompt": "A laser emits light of wavelength 500 nm (5.00e-7 m). Using c = 3.00e8 m/s, what is the frequency in Hz? Put only the number in \\boxed{...}.",
        "answer": "6e14",
        "mode": "numeric",
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_num_09",
        "prompt": "A sample of density 2.70 g/cm^3 has volume 15.0 cm^3. What is its mass in grams to 3 significant figures? Put only the number in \\boxed{...}.",
        "answer": "40.5",
        "mode": "numeric",
        "rel_tol": 1e-3,
        "sig_figs": 3,
    },
    {
        "id": "scimath_num_10",
        "prompt": "A Carnot heat engine operates between a hot reservoir at 600 K and a cold reservoir at 300 K. What is its maximum theoretical efficiency as a decimal or fraction? Put it in \\boxed{...}.",
        "answer": "0.5",
        "mode": "numeric",
        "rel_tol": 1e-6,
    },
    {
        "id": "scimath_num_11",
        "prompt": "Compute the exact value of the definite integral of 3*x^2 from x = 0 to x = 4. Put only the number in \\boxed{...}.",
        "answer": "64",
        "mode": "numeric",
        "rel_tol": 1e-6,
    },
    {
        "id": "scimath_num_12",
        "prompt": "A dilution lowers a 12.0 mol/L stock solution to 0.60 mol/L in a final volume of 500 mL. How many mL of stock solution are required? Put only the number in \\boxed{...}.",
        "answer": "25",
        "mode": "numeric",
        "rel_tol": 1e-4,
    },
    # --- Multivariate symbolic algebra, calculus & physics/chemistry formulas (10, SymPy) ---
    {
        "id": "scimath_sym_01",
        "prompt": "Differentiate f(x) = x^3 * exp(2*x) with respect to x. Put the simplified expression in \\boxed{...}.",
        "answer": "(3*x**2 + 2*x**3)*exp(2*x)",
        "mode": "symbolic",
        "variables": ("x",),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_02",
        "prompt": "Solve the ideal gas equation P*V = n*R*T for T in terms of P, V, n, and R. Put the expression in \\boxed{...}.",
        "answer": "P*V/(n*R)",
        "mode": "symbolic",
        "variables": ("P", "V", "n", "R"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_03",
        "prompt": "Compute the partial derivative of U(x, y) = 3*x^2*y + sin(x*y) with respect to x. Put the expression in \\boxed{...}.",
        "answer": "6*x*y + y*cos(x*y)",
        "mode": "symbolic",
        "variables": ("x", "y"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_04",
        "prompt": "Solve the thin-lens equation 1/f = 1/u + 1/v for the focal length f in terms of u and v. Put the expression in \\boxed{...}.",
        "answer": "(u*v)/(u + v)",
        "mode": "symbolic",
        "variables": ("u", "v"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_05",
        "prompt": "Simplify the trigonometric expression (sin(x) + cos(x))^2 - 2*sin(x)*cos(x) for real x. Put the simplified result in \\boxed{...}.",
        "answer": "1",
        "mode": "symbolic",
        "variables": ("x",),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_06",
        "prompt": "Express the escape velocity v from a planet of mass M and radius r with gravitational constant G, solving (1/2)*m*v^2 = G*M*m/r for v > 0. Put the expression in \\boxed{...}.",
        "answer": "sqrt(2*G*M/r)",
        "mode": "symbolic",
        "variables": ("G", "M", "r"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_07",
        "prompt": "Find the derivative with respect to t of the damped oscillation position x(t) = A*exp(-k*t)*cos(w*t). Put the expression in \\boxed{...}.",
        "answer": "-A*exp(-k*t)*(k*cos(w*t) + w*sin(w*t))",
        "mode": "symbolic",
        "variables": ("A", "k", "t", "w"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_08",
        "prompt": "Compute the indefinite integral of (2*x) / (x^2 + a^2) with respect to x (omit the constant of integration, assume a > 0). Put the expression in \\boxed{...}.",
        "answer": "log(x**2 + a**2)",
        "mode": "symbolic",
        "variables": ("x", "a"),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_09",
        "prompt": "From the first-order kinetic decay N(t) = N_0*exp(-k*t), solve for the half-life t_half where N(t_half) = N_0/2 in terms of k. Put the expression in \\boxed{...}.",
        "answer": "log(2)/k",
        "mode": "symbolic",
        "variables": ("k",),
        "requires_sympy": True,
    },
    {
        "id": "scimath_sym_10",
        "prompt": "Simplify the algebraic difference of squares fraction (a^2 - b^2)/(a - b) + (a - b) for a != b. Put the simplified expression in \\boxed{...}.",
        "answer": "2*a",
        "mode": "symbolic",
        "variables": ("a", "b"),
        "requires_sympy": True,
    },
    # --- Dimensional analysis & SI unit conversions (10, Pint) ---
    {
        "id": "scimath_unit_01",
        "prompt": "Convert a speed of 90 km/h into meters per second (m/s). Include the unit inside \\boxed{...}.",
        "answer": "25 m/s",
        "unit": "m/s",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_02",
        "prompt": "A constant force of 15 N moves an object 4.0 m in the direction of the force. Give the work done with an appropriate energy unit inside \\boxed{...}.",
        "answer": "60 J",
        "unit": "J",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_03",
        "prompt": "Convert a pressure of 2.0 atm into kilopascals (kPa). Include the unit inside \\boxed{...}.",
        "answer": "202.65 kPa",
        "unit": "kPa",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_04",
        "prompt": "Convert a density of 1.25 g/cm^3 into kg/m^3. Include the unit inside \\boxed{...}.",
        "answer": "1250 kg/m**3",
        "unit": "kg/m**3",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_05",
        "prompt": "A heater supplies 1.5 kW of power for 20 seconds. Give the total energy delivered with an energy unit inside \\boxed{...}.",
        "answer": "30 kJ",
        "unit": "kJ",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_06",
        "prompt": "A mass of 3.0 kg accelerates at 4.0 m/s^2. What net force acts on it? Include the unit inside \\boxed{...}.",
        "answer": "12 N",
        "unit": "N",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_07",
        "prompt": "Convert a temperature of 25 degC into kelvin (K). Include the unit inside \\boxed{...}.",
        "answer": "298.15 K",
        "unit": "K",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_08",
        "prompt": "Convert an optical wavelength of 650 nm into micrometers (um). Include the unit inside \\boxed{...}.",
        "answer": "0.65 um",
        "unit": "um",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_09",
        "prompt": "Convert a radio frequency of 2.4 GHz into megahertz (MHz). Include the unit inside \\boxed{...}.",
        "answer": "2400 MHz",
        "unit": "MHz",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
    {
        "id": "scimath_unit_10",
        "prompt": "Convert a molar concentration of 0.25 mol/L into mmol/L. Include the unit inside \\boxed{...}.",
        "answer": "250 mmol/L",
        "unit": "mmol/L",
        "mode": "quantity",
        "requires_pint": True,
        "rel_tol": 1e-3,
    },
)


def _extract_task_fields(target: EnvironmentTask | Mapping[str, Any] | None) -> dict[str, Any]:
    if isinstance(target, EnvironmentTask):
        meta = dict(target.metadata)
        answer = target.answer if target.answer is not None else meta.get("answer")
        return {**meta, "answer": answer}
    if isinstance(target, Mapping):
        raw_meta = target.get("metadata")
        meta = dict(raw_meta) if isinstance(raw_meta, Mapping) else {}
        merged = {**meta, **dict(target)}
        if merged.get("answer") is None and merged.get("solution") is not None:
            merged["answer"] = merged["solution"]
        return merged
    return {}


class SciMathEnvironment(RolloutEnvironment):
    """Deterministic scientific math, symbolic equivalence, and SI unit verifier (``env:sci-math``)."""

    name = "sci-math"
    title = "Scientific Math & Units"
    description = (
        "Verifies symbolic algebra, calculus, physics/chemistry formulas, significant figures, "
        "and dimensional/SI unit conversions with anti-DoS bounds and optional [science] SymPy/Pint."
    )
    multi_turn = False
    max_turns = 1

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
        out: list[EnvironmentTask] = []
        for entry in _STARTER_TASKS:
            meta = {
                k: v
                for k, v in entry.items()
                if k not in ("id", "prompt", "answer")
            }
            out.append(
                EnvironmentTask(
                    task_id=str(entry["id"]),
                    prompt=str(entry["prompt"]),
                    answer=str(entry["answer"]),
                    metadata=meta,
                    system_prompt=_SYSTEM_PROMPT,
                )
            )
        return out

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        """Validate custom or built-in rows and required ``[science]`` dependencies up front."""
        needs_sympy = False
        needs_pint = False
        for number, row in enumerate(rows, start=1):
            fields = _extract_task_fields(row)
            answer = fields.get("answer")
            if answer is None or not str(answer).strip():
                return (
                    f"env:sci-math scores each row against 'answer' (or 'solution'), and row "
                    f"{number} has none"
                )
            mode = str(fields.get("mode") or "auto").strip().lower()
            if mode not in ("auto", "numeric", "symbolic", "quantity"):
                return (
                    f"env:sci-math row {number} has unknown mode {mode!r}; "
                    "expected 'auto', 'numeric', 'symbolic', or 'quantity'"
                )
            if mode == "quantity" or fields.get("unit") or fields.get("requires_pint"):
                needs_pint = True
            elif mode == "symbolic" or fields.get("requires_sympy") or fields.get("variables"):
                needs_sympy = True
            elif mode == "auto":
                norm = _normalize_math_expr(str(answer))
                try:
                    tree = ast.parse(norm, mode="eval")
                    if _free_vars(tree):
                        needs_sympy = True
                except SyntaxError:
                    needs_sympy = True
        if needs_sympy:
            _require_sympy()
        if needs_pint:
            _require_pint_ureg()
        return None

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        fields = _extract_task_fields(target)
        answer = fields.get("answer")
        if answer is None:
            return 0.0
        variables_raw = fields.get("variables") or ()
        if isinstance(variables_raw, str):
            variables = tuple(v.strip() for v in variables_raw.split(",") if v.strip())
        else:
            variables = tuple(str(v) for v in variables_raw)
        outcome = grade_sci_math(
            text,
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
