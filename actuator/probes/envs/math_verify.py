"""Built-in ``math-verify`` RL environment: exact symbolic and numeric math equivalence.

Zero external dependencies (stdlib-only). Handles GSM8K ``#### answer``, MATH
``\\boxed{...}`` (including nested braces such as ``\\boxed{\\frac{3}{4}}``), fractions,
mixed numbers, square roots, ``\\pi``, percentages, scientific notation, currency/unit
suffixes, sets/tuples, and univariate polynomial equivalence via randomized point checks.
"""

from __future__ import annotations

import ast
import math
import operator
import re
from collections.abc import Mapping
from fractions import Fraction
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    strip_think_block,
    task_row,
)

__all__ = [
    "MathVerifyEnvironment",
    "extract_boxed",
    "extract_math_answer",
    "gold_answer",
    "math_equivalent",
]

_BOXED = "\\boxed{"
_HASH_ANSWER = re.compile(r"####\s*([^\n]+)")
_FINAL_ANSWER_LINE = re.compile(
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*([^\n.;]+)",
    re.IGNORECASE,
)
_NUMBER_RE = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:/\d+)?%?")
_LATEX_WRAPPER_RE = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname)\{([^{}]*)\}")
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
_SAFE_FUNCS: dict[str, Any] = {
    "sqrt": math.sqrt,
    "abs": abs,
}


def extract_boxed(text: str) -> str | None:
    """Return the content inside the last ``\\boxed{...}``, supporting nested braces."""
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    cursor = start + len(_BOXED)
    depth = 1
    for idx in range(cursor, len(text)):
        char = text[idx]
        if char == "{":
            depth += 1
        elif char == "}":
            depth -= 1
            if depth == 0:
                return text[cursor:idx].strip()
    return None


def extract_math_answer(text: str) -> str | None:
    """Extract the final mathematical answer from a model completion."""
    cleaned = strip_think_block(text)
    if cleaned is None or not cleaned:
        return None
    boxed = extract_boxed(cleaned)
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
    nums = _NUMBER_RE.findall(cleaned)
    if nums:
        return nums[-1].strip()
    return cleaned.splitlines()[-1].strip()


def _replace_frac(expr: str) -> str:
    """Convert ``\\frac{a}{b}`` / ``\\dfrac{a}{b}`` / ``\\tfrac{a}{b}`` to ``((a)/(b))``."""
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
            # Mixed fraction like 2\frac{1}{2} -> (2 + (1)/(2))
            prefix = out[:pos]
            if prefix and prefix[-1].isdigit():
                out = f"{prefix}+(({num})/({den})){after_den}"
            else:
                out = f"{prefix}(({num})/({den})){after_den}"
    return out


def _replace_sqrt(expr: str) -> str:
    """Convert ``\\sqrt{a}`` to ``sqrt(a)``."""
    out = expr
    while "\\sqrt" in out:
        pos = out.find("\\sqrt")
        rest = out[pos + len("\\sqrt") :]
        arg, after = _consume_braced(rest)
        if arg is None:
            break
        out = f"{out[:pos]}sqrt({arg}){after}"
    return out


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


def _normalize_latex(raw: str) -> str:
    """Normalize LaTeX math notation into an algebraic Python-friendly string."""
    text = raw.strip()
    if text.startswith("$$") and text.endswith("$$") and len(text) >= 4:
        text = text[2:-2].strip()
    elif text.startswith("$") and text.endswith("$") and len(text) >= 2:
        text = text[1:-1].strip()
    elif text.startswith("\\(") and text.endswith("\\)"):
        text = text[2:-2].strip()
    elif text.startswith("\\[") and text.endswith("\\]"):
        text = text[2:-2].strip()

    # Strip leading variable assignment like "x = 5" when comparing pure values.
    text = text.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    text = _LATEX_WRAPPER_RE.sub(r"\1", text)
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\$"):
        text = text.replace(token, "")
    text = text.replace("$", "")
    text = _replace_frac(text)
    text = _replace_sqrt(text)
    text = text.replace("\\cdot", "*").replace("\\times", "*").replace("\\div", "/")
    text = text.replace("\\pi", "pi")
    text = text.replace("\\%", "%")
    text = text.replace("^", "**")
    # Convert brace grouping {a} -> (a) after LaTeX commands are expanded.
    text = text.replace("{", "(").replace("}", ")")
    # Strip thousands commas between digits only (keep tuple commas like "1, 2").
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text)
    # Strip trailing period or simple unit word when preceded by a number.
    text = text.strip().rstrip(".")
    # Percent suffix: 50% -> (50/100)
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", text)
    # Implicit multiplication: 2x -> 2*x, 2(x+1) -> 2*(x+1), (x+1)(x-1) -> (x+1)*(x-1), 2pi -> 2*pi
    text = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", text)
    text = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", text)
    text = re.sub(r"\b(pi)\s*([0-9(])", r"\1*\2", text)
    return text.strip()


def _eval_ast(node: ast.AST, env: Mapping[str, float]) -> float:
    if isinstance(node, ast.Expression):
        return _eval_ast(node.body, env)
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
        return float(_SAFE_UNARY[type(node.op)](_eval_ast(node.operand, env)))
    if isinstance(node, ast.BinOp) and type(node.op) in _SAFE_BINOPS:
        left = _eval_ast(node.left, env)
        right = _eval_ast(node.right, env)
        if isinstance(node.op, ast.Pow) and abs(right) > 100:
            raise ValueError("exponent too large")
        return float(_SAFE_BINOPS[type(node.op)](left, right))
    if isinstance(node, ast.Call) and isinstance(node.func, ast.Name):
        fn = _SAFE_FUNCS.get(node.func.id)
        if fn is None or len(node.args) != 1 or node.keywords:
            raise ValueError("unsupported call")
        return float(fn(_eval_ast(node.args[0], env)))
    raise ValueError("unsupported expression node")


def _free_variables(tree: ast.AST) -> set[str]:
    names: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Name) and node.id not in ("pi", "e", *_SAFE_FUNCS):
            names.add(node.id)
    return names


def _eval_fraction(expr: str) -> Fraction | None:
    """Exact rational evaluation when the expression contains only integers/rationals."""
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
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


def _strip_assignment(expr: str) -> str:
    """Strip ``x = `` prefix from single-variable assignments like ``x = 5``."""
    match = re.match(r"^[a-zA-Z]\s*=\s*(.+)$", expr.strip())
    return match.group(1).strip() if match else expr.strip()


def _compare_single(pred_raw: str, gold_raw: str, tol: float = 1e-6) -> bool:
    pred = _normalize_latex(_strip_assignment(pred_raw))
    gold = _normalize_latex(_strip_assignment(gold_raw))
    if not pred or not gold:
        return False
    if pred.replace(" ", "").lower() == gold.replace(" ", "").lower():
        return True

    # 1. Exact rational equivalence (e.g., 3/6 == 0.5 == 50%).
    frac_p, frac_g = _eval_fraction(pred), _eval_fraction(gold)
    if frac_p is not None and frac_g is not None:
        return frac_p == frac_g

    # 2. Numeric or univariate/multivariate algebraic equivalence.
    try:
        tree_p = ast.parse(pred, mode="eval")
        tree_g = ast.parse(gold, mode="eval")
    except SyntaxError:
        return False

    vars_p = _free_variables(tree_p)
    vars_g = _free_variables(tree_g)
    if vars_p != vars_g:
        return False
    if not vars_p:
        try:
            val_p = _eval_ast(tree_p, {})
            val_g = _eval_ast(tree_g, {})
            return math.isfinite(val_p) and math.isfinite(val_g) and math.isclose(
                val_p, val_g, rel_tol=tol, abs_tol=tol
            )
        except (ValueError, ZeroDivisionError, OverflowError):
            return False

    # Symbolic polynomial/rational equivalence across deterministic probe points.
    ordered = sorted(vars_p)
    probe_sets = [
        {name: 1.7 + 0.63 * idx + 1.11 * trial for idx, name in enumerate(ordered)}
        for trial in range(5)
    ]
    for env in probe_sets:
        try:
            val_p = _eval_ast(tree_p, env)
            val_g = _eval_ast(tree_g, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            return False
        if not (
            math.isfinite(val_p)
            and math.isfinite(val_g)
            and math.isclose(val_p, val_g, rel_tol=1e-5, abs_tol=1e-5)
        ):
            return False
    return True


def gold_answer(reference: str) -> str:
    """The final answer a reference holds, as :func:`math_equivalent` compares against it: the
    content of its last ``\\boxed{}``, else its last GSM8K ``#### answer``, else the whole text."""
    gold_extracted = extract_boxed(reference)
    if gold_extracted is not None:
        return gold_extracted
    hash_matches = _HASH_ANSWER.findall(reference)
    return hash_matches[-1].strip() if hash_matches else reference.strip()


def math_equivalent(prediction: str | None, reference: str | None, *, tol: float = 1e-6) -> bool:
    """Return ``True`` if ``prediction`` and ``reference`` are mathematically equivalent."""
    if not prediction or not reference:
        return False
    gold_clean = gold_answer(reference)

    pred_clean = prediction.strip()
    if _compare_single(pred_clean, gold_clean, tol=tol):
        return True

    # Support comma-separated root sets/tuples like "2, -3" or "(1, 2)".
    for left_delim, right_delim, unordered in (("{", "}", True), ("(", ")", False), ("", "", True)):
        p_body, g_body = pred_clean, gold_clean
        if left_delim:
            if not (
                p_body.startswith(left_delim)
                and p_body.endswith(right_delim)
                and g_body.startswith(left_delim)
                and g_body.endswith(right_delim)
            ):
                continue
            p_body, g_body = p_body[1:-1], g_body[1:-1]
        if "," not in g_body or "," not in p_body:
            continue
        p_parts = [part.strip() for part in p_body.split(",") if part.strip()]
        g_parts = [part.strip() for part in g_body.split(",") if part.strip()]
        if len(p_parts) != len(g_parts):
            continue
        if not unordered:
            if all(_compare_single(p, g, tol=tol) for p, g in zip(p_parts, g_parts, strict=True)):
                return True
        else:
            used: set[int] = set()
            matched = True
            for g in g_parts:
                found = next(
                    (
                        idx
                        for idx, p in enumerate(p_parts)
                        if idx not in used and _compare_single(p, g, tol=tol)
                    ),
                    None,
                )
                if found is None:
                    matched = False
                    break
                used.add(found)
            if matched:
                return True
    return False


_SYSTEM_PROMPT = (
    "Solve the math problem step by step. Put your final answer inside \\boxed{...}."
)

_STARTER_PROBLEMS: tuple[tuple[str, str, str], ...] = (
    (
        "math_01",
        "A bakery sells croissants for $3 each and muffins for $2 each. If Maya buys 7 croissants and 5 muffins and pays with a $50 bill, how many dollars in change does she receive?",
        "19",
    ),
    (
        "math_02",
        "Compute the exact value of \\frac{3}{4} + \\frac{5}{6} - \\frac{1}{3} as a simplified fraction.",
        "\\frac{5}{4}",
    ),
    (
        "math_03",
        "Solve for x: 5x - 14 = 2x + 19.",
        "11",
    ),
    (
        "math_04",
        "A train travels 210 miles in 3.5 hours. At the same constant speed, how many miles will it travel in 5 hours?",
        "300",
    ),
    (
        "math_05",
        "A jacket originally priced at $160 is discounted by 25%, and then an 8% sales tax is applied to the discounted price. What is the final price in dollars?",
        "129.6",
    ),
    (
        "math_06",
        "What is the sum of all integers from 1 to 40 inclusive?",
        "820",
    ),
    (
        "math_07",
        "A rectangle has perimeter 54 cm and its length is twice its width. What is its area in square centimeters?",
        "162",
    ),
    (
        "math_08",
        "Simplify the algebraic expression: 3(2x - 4) + 2(x + 9).",
        "8x + 6",
    ),
    (
        "math_09",
        "Two fair six-sided dice are rolled. What is the probability (as a simplified fraction) that the sum of the two dice is 9?",
        "\\frac{1}{9}",
    ),
    (
        "math_10",
        "Find all real solutions to x^2 - 7x + 12 = 0. Write them separated by a comma.",
        "3, 4",
    ),
    (
        "math_11",
        "A right triangle has legs of length 9 and 12. What is the length of its hypotenuse?",
        "15",
    ),
    (
        "math_12",
        "How many distinct 3-letter arrangements (without repeating letters) can be formed from the 5 letters A, B, C, D, E?",
        "60",
    ),
    (
        "math_13",
        "If 3^x = 243, what is the value of x?",
        "5",
    ),
    (
        "math_14",
        "A water tank is 3/8 full. After adding 45 liters of water, it is 3/4 full. What is the total capacity of the tank in liters?",
        "120",
    ),
    (
        "math_15",
        "What is the area of a circle with radius 6? Express your answer in terms of \\pi.",
        "36\\pi",
    ),
    (
        "math_16",
        "A class of 25 students has an average test score of 82. When one student's score is removed, the average becomes 81.5. What was that student's score?",
        "94",
    ),
    (
        "math_17",
        "Evaluate \\sqrt{144} + \\sqrt{169} - \\sqrt{25}.",
        "20",
    ),
    (
        "math_18",
        "Expand and simplify (x + 5)(x - 3).",
        "x^2 + 2x - 15",
    ),
    (
        "math_19",
        "Alice can paint a room in 6 hours and Bob can paint the same room in 3 hours. Working together at constant rates, how many hours does it take them to paint the room?",
        "2",
    ),
    (
        "math_20",
        "What is the remainder when 2^10 is divided by 7?",
        "2",
    ),
)


class MathVerifyEnvironment(RolloutEnvironment):
    """Zero-config symbolic & numeric math verifier environment."""

    name = "math-verify"
    title = "Math Answers"
    description = "Symbolic and numeric math equivalence verifier (GSM8K / MATH style)."
    multi_turn = False
    max_turns = 1

    def __init__(self, *, tolerance: float = 1e-6) -> None:
        self.tolerance = tolerance

    def tasks(self) -> list[EnvironmentTask]:
        return [
            EnvironmentTask(
                task_id=task_id,
                prompt=prompt,
                answer=answer,
                system_prompt=_SYSTEM_PROMPT,
            )
            for task_id, prompt, answer in _STARTER_PROBLEMS
        ]

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        text = completion_text(completion)
        predicted = extract_math_answer(text)
        if predicted is None:
            return 0.0
        target = task if task is not None else (state.get("task") if isinstance(state, Mapping) else None)
        if isinstance(target, EnvironmentTask):
            gold = target.answer
        elif isinstance(target, Mapping):
            gold = target.get("answer")
            if gold is None:
                gold = target.get("solution")
        else:
            gold = None
        if gold is None:
            return 0.0
        return 1.0 if math_equivalent(predicted, str(gold), tol=self.tolerance) else 0.0

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        """The task's gold answer as this environment asks for it, ``\\boxed{answer}``: the gold
        is its ``answer`` (else its ``solution``), as :meth:`score` reads it, cut to the final
        answer it holds (:func:`gold_answer`). ``None`` when the task has no gold."""
        row = task_row(task)
        gold = row.get("answer")
        if gold is None:
            gold = row.get("solution")
        if gold is None or not str(gold).strip():
            return None
        return f"\\boxed{{{gold_answer(str(gold))}}}"
