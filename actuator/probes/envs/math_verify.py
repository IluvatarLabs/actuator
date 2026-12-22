"""Built-in ``math-verify`` RL environment: stdlib symbolic and numeric math equivalence."""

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
    r"(?:final\s+answer|the\s+answer|answer)\s*(?:is|=|:)\s*([^\n.;]+)", re.IGNORECASE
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
_SAFE_UNARY: dict[type[ast.unaryop], Any] = {ast.UAdd: operator.pos, ast.USub: operator.neg}
_SAFE_FUNCS: dict[str, Any] = {"sqrt": math.sqrt, "abs": abs}


def extract_boxed(text: str) -> str | None:
    """Return the content inside the last ``\\boxed{...}``, supporting nested braces."""
    start = text.rfind(_BOXED)
    if start == -1:
        return None
    cursor = start + len(_BOXED)
    depth = 1
    for idx in range(cursor, len(text)):
        if text[idx] == "{":
            depth += 1
        elif text[idx] == "}":
            depth -= 1
            if depth == 0:
                return text[cursor:idx].strip()
    return None


def extract_math_answer(text: str) -> str | None:
    """Extract the final mathematical answer from a model completion."""
    cleaned = strip_think_block(text)
    if not cleaned:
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
        while (pos := out.find(cmd)) != -1:
            num, after_num = _consume_braced(out[pos + len(cmd) :])
            if num is None:
                break
            den, after_den = _consume_braced(after_num)
            if den is None:
                break
            prefix = out[:pos]
            sep = "+" if prefix and prefix[-1].isdigit() else ""
            out = f"{prefix}{sep}(({num})/({den})){after_den}"
    return out


def _replace_sqrt(expr: str) -> str:
    out = expr
    while (pos := out.find("\\sqrt")) != -1:
        arg, after = _consume_braced(out[pos + len("\\sqrt") :])
        if arg is None:
            break
        out = f"{out[:pos]}sqrt({arg}){after}"
    return out


def _normalize_latex(raw: str) -> str:
    text = raw.strip()
    for left, right in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if text.startswith(left) and text.endswith(right) and len(text) >= len(left) + len(right):
            text = text[len(left) : -len(right)].strip()
            break
    text = text.replace("\u2212", "-").replace("\u00d7", "*").replace("\u00f7", "/")
    text = _LATEX_WRAPPER_RE.sub(r"\1", text)
    for token in ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ", "\\$", "$"):
        text = text.replace(token, "")
    text = _replace_sqrt(_replace_frac(text))
    text = (
        text.replace("\\cdot", "*")
        .replace("\\times", "*")
        .replace("\\div", "/")
        .replace("\\pi", "pi")
        .replace("\\%", "%")
        .replace("^", "**")
    )
    text = text.replace("{", "(").replace("}", ")")
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", text).strip().rstrip(".")
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", text)
    text = re.sub(r"(\d)\s*([a-zA-Z(])", r"\1*\2", text)
    text = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", text)
    return re.sub(r"\b(pi)\s*([0-9(])", r"\1*\2", text).strip()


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
    return {
        n.id
        for n in ast.walk(tree)
        if isinstance(n, ast.Name) and n.id not in ("pi", "e", *_SAFE_FUNCS)
    }


def _eval_fraction(expr: str) -> Fraction | None:
    try:
        tree = ast.parse(expr, mode="eval")
    except SyntaxError:
        return None

    def _walk(node: ast.AST) -> Fraction:
        if isinstance(node, ast.Expression):
            return _walk(node.body)
        if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
            return Fraction(str(node.value))
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            return -_walk(node.operand) if isinstance(node.op, ast.USub) else _walk(node.operand)
        if isinstance(node, ast.BinOp):
            left = _walk(node.left)
            right = _walk(node.right)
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


def _strip_assignment(expr: str) -> str:
    match = re.match(r"^[a-zA-Z]\s*=\s*(.+)$", expr.strip())
    return match.group(1).strip() if match else expr.strip()


def _compare_single(pred_raw: str, gold_raw: str, tol: float = 1e-6) -> bool:
    pred = _normalize_latex(_strip_assignment(pred_raw))
    gold = _normalize_latex(_strip_assignment(gold_raw))
    if not pred or not gold:
        return False
    if pred.replace(" ", "").lower() == gold.replace(" ", "").lower():
        return True
    frac_p = _eval_fraction(pred)
    frac_g = _eval_fraction(gold)
    if frac_p is not None and frac_g is not None:
        return frac_p == frac_g

    try:
        tree_p = ast.parse(pred, mode="eval")
        tree_g = ast.parse(gold, mode="eval")
    except SyntaxError:
        return False
    vars_p = _free_variables(tree_p)
    if vars_p != _free_variables(tree_g):
        return False
    probes = (
        [{}]
        if not vars_p
        else [
            {name: 1.7 + 0.63 * i + 1.11 * t for i, name in enumerate(sorted(vars_p))}
            for t in range(5)
        ]
    )
    close_tol = tol if not vars_p else 1e-5
    for env in probes:
        try:
            val_p = _eval_ast(tree_p, env)
            val_g = _eval_ast(tree_g, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            return False
        if not (
            math.isfinite(val_p)
            and math.isfinite(val_g)
            and math.isclose(val_p, val_g, rel_tol=close_tol, abs_tol=close_tol)
        ):
            return False
    return True


def gold_answer(reference: str) -> str:
    """Return the final answer held in ``reference`` (last ``\\boxed{}``, last ``#### ``, or whole text)."""
    boxed = extract_boxed(reference)
    if boxed is not None:
        return boxed
    hash_matches = _HASH_ANSWER.findall(reference)
    return hash_matches[-1].strip() if hash_matches else reference.strip()


def _match_parts(p_parts: list[str], g_parts: list[str], *, unordered: bool, tol: float) -> bool:
    if len(p_parts) != len(g_parts):
        return False
    if not unordered:
        return all(_compare_single(p, g, tol=tol) for p, g in zip(p_parts, g_parts, strict=True))
    used: set[int] = set()
    for g in g_parts:
        found = next(
            (i for i, p in enumerate(p_parts) if i not in used and _compare_single(p, g, tol=tol)),
            None,
        )
        if found is None:
            return False
        used.add(found)
    return True


def math_equivalent(prediction: str | None, reference: str | None, *, tol: float = 1e-6) -> bool:
    """Return ``True`` if ``prediction`` and ``reference`` are mathematically equivalent."""
    if not prediction or not reference:
        return False
    pred_clean = prediction.strip()
    gold_clean = gold_answer(reference)
    if _compare_single(pred_clean, gold_clean, tol=tol):
        return True
    for left, right, unordered in (("{", "}", True), ("(", ")", False), ("", "", True)):
        p_body = pred_clean
        g_body = gold_clean
        if left:
            if not (
                p_body.startswith(left)
                and p_body.endswith(right)
                and g_body.startswith(left)
                and g_body.endswith(right)
            ):
                continue
            p_body = p_body[1:-1]
            g_body = g_body[1:-1]
        if "," not in g_body or "," not in p_body:
            continue
        p_parts = [p.strip() for p in p_body.split(",") if p.strip()]
        g_parts = [g.strip() for g in g_body.split(",") if g.strip()]
        if _match_parts(p_parts, g_parts, unordered=unordered, tol=tol):
            return True
    return False


_SYSTEM_PROMPT = "Solve the math problem step by step. Put your final answer inside \\boxed{...}."

_STARTER_PROBLEMS: tuple[tuple[str, str, str], ...] = (
    (
        "math_01",
        (
            "A bakery sells croissants for $3 each and muffins for $2 each. If Maya buys 7 "
            "croissants and 5 muffins and pays with a $50 bill, how many dollars in change "
            "does she receive?"
        ),
        "19",
    ),
    (
        "math_02",
        (
            "Compute the exact value of \\frac{3}{4} + \\frac{5}{6} - \\frac{1}{3} as a "
            "simplified fraction."
        ),
        "\\frac{5}{4}",
    ),
    ("math_03", "Solve for x: 5x - 14 = 2x + 19.", "11"),
    (
        "math_04",
        (
            "A train travels 210 miles in 3.5 hours. At the same constant speed, how many "
            "miles will it travel in 5 hours?"
        ),
        "300",
    ),
    (
        "math_05",
        (
            "A jacket originally priced at $160 is discounted by 25%, and then an 8% sales "
            "tax is applied to the discounted price. What is the final price in dollars?"
        ),
        "129.6",
    ),
    ("math_06", "What is the sum of all integers from 1 to 40 inclusive?", "820"),
    (
        "math_07",
        (
            "A rectangle has perimeter 54 cm and its length is twice its width. What is its "
            "area in square centimeters?"
        ),
        "162",
    ),
    ("math_08", "Simplify the algebraic expression: 3(2x - 4) + 2(x + 9).", "8x + 6"),
    (
        "math_09",
        (
            "Two fair six-sided dice are rolled. What is the probability (as a simplified "
            "fraction) that the sum of the two dice is 9?"
        ),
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
        (
            "How many distinct 3-letter arrangements (without repeating letters) can be "
            "formed from the 5 letters A, B, C, D, E?"
        ),
        "60",
    ),
    ("math_13", "If 3^x = 243, what is the value of x?", "5"),
    (
        "math_14",
        (
            "A water tank is 3/8 full. After adding 45 liters of water, it is 3/4 full. What "
            "is the total capacity of the tank in liters?"
        ),
        "120",
    ),
    (
        "math_15",
        "What is the area of a circle with radius 6? Express your answer in terms of \\pi.",
        "36\\pi",
    ),
    (
        "math_16",
        (
            "A class of 25 students has an average test score of 82. When one student's "
            "score is removed, the average becomes 81.5. What was that student's score?"
        ),
        "94",
    ),
    ("math_17", "Evaluate \\sqrt{144} + \\sqrt{169} - \\sqrt{25}.", "20"),
    ("math_18", "Expand and simplify (x + 5)(x - 3).", "x^2 + 2x - 15"),
    (
        "math_19",
        (
            "Alice can paint a room in 6 hours and Bob can paint the same room in 3 hours. "
            "Working together at constant rates, how many hours does it take them to paint "
            "the room?"
        ),
        "2",
    ),
    ("math_20", "What is the remainder when 2^10 is divided by 7?", "2"),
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
            EnvironmentTask(task_id=tid, prompt=p, answer=a, system_prompt=_SYSTEM_PROMPT)
            for tid, p, a in _STARTER_PROBLEMS
        ]

    def score(
        self, state: Any, completion: Any, task: EnvironmentTask | Mapping[str, Any] | None = None
    ) -> float:
        predicted = extract_math_answer(completion_text(completion))
        if predicted is None:
            return 0.0
        target = (
            task
            if task is not None
            else (state.get("task") if isinstance(state, Mapping) else None)
        )
        if isinstance(target, EnvironmentTask):
            gold = target.answer
        elif isinstance(target, Mapping):
            gold = (
                target.get("answer") if target.get("answer") is not None else target.get("solution")
            )
        else:
            gold = None
        return (
            1.0
            if gold is not None and math_equivalent(predicted, str(gold), tol=self.tolerance)
            else 0.0
        )

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        row = task_row(task)
        gold = row.get("answer") if row.get("answer") is not None else row.get("solution")
        return (
            f"\\boxed{{{gold_answer(str(gold))}}}"
            if gold is not None and str(gold).strip()
            else None
        )
