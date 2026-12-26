"""Stdlib RL environments: ``math-verify``, ``format-follow``, ``json-schema``, ``sql-exec``."""

from __future__ import annotations

import ast
import contextlib
import json
import math
import operator
import re
import sqlite3
from collections.abc import Callable, Iterable, Mapping, Sequence
from dataclasses import dataclass
from fractions import Fraction
from typing import Any

from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    decode_json_spec,
    extract_fenced_block,
    extract_row_spec,
    given_reference,
    strip_think_block,
    task_fields,
    task_row,
    validate_json_spec_rows,
)
from actuator.probes.packs._loader import load_env_pack

# ── math-verify ──────────────────────────────────────────────────────────────────────────────────
_HASH_ANSWER = re.compile(r"####\s*([^\n]+)")
_STATED = re.compile(
    r"(?:answer[\s*_]*(?:is\b|=|:)|####(?:(?!\s*[^\n\d\\]*[a-z]{2})|(?=[^\n]*\s*\Z)))"
    r"(?:[\s*_`\":$]|\\[(\[])*((?:[^\n.;]|\.(?![\s*`]|$))+)",
    re.I,
)
_MATHS_MARK = re.compile(r"\\?\$|(?<!\\)\\[()\[\]]")
_FIRST_NUMBER = re.compile(
    r"(?<![\w.+*/-])(?<![+*/-]\s)[-(]*\d(?:[\d.\s+*/()-]|(?<=\d)[eE][+-]?\d)*"
)
_BOLD = re.compile(r"(?<!\w)\*\*|\*\*(?!\w)")
_NUMBER = re.compile(r"-?(?:\d{1,3}(?:,\d{3})+|\d+)(?:\.\d+)?(?:[eE][+-]?\d+|/\d+)?%?")
LATEX_WRAPPER = re.compile(r"\\(?:text|mathrm|mathbf|mathit|operatorname|unit|si)\{([^{}]*)\}")
LATEX_SPACING = ("\\left", "\\right", "\\!", "\\,", "\\;", "\\:", "\\ ")
_LATEX_GREEK = re.compile(
    r"\\(alpha|beta|gamma|delta|epsilon|theta|lambda|mu|nu|omega|rho|sigma|tau|phi|psi|Delta|Omega)(?![A-Za-z])"
)
_LATEX_FN = re.compile(
    r"\\(arcsin|arccos|arctan|sinh|cosh|tanh|sin|cos|tan|sec|csc|cot|exp|log|ln)(?![A-Za-z])"
)
_PRE_LATEX = {
    "\u2212": "-",
    "\u00d7": "*",
    "\u00f7": "/",
    **dict.fromkeys((*LATEX_SPACING, "\\$", "$"), ""),
}
_POST_LATEX = {
    "\\cdot": "*",
    "\\times": "*",
    "\\div": "/",
    "\\pi": "pi",
    "\\%": "%",
    "^": "**",
    "{": "(",
    "}": ")",
}
CONSTANTS = {"pi": math.pi, "e": math.e}
FUNCTIONS: dict[str, Callable[..., Any]] = {"sqrt": math.sqrt, "abs": abs}
OPERATORS: dict[type[ast.operator], Callable[[Any, Any], Any]] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.Pow: operator.pow,
}
SIGNS: dict[type[ast.unaryop], Callable[[Any], Any]] = {
    ast.UAdd: operator.pos,
    ast.USub: operator.neg,
}


def swap(text: str, table: Mapping[str, str]) -> str:
    for old, new in table.items():
        text = text.replace(old, new)
    return text


def _braced(text: str) -> tuple[str | None, str]:
    s = text.lstrip()
    if not s:
        return None, text
    if s[0] != "{":
        return s[0], s[1:]
    depth = 0
    for i, ch in enumerate(s):
        depth += (ch == "{") - (ch == "}")
        if depth == 0:
            return s[1:i], s[i + 1 :]
    return None, text


def extract_boxed(text: str) -> str | None:
    start = text.rfind("\\boxed{")
    if start == -1:
        return None
    inside, _ = _braced(text[start + 6 :])
    return None if inside is None else inside.strip()


def extract_math_answer(text: str, *, fallback_number: bool = True) -> str | None:
    cleaned = strip_think_block(text)
    if not cleaned:
        return None
    boxed = extract_boxed(cleaned)
    if boxed is not None:
        return boxed
    said = _STATED.findall(cleaned)
    if said:
        ans = _MATHS_MARK.sub("", said[-1]).strip(' \t\r.,*_`"')
        if ans:
            return ans
    if fallback_number:
        nums = _NUMBER.findall(cleaned)
        if nums:
            return nums[-1].strip()
    last = next((ln.strip() for ln in reversed(cleaned.splitlines()) if ln.strip()), None)
    return last if last is None or fallback_number else last.rstrip(".")


def plain_fractions_and_roots(expr: str) -> str:
    for cmd, arity in (("\\dfrac", 2), ("\\tfrac", 2), ("\\frac", 2), ("\\sqrt", 1)):
        while True:
            at = expr.find(cmd)
            if at == -1:
                break
            first, rest = _braced(expr[at + len(cmd) :])
            if first is None:
                break
            if arity == 1:
                expr = f"{expr[:at]}sqrt({first}){rest}"
                continue
            second, tail = _braced(rest)
            if second is None:
                break
            sep = "+" if at and expr[at - 1].isdigit() else ""
            expr = f"{expr[:at]}{sep}(({first})/({second})){tail}"
    return expr


def strip_math_delimiters(raw: str) -> str:
    text = raw.strip()
    for a, b in (("$$", "$$"), ("$", "$"), ("\\(", "\\)"), ("\\[", "\\]")):
        if text.startswith(a) and text.endswith(b) and len(text) >= len(a) + len(b):
            return text[len(a) : -len(b)].strip()
    return text


def normalize_latex(raw: str, *, functions: frozenset[str] | None = None) -> str:
    text = strip_math_delimiters(raw)
    if functions is not None:
        text = re.sub(r"^[A-Za-z][A-Za-z0-9_']*(?:\([A-Za-z0-9_,\s]+\))?\s*=\s*(?=.)", "", text)
    text = plain_fractions_and_roots(swap(LATEX_WRAPPER.sub(r"\1", text), _PRE_LATEX))
    if functions is not None:
        text = _LATEX_GREEK.sub(lambda m: "lam" if m[1] == "lambda" else m[1], text)
        text = _LATEX_FN.sub(lambda m: re.sub("^arc", "a", m[1]), text)
    text = re.sub(r"(?<=\d),(?=\d{3}(?!\d))", "", swap(text, _POST_LATEX)).strip().rstrip(".")
    text = re.sub(r"(\d+(?:\.\d+)?)\s*%", r"((\1)/100)", text)
    if functions:
        names = "|".join(sorted(functions, key=len, reverse=True))
        text = re.sub(rf"\b({names})\s+([A-Za-z]\w*|\d+(?:\.\d+)?)\b(?!\s*\()", r"\1(\2)", text)
    text = re.sub(r"(\d)\s*(?![eE][+-]?\d)([a-zA-Z(])", r"\1*\2", text)
    text = re.sub(r"(\))\s*([a-zA-Z0-9(])", r"\1*\2", text)
    text = re.sub(r"\b(pi)\s*([0-9(])", r"\1*\2", text)
    if functions is None:
        return text.strip()
    pair = re.compile(r"\b([A-Za-z]\w*)\s+([A-Za-z]\w*)\b")
    for _ in range(4):
        text = pair.sub(lambda m: m[0] if m[1] in functions else f"{m[1]}*{m[2]}", text)
    return re.sub(
        r"\b([A-Za-z_]\w*)\s*\(", lambda m: m[0] if m[1] in functions else f"{m[1]}*(", text
    ).strip()


def evaluate(
    tree: ast.AST,
    names: Mapping[str, float] = CONSTANTS,
    *,
    number: Callable[[Any], Any] = float,
    operators: Mapping[type[ast.operator], Any] = OPERATORS,
    functions: Mapping[str, Callable[..., Any]] = FUNCTIONS,
    max_power: float = 100,
) -> Any:
    def walk(n: ast.AST) -> Any:
        if isinstance(n, ast.Expression):
            return walk(n.body)
        if isinstance(n, ast.Constant) and type(n.value) in (int, float):
            return number(n.value)
        if isinstance(n, ast.Name) and n.id in names:
            return number(names[n.id])
        if isinstance(n, ast.UnaryOp) and type(n.op) in SIGNS:
            return SIGNS[type(n.op)](walk(n.operand))
        if isinstance(n, ast.BinOp) and type(n.op) in operators:
            left = walk(n.left)
            right = walk(n.right)
            if isinstance(n.op, ast.Pow) and (
                abs(right) > max_power or (right % 1 and (left < 0 or number is not float))
            ):
                raise ValueError("exponent too large")
            return number(operators[type(n.op)](left, right))
        if (
            isinstance(n, ast.Call)
            and isinstance(n.func, ast.Name)
            and n.func.id in functions
            and not n.keywords
        ):
            try:
                return number(functions[n.func.id](*(walk(a) for a in n.args)))
            except TypeError as exc:
                raise ValueError("unsupported call") from exc
        raise ValueError("unsupported expression")

    return walk(tree)


def exact_value(expr: str) -> Fraction | None:
    try:
        return evaluate(
            ast.parse(expr, mode="eval"),
            {},
            number=lambda v: Fraction(str(v)),
            functions={},
            max_power=20,
        )
    except (SyntaxError, ValueError, ZeroDivisionError, OverflowError):
        return None


def free_names(tree: ast.AST, known: Iterable[str] = (*CONSTANTS, *FUNCTIONS)) -> set[str]:
    return {n.id for n in ast.walk(tree) if isinstance(n, ast.Name)} - set(known)


def _same_value(prediction: str, reference: str, tol: float = 1e-6) -> bool:
    pred = normalize_latex(re.sub(r"^[a-zA-Z]\s*=\s*", "", prediction.strip()))
    gold = normalize_latex(re.sub(r"^[a-zA-Z]\s*=\s*", "", reference.strip()))
    if not pred or not gold:
        return False
    if pred.replace(" ", "").lower() == gold.replace(" ", "").lower():
        return True
    ep = exact_value(pred)
    eg = exact_value(gold)
    if ep is not None and eg is not None:
        return ep == eg
    try:
        t0 = ast.parse(pred, mode="eval")
        t1 = ast.parse(gold, mode="eval")
    except SyntaxError:
        return False
    names = sorted(free_names(t0))
    if names != sorted(free_names(t1)):
        return False
    tol = max(tol, 1e-5) if names else tol
    for trial in range(5 if names else 1):
        env = {**CONSTANTS, **{n: 1.7 + 0.63 * i + 1.11 * trial for i, n in enumerate(names)}}
        try:
            a = evaluate(t0, env)
            b = evaluate(t1, env)
        except (ValueError, ZeroDivisionError, OverflowError):
            return False
        if not (
            math.isfinite(a) and math.isfinite(b) and math.isclose(a, b, rel_tol=tol, abs_tol=tol)
        ):
            return False
    return True


def gold_answer(reference: str) -> str:
    boxed = extract_boxed(reference)
    if boxed is not None:
        return boxed
    marked = _HASH_ANSWER.findall(reference)
    return (marked[-1] if marked else reference).strip()


def math_equivalent(prediction: str | None, reference: str | None, *, tol: float = 1e-6) -> bool:
    if not prediction or not reference:
        return False
    pred = prediction.strip()
    gold = gold_answer(reference)
    if _same_value(pred, gold, tol):
        return True
    for start, end, ordered in (("{", "}", False), ("(", ")", True), ("", "", False)):
        if not (pred.startswith(start) and pred.endswith(end) and "," in pred):
            continue
        if not (gold.startswith(start) and gold.endswith(end) and "," in gold):
            continue
        sl = slice(len(start), -len(end) or None)
        left = [p.strip() for p in pred[sl].split(",") if p.strip()]
        right = [p.strip() for p in gold[sl].split(",") if p.strip()]
        if len(left) != len(right):
            continue
        for want in right:
            hit = next(
                (p for p in (left[:1] if ordered else left) if _same_value(p, want, tol)), None
            )
            if hit is None:
                break
            left.remove(hit)
        else:
            return True
    return False


def _stated_number(said: str) -> str | None:
    text = normalize_latex(
        _BOLD.sub("", said.rpartition("=")[2]).replace("\\%", "").replace("%", "")
    )
    with contextlib.suppress(SyntaxError):
        if not free_names(ast.parse(text, mode="eval")):
            return text
    found = _FIRST_NUMBER.search(text)
    if found is None:
        return None
    num = found[0].rstrip("+-*/( ")
    return num if num.count("(") == num.count(")") else num.strip("()")


def answers_math(text: str, reference: str, *, tol: float = 1e-6) -> bool:
    said = extract_math_answer(text)
    if said is None:
        return False
    plain_ref = reference.replace("\\%", "").replace("%", "")
    return math_equivalent(said, reference, tol=tol) or math_equivalent(
        _stated_number(said), plain_ref, tol=tol
    )


class MathVerifyEnvironment(RolloutEnvironment):
    name = "math-verify"
    title = "Math Answers"
    description = "Symbolic and numeric math equivalence verifier (GSM8K / MATH style)."

    def __init__(self, *, tolerance: float = 1e-6) -> None:
        self.tolerance = tolerance

    def tasks(self) -> list[EnvironmentTask]:
        return [self._task(p, g, tid) for tid, p, g in load_env_pack("math_verify")]

    def grade_answer(self, text: str, target: Any) -> float:
        gold = task_fields(target, answer_fallback="solution").get("answer")
        return float(gold is not None and answers_math(text, str(gold), tol=self.tolerance))

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        gold = task_fields(task, answer_fallback="solution").get("answer")
        return (
            f"\\boxed{{{gold_answer(str(gold))}}}"
            if gold is not None and str(gold).strip()
            else None
        )


# ── format-follow ────────────────────────────────────────────────────────────────────────────────
_INT_OPS: dict[str, tuple[str, Callable[[int, int], bool]]] = {
    "min_words": ("w", operator.ge),
    "max_words": ("w", operator.le),
    "exact_words": ("w", operator.eq),
    "min_sentences": ("s", operator.ge),
    "max_sentences": ("s", operator.le),
    "min_paragraphs": ("p", operator.ge),
    "exact_paragraphs": ("p", operator.eq),
    "bullet_count": ("b", operator.eq),
    "min_bullets": ("b", operator.ge),
    "numbered_list_count": ("n", operator.eq),
}
_LIST_KINDS = frozenset({"required_keywords", "forbidden_words", "required_sections", "json_keys"})
_STR_KINDS = frozenset({"starts_with", "ends_with", "code_block_lang"})
_BOOL_KINDS = frozenset({"json_valid", "all_uppercase", "all_lowercase", "no_commas"})


def _is_nonneg_int(v: Any) -> bool:
    return isinstance(v, int) and not isinstance(v, bool) and v >= 0


def _count_units(unit: str, text: str) -> int:
    if unit == "w":
        return len(re.findall(r"\b[\w'-]+\b", text))
    if unit == "s":
        return sum(1 for p in re.split(r"[.!?]+(?:\s+|$)", text) if p.strip())
    if unit == "p":
        return sum(1 for p in re.split(r"\n\s*\n", text) if p.strip())
    pat = r"^\s*[-*]\s+\S" if unit == "b" else r"^\s*\d+[.)]\s+\S"
    return sum(1 for ln in text.splitlines() if re.match(pat, ln))


def _meets_format(text: str, kind: str, value: Any) -> bool:
    if kind in _INT_OPS:
        unit, cmp = _INT_OPS[kind]
        return cmp(_count_units(unit, text), value)
    if kind == "required_keywords":
        return all(w.lower() in text.lower() for w in value)
    if kind == "forbidden_words":
        low = text.lower()
        return not any(re.search(rf"(?<!\w){re.escape(w.lower())}(?!\w)", low) for w in value)
    if kind == "required_sections":
        heads = re.findall(r"^[^\S\n]*#{1,6}[^\S\n]+(.+?)[^\S\n]*$", text, re.M)
        return {w.strip().lower() for w in value} <= {h.strip().lower() for h in heads}
    if kind in ("json_keys", "json_valid"):
        try:
            doc = json.loads(extract_fenced_block(text, ("json",)) or text)
        except ValueError:
            return False
        return (
            isinstance(doc, dict) and all(k in doc for k in value)
            if kind == "json_keys"
            else (not value or isinstance(doc, (dict, list)))
        )
    if kind == "starts_with":
        return text.startswith(value)
    if kind == "ends_with":
        return text.endswith(value)
    if kind == "code_block_lang":
        return extract_fenced_block(text, (value,)) is not None
    if kind == "no_commas":
        return (not value) or "," not in text
    if not value:
        return True
    letters = [c for c in text if c.isalpha()]
    return bool(letters) and all(
        map(str.isupper if kind == "all_uppercase" else str.islower, letters)
    )


def _valid_format_value(kind: Any, val: Any) -> bool:
    if not isinstance(kind, str):
        return False
    if kind in _INT_OPS:
        return _is_nonneg_int(val)
    if kind in _LIST_KINDS:
        return isinstance(val, (list, tuple)) and all(
            isinstance(x, str) and bool(x if kind == "json_keys" else x.strip()) for x in val
        )
    if kind in _STR_KINDS:
        return isinstance(val, str) and bool(val.strip())
    return kind in _BOOL_KINDS and isinstance(val, bool)


def _constraints(raw: Any) -> list[tuple[str, Any]]:
    if isinstance(raw, Mapping):
        entries: list[tuple[str, Any]] = [("", raw)]
    elif isinstance(raw, Sequence) and not isinstance(raw, (str, bytes, bytearray)):
        entries = [(f"entry {i}", entry) for i, entry in enumerate(raw, start=1)]
    else:
        raise ValueError(f"constraints must be a mapping or list, got {type(raw).__name__}")
    if not raw:
        raise ValueError("constraints must be non-empty")
    pairs: list[tuple[str, Any]] = []
    for label, entry in entries:
        if not isinstance(entry, Mapping) or not entry:
            raise ValueError(f"{label or 'constraints'} must be a non-empty mapping")
        if label and "kind" in entry:
            if "value" not in entry:
                raise ValueError(f"{label} ({entry['kind']!r}) is missing 'value'")
            items = [(entry["kind"], entry["value"])]
        else:
            items = list(entry.items())
        for kind, val in items:
            if not _valid_format_value(kind, val):
                raise ValueError(f"invalid format constraint {kind!r}={val!r}")
        pairs.extend(items)
    return pairs


def _constraints_problem(raw: Any) -> str | None:
    try:
        _constraints(raw)
    except ValueError as exc:
        return str(exc)
    return None


class FormatFollowEnvironment(RolloutEnvironment):
    name = "format-follow"
    title = "Following Format Rules"
    description = (
        "Verifiable instruction-following constraints (word/bullet/section/JSON/forbidden-word "
        "checks); an answer scores 1 only when it meets every one."
    )

    def tasks(self) -> list[EnvironmentTask]:
        return [
            self._task(p, r, tid, constraints=dict(r))
            for tid, p, r in load_env_pack("format_follow")
        ]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        return validate_json_spec_rows(
            self.name,
            rows,
            key="constraints",
            missing_hint="'constraints' (or 'answer')",
            validator=_constraints_problem,
            invalid_fmt="{label} row {number} has invalid constraints: {problem}",
        )

    def grade_answer(self, text: str, target: Any) -> float:
        answer = (strip_think_block(text) or "").strip()
        rules = decode_json_spec(extract_row_spec(target, "constraints")[0])
        return (
            float(all(_meets_format(answer, k, v) for k, v in _constraints(rules)))
            if answer and rules is not None
            else 0.0
        )

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        return given_reference(task_row(task))


# ── json-schema ──────────────────────────────────────────────────────────────────────────────────
_JSON_TYPES: dict[str, Callable[[Any], bool]] = {
    "object": lambda v: isinstance(v, dict),
    "array": lambda v: isinstance(v, list),
    "string": lambda v: isinstance(v, str),
    "boolean": lambda v: isinstance(v, bool),
    "integer": lambda v: isinstance(v, int) and not isinstance(v, bool),
    "number": lambda v: isinstance(v, (int, float)) and not isinstance(v, bool),
    "null": lambda v: v is None,
}
_JSON_LIMITS: tuple[tuple[str, str, Callable[[Any, Any], bool], str], ...] = (
    ("minLength", "string", lambda v, b: len(v) >= b, "length < {}"),
    ("maxLength", "string", lambda v, b: len(v) <= b, "length > {}"),
    ("pattern", "string", lambda v, b: bool(re.search(b, v)), "does not match {!r}"),
    ("minimum", "number", operator.ge, "value < {}"),
    ("maximum", "number", operator.le, "value > {}"),
    ("exclusiveMinimum", "number", operator.gt, "value <= {}"),
    ("exclusiveMaximum", "number", operator.lt, "value >= {}"),
    ("minItems", "array", lambda v, b: len(v) >= b, "len < {}"),
    ("maxItems", "array", lambda v, b: len(v) <= b, "len > {}"),
)
_BRANCHES = ("allOf", "anyOf", "oneOf")
_KW_CHECKS: dict[str, Callable[[Any], bool]] = {
    **dict.fromkeys(("minLength", "maxLength", "minItems", "maxItems"), _is_nonneg_int),
    **dict.fromkeys(
        ("minimum", "maximum", "exclusiveMinimum", "exclusiveMaximum"),
        lambda v: _JSON_TYPES["number"](v) and math.isfinite(v),
    ),
    **dict.fromkeys((*_BRANCHES, "enum"), lambda v: isinstance(v, (list, tuple))),
    "required": lambda v: isinstance(v, (list, tuple)) and all(isinstance(k, str) for k in v),
    "pattern": lambda v: isinstance(v, str),
    "uniqueItems": lambda v: isinstance(v, bool),
    "additionalProperties": lambda v: isinstance(v, (bool, Mapping)),
    "properties": lambda v: isinstance(v, Mapping) and all(isinstance(k, str) for k in v),
    "items": lambda v: isinstance(v, Mapping),
}


def schema_problem(schema: Any, path: str = "$", parents: tuple[int, ...] = ()) -> str | None:
    if not isinstance(schema, Mapping):
        return f"{path}: schema must be a mapping, got {type(schema).__name__}"
    if len(parents) > 64:
        return f"{path}: exceeds maximum nesting depth (64)"
    if id(schema) in parents:
        return f"{path}: cyclic reference"
    if "type" in schema:
        raw_t = schema["type"]
        kinds = [raw_t] if isinstance(raw_t, str) else raw_t
        if not (
            isinstance(kinds, (list, tuple))
            and kinds
            and all(isinstance(k, str) and k in _JSON_TYPES for k in kinds)
        ):
            return f"{path}.type has invalid JSON Schema type {raw_t!r}"
    for kw, val in schema.items():
        if kw in _KW_CHECKS and not _KW_CHECKS[kw](val):
            return f"{path}.{kw} has invalid value {val!r}"
    if "pattern" in schema:
        try:
            re.compile(schema["pattern"])
        except re.error as exc:
            return f"{path}.pattern is not a valid regex ({exc}): {schema['pattern']!r}"
    below = (*parents, id(schema))
    children: list[tuple[str, Any]] = [
        (f"properties.{k}", s) for k, s in (schema.get("properties") or {}).items()
    ]
    for kw in ("additionalProperties", "items"):
        if kw in schema and not isinstance(schema[kw], bool):
            children.append((kw, schema[kw]))
    for kw in _BRANCHES:
        children.extend((f"{kw}[{i}]", s) for i, s in enumerate(schema.get(kw) or ()))
    for at, sub in children:
        problem = schema_problem(sub, f"{path}.{at}", below)
        if problem is not None:
            return problem
    return None


def _check_json(value: Any, schema: Mapping[str, Any], path: str = "$") -> list[str | None]:
    out: list[str | None] = []

    def want(ok: bool, msg: str) -> None:
        out.append(None if ok else f"{path}: {msg}")

    if "type" in schema:
        t = schema["type"]
        want(
            any(_JSON_TYPES[k](value) for k in ([t] if isinstance(t, str) else t)),
            f"expected {t!r}, got {type(value).__name__}",
        )
    if "const" in schema:
        want(value == schema["const"], f"expected {schema['const']!r}")
    if "enum" in schema:
        want(value in schema["enum"], f"{value!r} not in enum")
    for kw, kind, holds, msg in _JSON_LIMITS:
        if kw in schema and _JSON_TYPES[kind](value):
            want(holds(value, schema[kw]), msg.format(schema[kw]))
    if isinstance(value, dict):
        for key in schema.get("required") or ():
            want(key in value, f"missing required {key!r}")
        props = schema.get("properties") or {}
        for key, sub in props.items():
            if key in value:
                out.extend(_check_json(value[key], sub, f"{path}.{key}"))
        others = schema.get("additionalProperties", True)
        extra = [k for k in value if k not in props]
        if others is False:
            want(not extra, f"unexpected {extra!r}")
        elif isinstance(others, Mapping):
            for key in extra:
                out.extend(_check_json(value[key], others, f"{path}.{key}"))
    elif isinstance(value, list):
        if schema.get("uniqueItems"):
            want(
                len({json.dumps(x, sort_keys=True) for x in value}) == len(value),
                "items must be unique",
            )
        if "items" in schema:
            for i, item in enumerate(value):
                out.extend(_check_json(item, schema["items"], f"{path}[{i}]"))
    for i, sub in enumerate(schema.get("allOf") or ()):
        out.extend(_check_json(value, sub, f"{path}<allOf:{i}>"))
    if "anyOf" in schema:
        want(any(not any(_check_json(value, sub, path)) for sub in schema["anyOf"]), "failed anyOf")
    if "oneOf" in schema:
        hits = sum(not any(_check_json(value, sub, path)) for sub in schema["oneOf"])
        want(hits == 1, f"matched {hits} of oneOf (expected 1)")
    return out


def validate_json_schema(value: Any, schema: Mapping[str, Any]) -> tuple[float, list[str]]:
    problem = schema_problem(schema)
    if problem:
        raise ValueError(f"invalid JSON schema: {problem}")
    checks = _check_json(value, schema)
    errors = [e for e in checks if e]
    if not errors:
        return 1.0, []
    return round(min(0.95, 0.2 + 0.75 * (len(checks) - len(errors)) / len(checks)), 6), errors


def extract_json_payload(completion: str, *, allow_fence: bool = True) -> tuple[bool, Any]:
    cleaned = strip_think_block(completion) or ""
    cands = (cleaned, extract_fenced_block(cleaned, ("json",))) if allow_fence else (cleaned,)
    for cand in cands:
        if cand:
            with contextlib.suppress(ValueError):
                return True, json.loads(cand)
    return False, None


class JsonSchemaEnvironment(RolloutEnvironment):
    name = "json-schema"
    title = "JSON Output"
    description = "Strict JSON validity, required fields, and recursive JSON Schema conformance."

    def __init__(self, *, allow_fence: bool = True) -> None:
        self.allow_fence = allow_fence

    def tasks(self) -> list[EnvironmentTask]:
        return [self._task(p, s, tid, schema=s) for tid, p, s in load_env_pack("json_schema")]

    def rows_problem(self, rows: Iterable[Any]) -> str | None:
        return validate_json_spec_rows(
            self.name,
            rows,
            key="schema",
            missing_hint="a JSON Schema in 'schema' (or 'answer')",
            validator=schema_problem,
            invalid_fmt="{label} row {number} has an invalid schema ({problem})",
        )

    def grade_answer(self, text: str, target: Any) -> float:
        ok, payload = extract_json_payload(text, allow_fence=self.allow_fence)
        raw = extract_row_spec(target, "schema")[0]
        if not ok or raw is None:
            return float(ok)
        schema = decode_json_spec(raw)
        return 0.0 if schema is None else validate_json_schema(payload, schema)[0]

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        return given_reference(task_row(task))


# ── sql-exec ─────────────────────────────────────────────────────────────────────────────────────
_SQL_READS = re.compile(r"^\s*(?:SELECT|WITH)\b", re.I)
_SQL_WRITES = re.compile(
    r"\b(?:INSERT|UPDATE|DELETE|DROP|ALTER|CREATE|ATTACH|DETACH|PRAGMA|REPLACE|VACUUM)\b", re.I
)


@dataclass(frozen=True)
class SQLOutcome:
    valid: bool
    matched: bool
    reward: float
    error: str = ""
    rows: tuple[tuple[Any, ...], ...] = ()


def _run_query(
    conn: sqlite3.Connection, sql: str, max_steps: int
) -> tuple[tuple[tuple[Any, ...], ...], int]:
    budget = iter(range(max_steps // 1000))
    conn.set_progress_handler(lambda: next(budget, None) is None, 1000)
    try:
        cur = conn.execute(sql)
        return tuple(cur.fetchall()), len(cur.description or ())
    finally:
        conn.set_progress_handler(None, 0)


def _cell(v: Any) -> Any:
    if isinstance(v, float):
        return round(v, 5) if math.isfinite(v) else str(v)
    return v.strip() if isinstance(v, str) else v


def _comparable(rows: Iterable[tuple[Any, ...]], *, ordered: bool) -> list[tuple[Any, ...]]:
    out = [tuple(map(_cell, row)) for row in rows]
    return out if ordered else sorted(out, key=lambda r: [(type(c).__name__, str(c)) for c in r])


def evaluate_sql(
    candidate: str,
    setup: str,
    expected: str,
    *,
    order_sensitive: bool = False,
    max_vm_steps: int = 200_000,
) -> SQLOutcome:
    if not _SQL_READS.match(candidate):
        return SQLOutcome(False, False, 0.0, "not a SELECT/WITH query")
    if _SQL_WRITES.search(candidate):
        return SQLOutcome(False, False, 0.0, "forbidden SQL statement")
    conn = sqlite3.connect(":memory:")
    try:
        conn.executescript(setup)
        want, want_cols = _run_query(conn, expected, max_vm_steps)
        try:
            got, got_cols = _run_query(conn, candidate, max_vm_steps)
        except sqlite3.Error as exc:
            return SQLOutcome(False, False, 0.0, str(exc))
    finally:
        conn.close()
    if _comparable(got, ordered=order_sensitive) == _comparable(want, ordered=order_sensitive):
        return SQLOutcome(True, True, 1.0, rows=got)
    return SQLOutcome(
        True, False, 0.25 if got_cols == want_cols else 0.1, "result set mismatch", got
    )


class SQLExecEnvironment(RolloutEnvironment):
    name = "sql-exec"
    title = "SQL Queries"
    description = "In-memory SQLite execution scored by exact result-set equivalence."

    def __init__(self, *, max_vm_steps: int = 200_000) -> None:
        self.max_vm_steps = max_vm_steps

    def tasks(self) -> list[EnvironmentTask]:
        pack = load_env_pack("sql_exec")
        return [
            self._task(p, q, tid, setup_sql=pack["schemas"][s], expected_sql=q, order_sensitive=o)
            for tid, p, s, q, o in pack["tasks"]
        ]

    def grade_answer(self, text: str, target: Any) -> float:
        cleaned = strip_think_block(text) or ""
        fenced = extract_fenced_block(cleaned, ("sql", "sqlite"))
        query = next(
            (s.strip() for s in (cleaned if fenced is None else fenced).split(";") if s.strip()),
            None,
        )
        fields = task_fields(target)
        expected = str(fields.get("expected_sql") or fields.get("answer") or "")
        if query is None or not expected:
            return 0.0
        return evaluate_sql(
            query,
            str(fields.get("setup_sql", "")),
            expected,
            order_sensitive=bool(fields.get("order_sensitive", False)),
            max_vm_steps=self.max_vm_steps,
        ).reward

    def reference(self, task: EnvironmentTask | Mapping[str, Any]) -> str | None:
        row = task_row(task)
        sql = row.get("expected_sql") or row.get("answer")
        return f"```sql\n{sql.strip()}\n```" if isinstance(sql, str) and sql.strip() else None
