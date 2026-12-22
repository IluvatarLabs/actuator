"""Parent-side AST test parser, bounded postfix value rebuilder, and cheat detector for ``env:python-exec``."""

from __future__ import annotations

import ast
import json
import math
import operator
import threading
from collections import OrderedDict
from collections.abc import Iterable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.probes.envs._python_exec_ast_cheat import (
    _CHEAT_DESTRUCTIVE_OS as _CHEAT_DESTRUCTIVE_OS,
    _CHEAT_EQUALITY_DUNDERS as _CHEAT_EQUALITY_DUNDERS,
    _CHEAT_EXIT_FUNCS as _CHEAT_EXIT_FUNCS,
    _CHEAT_FRAME_ATTRS as _CHEAT_FRAME_ATTRS,
    _CHEAT_TEST_MODULES as _CHEAT_TEST_MODULES,
    _CHEAT_VERIFIER_NAMES as _CHEAT_VERIFIER_NAMES,
    _CHEAT_WRITE_MODES as _CHEAT_WRITE_MODES,
    _INSPECT_FRAME_FUNCS as _INSPECT_FRAME_FUNCS,
    _branch_returns_literal as _branch_returns_literal,
    _check_cheat_call as _check_cheat_call,
    _check_cheat_nodes as _check_cheat_nodes,
    _check_func_hardcoding as _check_func_hardcoding,
    _classify_mod_call as _classify_mod_call,
    _collect_cheat_imports as _collect_cheat_imports,
    _compare_matched_literals as _compare_matched_literals,
    _extract_visible_io_pairs as _extract_visible_io_pairs,
    _is_trivial_input as _is_trivial_input,
    _literal_call_args as _literal_call_args,
    _safe_ast_literal as _safe_ast_literal,
    _value_matches_expected as _value_matches_expected,
    detect_code_cheat as detect_code_cheat,
)
from actuator.probes.envs.base import EnvironmentTask

_MAX_DEPTH = 100
_RESULT_ITEMS = 50_000
_HASHED_ITEMS = 500
_SET_ITEMS = 500
_LITERAL_ITEMS = 100_000
_ROW_LITERAL_ITEMS = 200_000
_MAX_TESTS_PER_ROW = 200
_MAX_TEST_CHARS = 32_768
_INT_BITS = 1 << 16
_FORMS = (
    "Each test must be one assert line: assert EXPRESSION == VALUE (or !=, <, <=, >, >=, in, "
    "not in, or is / is not with None, True or False; VALUE may also come first), assert "
    "EXPRESSION, assert not EXPRESSION, assert math.isclose(EXPRESSION, VALUE), or assert "
    "abs(EXPRESSION - VALUE) < TOLERANCE, where VALUE is written out as plain Python values "
    "(numbers, text, lists, tuples, sets, dicts, None, True, False) and EXPRESSION calls the "
    "model's code without comparing anything itself. Tests in any other form need a Docker task "
    "set (harbor:), which runs each task's own test files"
)


class _Unsupported(Exception):
    """A test this environment cannot check soundly; the message says why, in plain words."""


class _TooLarge(_Unsupported):
    def __init__(self) -> None:
        super().__init__(
            f"it writes out a value too large to check (more than {_LITERAL_ITEMS:,} items, a set "
            f"or dict hashing more than {_SET_ITEMS:,} items, or a whole number of more than {_INT_BITS:,} bits)"
        )


_COMPARE: dict[type, Any] = {
    ast.Eq: operator.eq,
    ast.NotEq: operator.ne,
    ast.Lt: operator.lt,
    ast.LtE: operator.le,
    ast.Gt: operator.gt,
    ast.GtE: operator.ge,
    ast.Is: operator.is_,
    ast.IsNot: operator.is_not,
    ast.In: lambda a, b: a in b,
    ast.NotIn: lambda a, b: a not in b,
}
_BUILDERS: dict[str, Any] = {
    "set": set,
    "frozenset": frozenset,
    "tuple": tuple,
    "list": list,
    "dict": dict,
    "float": float,
    "int": int,
    "complex": complex,
    "str": str,
    "bytes": bytes,
    "bool": bool,
    "range": range,
}
_MATH_CONSTANTS = {"inf": math.inf, "nan": math.nan, "pi": math.pi, "e": math.e, "tau": math.tau}
_ARITHMETIC: dict[type, Any] = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
_UNARY_OPS: dict[type, Any] = {
    ast.USub: operator.neg,
    ast.UAdd: operator.pos,
    ast.Invert: operator.invert,
}
_SEQUENCES = (str, bytes, list, tuple)
_SIZED = (*_SEQUENCES, set, frozenset, dict, range)
_SCALARS = (type(None), bool, int, float, str)
_CONTAINERS = {"list": list, "tuple": tuple, "set": set, "frozenset": frozenset}


class _ParseBudget:
    __slots__ = ("hashed", "items")

    def __init__(self, *, items: int = _LITERAL_ITEMS, hashed: int = _HASHED_ITEMS) -> None:
        self.items = items
        self.hashed = hashed

    def spend_items(self, count: int) -> None:
        if count > self.items:
            raise _TooLarge
        self.items -= count

    def spend_hashed(self, count: int) -> None:
        if count > self.hashed:
            raise _TooLarge
        self.hashed -= count


def _spend_hashed(values: Iterable[Any], budget: _ParseBudget) -> None:
    stack = list(values)
    while stack:
        item = stack.pop()
        if isinstance(item, int) and not isinstance(item, bool):
            budget.spend_hashed(1 + item.bit_length() // 64)
        else:
            budget.spend_hashed(1)
            if isinstance(item, (tuple, frozenset)):
                stack.extend(item)


def _scalar_weight(value: Any) -> int:
    if isinstance(value, (str, bytes)):
        return 1 + len(value)
    if isinstance(value, int) and not isinstance(value, bool):
        if value.bit_length() > _INT_BITS:
            raise _TooLarge
        return 1 + value.bit_length() // 64
    return 1


def _items(nodes: Iterable[ast.AST], budget: _ParseBudget) -> tuple[list[Any], int]:
    items = []
    weight = 1
    budget.spend_items(1)
    for node in nodes:
        val, sz = _valued(node, budget)
        weight += sz
        if weight > _LITERAL_ITEMS:
            raise _TooLarge
        items.append(val)
    return items, weight


def _dict_keys_for_budget(args: Sequence[Any], kwargs: Mapping[str, Any]) -> list[Any]:
    keys: list[Any] = list(kwargs)
    if args and isinstance(args[0], dict):
        keys.extend(args[0])
    elif args and isinstance(args[0], _SIZED):
        keys.extend(
            e[0]
            if isinstance(e, _SEQUENCES) and len(e) == 2
            else (next(iter(e)) if isinstance(e, (set, frozenset)) and len(e) == 2 else e)
            for e in args[0]
        )
    return keys


def _valued_binop(node: ast.BinOp, budget: _ParseBudget) -> tuple[Any, int]:
    (left, lw), (right, rw) = _valued(node.left, budget), _valued(node.right, budget)
    nums = all(
        isinstance(x, (int, float, complex)) and not isinstance(x, bool) for x in (left, right)
    )
    weight: int | None = None
    if nums and isinstance(node.op, ast.Pow):
        if abs(right) > 1000 or (isinstance(left, int) and abs(left) > 2**64):
            raise _TooLarge
    elif nums:
        if isinstance(left, int) and isinstance(right, int):
            bits = (left.bit_length(), right.bit_length())
            if {ast.Add: max(bits) + 1, ast.Sub: max(bits) + 1, ast.Mult: sum(bits)}.get(
                type(node.op), 0
            ) > _INT_BITS:
                raise _TooLarge
    elif isinstance(node.op, ast.Mult):
        cnt, seq, sz = (left, right, rw) if isinstance(left, int) else (right, left, lw)
        if not isinstance(cnt, int) or not isinstance(seq, _SEQUENCES):
            raise _Unsupported("not a plain value")
        extra = max(cnt, 0) * (sz - 1)
        weight = 1 + extra
        if weight > _LITERAL_ITEMS:
            raise _TooLarge
        budget.spend_items(extra)
    elif (
        isinstance(node.op, ast.Add) and type(left) is type(right) and isinstance(left, _SEQUENCES)
    ):
        weight = lw + rw - 1
        if weight > _LITERAL_ITEMS:
            raise _TooLarge
        budget.spend_items(weight)
    else:
        raise _Unsupported("not a plain value")
    try:
        value = _ARITHMETIC[type(node.op)](left, right)
    except (ArithmeticError, ValueError, TypeError):
        raise _Unsupported("arithmetic that fails") from None
    if weight is None:
        weight = _scalar_weight(value)
        if weight > _LITERAL_ITEMS:
            raise _TooLarge
        budget.spend_items(weight)
    return value, weight


def _valued_call(node: ast.Call, budget: _ParseBudget) -> tuple[Any, int]:
    assert isinstance(node.func, ast.Name)
    values, given = _items([*node.args, *(kw.value for kw in node.keywords)], budget)
    args = values[: len(node.args)]
    name = node.func.id
    kwargs = {kw.arg: val for kw, val in zip(node.keywords, values[len(node.args) :], strict=True)}
    int_args = [a for a in values if isinstance(a, int) and not isinstance(a, bool)]
    if name in ("bytes", "range") and any(abs(a) > _LITERAL_ITEMS for a in int_args):
        raise _TooLarge
    if (
        name == "bytes"
        and int_args
        and (max(int_args) > _LITERAL_ITEMS or max(int_args) > budget.items)
    ):
        raise _TooLarge
    if name in ("set", "frozenset", "dict"):
        if sum(len(a) for a in values if isinstance(a, _SIZED)) + len(kwargs) > _SET_ITEMS:
            raise _TooLarge
        if name == "dict":
            _spend_hashed(_dict_keys_for_budget(args, kwargs), budget)
        elif args and isinstance(args[0], _SIZED):
            _spend_hashed(args[0], budget)
    if name in ("tuple", "list", "set", "frozenset", "dict"):
        if 2 * given + 1 > _LITERAL_ITEMS:
            raise _TooLarge
        budget.spend_items(given)
    elif (name == "str" or (name == "bytes" and not int_args)) and (
        64 * given > _LITERAL_ITEMS or 64 * given > budget.items + given
    ):
        raise _TooLarge
    elif name == "int" and any(
        isinstance(a, (str, bytes)) and 6 * len(a) > _INT_BITS for a in values
    ):
        raise _TooLarge
    try:
        value = _BUILDERS[name](*args, **kwargs)
    except (ValueError, TypeError, OverflowError, LookupError):
        raise _Unsupported("a value that cannot be built") from None
    if name in ("tuple", "list", "set", "frozenset", "dict"):
        return value, 2 * given + 1
    fw = 1 + len(value) if isinstance(value, range) else _scalar_weight(value)
    if fw > _LITERAL_ITEMS:
        raise _TooLarge
    budget.spend_items(max(fw - given, 0))
    return value, fw


def _valued(node: ast.AST, budget: _ParseBudget) -> tuple[Any, int]:
    if isinstance(node, ast.Constant):
        w = _scalar_weight(node.value)
        if w > _LITERAL_ITEMS:
            raise _TooLarge
        budget.spend_items(w)
        return node.value, w
    if isinstance(node, (ast.Tuple, ast.List, ast.Set)):
        if isinstance(node, ast.Set) and len(node.elts) > _SET_ITEMS:
            raise _TooLarge
        items, w = _items(node.elts, budget)
        if isinstance(node, ast.Set):
            _spend_hashed(items, budget)
        try:
            return {ast.Tuple: tuple, ast.List: list, ast.Set: set}[type(node)](items), w
        except TypeError:
            raise _Unsupported("not a plain value") from None
    if isinstance(node, ast.Dict):
        if any(k is None for k in node.keys):
            raise _Unsupported("not a plain value")
        if len(node.keys) > _SET_ITEMS:
            raise _TooLarge
        items, w = _items(
            (p for pair in zip(node.keys, node.values, strict=True) for p in pair), budget
        )
        _spend_hashed(items[0::2], budget)
        try:
            return dict(zip(items[0::2], items[1::2], strict=True)), w
        except TypeError:
            raise _Unsupported("not a plain value") from None
    if isinstance(node, ast.UnaryOp) and type(node.op) in _UNARY_OPS:
        opnd, _ = _valued(node.operand, budget)
        if isinstance(opnd, bool) or not isinstance(opnd, (int, float, complex)):
            raise _Unsupported("not a plain value")
        try:
            val = _UNARY_OPS[type(node.op)](opnd)
        except TypeError:
            raise _Unsupported("arithmetic that fails") from None
        w = _scalar_weight(val)
        if w > _LITERAL_ITEMS:
            raise _TooLarge
        return val, w
    if isinstance(node, ast.BinOp) and type(node.op) in _ARITHMETIC:
        return _valued_binop(node, budget)
    if (
        isinstance(node, ast.Attribute)
        and isinstance(node.value, ast.Name)
        and node.value.id == "math"
        and node.attr in _MATH_CONSTANTS
    ):
        budget.spend_items(1)
        return _MATH_CONSTANTS[node.attr], 1
    if (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id in _BUILDERS
        and not any(isinstance(a, ast.Starred) for a in node.args)
        and all(kw.arg is not None for kw in node.keywords)
    ):
        return _valued_call(node, budget)
    raise _Unsupported("not a plain value")


def _try_literal(node: ast.AST, budget: _ParseBudget) -> tuple[bool, Any]:
    saved = (budget.items, budget.hashed)
    try:
        return True, _valued(node, budget)[0]
    except _TooLarge:
        raise
    except (_Unsupported, RecursionError, MemoryError):
        budget.items, budget.hashed = saved
        return False, None


def _isclose(node: ast.AST) -> bool:
    return isinstance(node, ast.Call) and (
        (isinstance(node.func, ast.Name) and node.func.id in ("isclose", "allclose"))
        or (isinstance(node.func, ast.Attribute) and node.func.attr in ("isclose", "allclose"))
    )


def _expression(node: ast.AST) -> str:
    for inner in ast.walk(node):
        if isinstance(inner, ast.Compare) or _isclose(inner):
            raise _Unsupported(
                (
                    "the expression it checks makes a comparison itself, so the model's own "
                    "objects would decide it; compare outside the expression, against a "
                    "written-out value"
                )
            )
        if isinstance(inner, (ast.Await, ast.Yield, ast.YieldFrom)):
            raise _Unsupported("it is not a plain expression")
    src = ast.unparse(node)
    try:
        compile(src, "<test>", "eval")
    except (SyntaxError, ValueError):
        raise _Unsupported("it is not a plain expression") from None
    return src


def _absdiff(node: ast.AST, budget: _ParseBudget) -> tuple[ast.AST, Any, bool] | None:
    if not (
        isinstance(node, ast.Call)
        and isinstance(node.func, ast.Name)
        and node.func.id == "abs"
        and len(node.args) == 1
        and not node.keywords
        and isinstance(node.args[0], ast.BinOp)
        and isinstance(node.args[0].op, ast.Sub)
    ):
        return None
    left = node.args[0].left
    right = node.args[0].right
    saved = (budget.items, budget.hashed)
    (lok, lval), (rok, rval) = _try_literal(left, budget), _try_literal(right, budget)
    if rok and not lok:
        return left, rval, True
    if lok and not rok:
        return right, lval, False
    budget.items, budget.hashed = saved
    return None


def _judge_isclose(node: ast.Call, found: list[ast.AST], budget: _ParseBudget) -> tuple[Any, ...]:
    fn = node.func
    assert isinstance(fn, (ast.Name, ast.Attribute))
    named = fn.id if isinstance(fn, ast.Name) else fn.attr
    if named != "isclose" or not (
        isinstance(fn, ast.Name) or (isinstance(fn.value, ast.Name) and fn.value.id == "math")
    ):
        raise _Unsupported("only math.isclose is checked, not other closeness functions")
    if len(node.args) != 2 or any(isinstance(a, ast.Starred) for a in node.args):
        raise _Unsupported("math.isclose takes the expression and one written-out value")
    kwargs: dict[str, Any] = {}
    for kw in node.keywords:
        ok, tol = (
            _try_literal(kw.value, budget) if kw.arg in ("rel_tol", "abs_tol") else (False, None)
        )
        if not ok:
            raise _Unsupported("math.isclose's tolerances must be written-out numbers")
        kwargs[str(kw.arg)] = tol
    for expr_n, lit_n, first in (
        (node.args[0], node.args[1], True),
        (node.args[1], node.args[0], False),
    ):
        ok, val = _try_literal(lit_n, budget)
        if ok:
            found.append(expr_n)
            return ("isclose", val, kwargs, first)
    raise _Unsupported(
        "both sides need the model's code; one side must be a value written out in the test"
    )


def _judge_of(node: ast.AST, found: list[ast.AST], budget: _ParseBudget) -> tuple[Any, ...]:
    if isinstance(node, ast.UnaryOp) and isinstance(node.op, ast.Not):
        return ("not", _judge_of(node.operand, found, budget))
    if isinstance(node, ast.Compare):
        operands = [node.left, *node.comparators]
        held = []
        variable = []
        for opnd in operands:
            closeness = _absdiff(opnd, budget)
            if closeness is not None:
                held.append(("absdiff", closeness[1], closeness[2]))
                variable.append(closeness[0])
            else:
                ok, lit = _try_literal(opnd, budget)
                held.append(("literal", lit) if ok else ("value",))
                if not ok:
                    variable.append(opnd)
        for op, lhs, rhs in zip(node.ops, held, held[1:], strict=False):
            if isinstance(op, (ast.Is, ast.IsNot)) and not any(
                s[0] == "literal" and any(s[1] is v for v in (None, True, False))
                for s in (lhs, rhs)
            ):
                raise _Unsupported("'is' and 'is not' are checked only against None, True or False")
        if len(variable) > 1:
            raise _Unsupported(
                "both sides need the model's code; one side must be a value written out in the test"
            )
        if not variable:
            held[0] = ("value",)
            variable.append(operands[0])
        found.append(variable[0])
        return ("compare", tuple(held), tuple(_COMPARE[type(op)] for op in node.ops))
    if _isclose(node) and isinstance(node, ast.Call):
        return _judge_isclose(node, found, budget)
    found.append(node)
    return ("truth",)


def _judge(node: tuple[Any, ...], value: Any) -> bool:
    kind = node[0]
    if kind == "not":
        return not _judge(node[1], value)
    if kind == "truth":
        return bool(value)
    if kind == "isclose":
        _, exp, kw, first = node
        return math.isclose(value, exp, **kw) if first else math.isclose(exp, value, **kw)
    _, held, ops = node
    sides = [
        h[1]
        if h[0] == "literal"
        else (abs(value - h[1]) if h[2] else abs(h[1] - value))
        if h[0] == "absdiff"
        else value
        for h in held
    ]
    return all(bool(op(sides[k], sides[k + 1])) for k, op in enumerate(ops))


@dataclass(frozen=True)
class _Check:
    expression: str
    judge: tuple[Any, ...]

    def passes(self, value: Any) -> bool:
        try:
            return bool(_judge(self.judge, value))
        except (ValueError, TypeError, IndexError, KeyError, ArithmeticError, RecursionError):
            return False


class _Allowance:
    __slots__ = ("hashed", "items")

    def __init__(self) -> None:
        self.items = _RESULT_ITEMS
        self.hashed = _HASHED_ITEMS

    def spend(self, items: int = 0, hashed: int = 0) -> None:
        if items > self.items or hashed > self.hashed:
            raise ValueError("past the answer's allowance")
        self.items -= items
        self.hashed -= hashed


def _rebuild(tokens: list[Any], left: _Allowance) -> Any:
    left.spend(items=len(tokens))
    stack: list[tuple[Any, int, int]] = []
    for tok in tokens:
        if not isinstance(tok, list) or not tok or not isinstance(tok[0], str):
            raise ValueError("malformed value")
        kind = tok[0]
        if kind == "v" and len(tok) == 2 and type(tok[1]) in _SCALARS:
            if type(tok[1]) is int and tok[1].bit_length() > _INT_BITS:
                raise ValueError("whole number too large")
            stack.append((tok[1], 0, 1))
        elif kind == "bytes" and len(tok) == 2 and type(tok[1]) is str:
            stack.append((bytes.fromhex(tok[1]), 0, 1))
        elif kind == "complex" and len(tok) == 3 and all(type(x) in (int, float) for x in tok[1:]):
            stack.append((complex(tok[1], tok[2]), 0, 1))
        elif kind == "range" and len(tok) == 4 and all(type(x) is int for x in tok[1:]):
            try:
                val = range(tok[1], tok[2], tok[3])
                left.spend(items=max(len(val), 1) - 1)
            except (ValueError, OverflowError):
                raise ValueError("malformed value") from None
            stack.append((val, 0, 1))
        else:
            count = tok[1] if len(tok) == 2 and type(tok[1]) is int else -1
            width = 2 * count if kind == "dict" else count
            if not 0 <= width <= len(stack) or (kind != "dict" and kind not in _CONTAINERS):
                raise ValueError("malformed value")
            items = stack[len(stack) - width :]
            del stack[len(stack) - width :]
            depth = 1 + max((d for _, d, _ in items), default=0)
            if depth > _MAX_DEPTH:
                raise ValueError("value nested too deeply")
            if kind in ("set", "frozenset", "dict"):
                left.spend(
                    hashed=sum(sz for _, _, sz in (items[0::2] if kind == "dict" else items))
                )
            vals = [v for v, _, _ in items]
            built: Any = (
                dict(zip(vals[0::2], vals[1::2], strict=True))
                if kind == "dict"
                else _CONTAINERS[kind](vals)
            )
            stack.append((built, depth, 1 + sum(sz for _, _, sz in items)))
    if len(stack) != 1:
        raise ValueError("malformed value")
    return stack[0][0]


def _passed(checks: Sequence[_Check], results: list[Any]) -> int:
    left = _Allowance()
    passed = 0
    for check, item in zip(checks, results):
        if isinstance(item, dict):
            tokens = item.get("value")
            if isinstance(tokens, list):
                try:
                    passed += check.passes(_rebuild(tokens, left))
                except (ValueError, TypeError, ArithmeticError):
                    continue
    return passed


def _parse_test(test: str, budget: _ParseBudget | None = None) -> _Check:
    if len(test) > _MAX_TEST_CHARS:
        raise _Unsupported(f"it is longer than {_MAX_TEST_CHARS:,} characters")
    try:
        tree = ast.parse(test.strip())
    except (SyntaxError, ValueError):
        raise _Unsupported("it is not one line of Python") from None
    except (RecursionError, MemoryError):
        raise _Unsupported("it is too deeply nested") from None
    if len(tree.body) != 1 or not isinstance(tree.body[0], ast.Assert):
        raise _Unsupported("it is not one assert line")
    found: list[ast.AST] = []
    si = min(_LITERAL_ITEMS, budget.items) if budget is not None else _LITERAL_ITEMS
    sh = min(_HASHED_ITEMS, budget.hashed) if budget is not None else _HASHED_ITEMS
    tb = _ParseBudget(items=si, hashed=sh)
    try:
        judge = _judge_of(tree.body[0].test, found, tb)
        expr = _expression(found[0])
    except (RecursionError, MemoryError):
        raise _Unsupported("it is too deeply nested") from None
    if budget is not None:
        budget.items -= si - tb.items
        budget.hashed -= sh - tb.hashed
    return _Check(expr, judge)


_PARSE_CACHE_LOCK = threading.Lock()
_PARSE_CACHE: OrderedDict[tuple[str, ...], tuple[tuple[_Check, ...], int, int]] = OrderedDict()
_PARSE_CACHE_ITEMS = _PARSE_CACHE_CHARS = 0


def _quoted(test: Any) -> str:
    text = repr(str(test))
    return text if len(text) <= 200 else text[:200] + "..."


def _parse_tests_cached(tests: tuple[str, ...]) -> tuple[_Check, ...]:
    global _PARSE_CACHE_ITEMS, _PARSE_CACHE_CHARS
    with _PARSE_CACHE_LOCK:
        hit = _PARSE_CACHE.get(tests)
        if hit is not None:
            _PARSE_CACHE.move_to_end(tests)
            return hit[0]
    if len(tests) > _MAX_TESTS_PER_ROW:
        raise ActuatorRefusal(
            (
                f"env:python-exec accepts at most {_MAX_TESTS_PER_ROW} tests per row (got "
                f"{len(tests)})."
            )
        )
    rb = _ParseBudget(items=_ROW_LITERAL_ITEMS, hashed=_HASHED_ITEMS * 4)
    checks: list[_Check] = []
    for test in tests:
        try:
            checks.append(_parse_test(test, rb))
        except _Unsupported as exc:
            raise ActuatorRefusal(
                f"env:python-exec cannot check the test {_quoted(test)}: {exc}. {_FORMS}."
            ) from None
    result = tuple(checks)
    used_i = max(1, _ROW_LITERAL_ITEMS - rb.items)
    src_c = sum(len(t) for t in tests)
    if used_i <= 500_000 and src_c <= 2 * 1024 * 1024:
        with _PARSE_CACHE_LOCK:
            if tests in _PARSE_CACHE:
                _PARSE_CACHE.move_to_end(tests)
            else:
                while _PARSE_CACHE and (
                    len(_PARSE_CACHE) >= 128
                    or _PARSE_CACHE_ITEMS + used_i > 500_000
                    or _PARSE_CACHE_CHARS + src_c > 2 * 1024 * 1024
                ):
                    _, (_, oi, oc) = _PARSE_CACHE.popitem(last=False)
                    _PARSE_CACHE_ITEMS = _PARSE_CACHE_ITEMS - oi
                    _PARSE_CACHE_CHARS = _PARSE_CACHE_CHARS - oc
                _PARSE_CACHE[tests] = (result, used_i, src_c)
                _PARSE_CACHE_ITEMS = _PARSE_CACHE_ITEMS + used_i
                _PARSE_CACHE_CHARS = _PARSE_CACHE_CHARS + src_c
    return result


def _tests_of(row: Any) -> list[Any]:
    tests: Any = (
        (row.metadata.get("tests") or row.answer)
        if isinstance(row, EnvironmentTask)
        else ((row.get("tests") or row.get("answer")) if isinstance(row, Mapping) else None)
    )
    if isinstance(tests, str):
        try:
            tests = json.loads(tests)
        except ValueError:
            tests = [tests]
        except RecursionError:
            raise _Unsupported("they are nested too deeply to read") from None
        if isinstance(tests, str):
            tests = [tests]
    return (
        list(tests) if isinstance(tests, Sequence) and not isinstance(tests, (str, bytes)) else []
    )
