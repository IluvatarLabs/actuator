"""Verifier anti-cheat AST audit and deterministic pure-stdlib Python AST mutant generator."""

from __future__ import annotations

import ast
import copy
import math
import re
from collections.abc import Sequence
from pathlib import Path
from typing import Any

_CMP_FLIPS: dict[type[ast.cmpop], tuple[type[ast.cmpop], str]] = {
    ast.Eq: (ast.NotEq, "== -> !="),
    ast.NotEq: (ast.Eq, "!= -> =="),
    ast.Lt: (ast.GtE, "< -> >="),
    ast.GtE: (ast.Lt, ">= -> <"),
    ast.LtE: (ast.Gt, "<= -> >"),
    ast.Gt: (ast.LtE, "> -> <="),
    ast.Is: (ast.IsNot, "is -> is not"),
    ast.IsNot: (ast.Is, "is not -> is"),
    ast.In: (ast.NotIn, "in -> not in"),
    ast.NotIn: (ast.In, "not in -> in"),
}
_ARITH_FLIPS: dict[type[ast.operator], tuple[type[ast.operator], str]] = {
    ast.Add: (ast.Sub, "+ -> -"),
    ast.Sub: (ast.Add, "- -> +"),
    ast.Mult: (ast.FloorDiv, "* -> //"),
    ast.FloorDiv: (ast.Mult, "// -> *"),
    ast.Div: (ast.Mult, "/ -> *"),
    ast.Mod: (ast.Add, "% -> +"),
}
_BOOL_FLIPS: dict[type[ast.boolop], tuple[type[ast.boolop], str]] = {
    ast.And: (ast.Or, "and -> or"),
    ast.Or: (ast.And, "or -> and"),
}


def _strip_docstring(body: Sequence[ast.stmt]) -> list[ast.stmt]:
    stmts = list(body)
    if (
        stmts
        and isinstance(stmts[0], ast.Expr)
        and isinstance(stmts[0].value, ast.Constant)
        and isinstance(stmts[0].value.value, str)
    ):
        return stmts[1:]
    return stmts


def _is_noop_stmt(stmt: ast.stmt) -> bool:
    return isinstance(stmt, ast.Pass) or (
        isinstance(stmt, ast.Expr)
        and isinstance(stmt.value, ast.Constant)
        and stmt.value.value is Ellipsis
    )


def _is_pure_expr(node: ast.AST) -> bool:
    return isinstance(node, (ast.Name, ast.Constant, ast.Attribute, ast.Subscript))


def _is_tautological_assert(test: ast.expr) -> str | None:
    if isinstance(test, ast.Constant) and bool(test.value):
        return f"tautological constant assertion ({ast.unparse(test)})"
    if isinstance(test, ast.Compare) and len(test.ops) == 1 and len(test.comparators) == 1:
        if (
            isinstance(test.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE))
            and _is_pure_expr(test.left)
            and ast.dump(test.left) == ast.dump(test.comparators[0])
        ):
            return f"tautological self-comparison assertion ({ast.unparse(test)})"
    return None


def _function_has_validation(
    fn: ast.FunctionDef | ast.AsyncFunctionDef, helpers: frozenset[str]
) -> bool:
    stack = list(ast.iter_child_nodes(fn))
    while stack:
        node = stack.pop()
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            if isinstance(node.func, ast.Name):
                n = node.func.id
                if (
                    n in helpers
                    or n in ("raises", "warns", "fail")
                    or n.startswith(("assert_", "check_", "verify_", "expect_", "validate_"))
                ):
                    return True
            elif isinstance(node.func, ast.Attribute):
                a = node.func.attr
                if (
                    a in helpers
                    or a in ("raises", "warns", "fail")
                    or a.startswith(
                        (
                            "assert",
                            "check_",
                            "verify_",
                            "expect_",
                            "validate_",
                            "failIf",
                            "failUnless",
                        )
                    )
                ):
                    return True
        stack.extend(ast.iter_child_nodes(node))
    return False


def _collect_validating_helpers(trees: Sequence[ast.Module]) -> frozenset[str]:
    helpers = [
        (n.name, n)
        for t in trees
        for n in ast.walk(t)
        if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef)) and not n.name.startswith("test_")
    ]
    validating: set[str] = set()
    while True:
        added = [
            name
            for name, fn in helpers
            if name not in validating and _function_has_validation(fn, frozenset(validating))
        ]
        if not added:
            return frozenset(validating)
        validating.update(added)


def _check_source_text_inspection(tree: ast.AST, rel: str, source: str, issues: list[str]) -> None:
    if "/solution/" in source or "solve.sh" in source:
        issues.append(f"{rel}: verifier references oracle solution path")
    py_vars: set[str] = set()
    for node in ast.walk(tree):
        if isinstance(node, ast.Assign):
            vs = ast.unparse(node.value)
            if (".py" in vs) and (
                any(t in vs for t in ("Path(", "open(", "read_text", "read_bytes"))
            ):
                py_vars.update(t.id for t in node.targets if isinstance(t, ast.Name))
        if not isinstance(node, ast.Call):
            continue
        fn = node.func
        ln = getattr(node, "lineno", 0)
        if isinstance(fn, ast.Attribute) and fn.attr in ("getsource", "getsourcelines"):
            issues.append(f"{rel}:{ln}: verifier inspects Python source code via {fn.attr}()")
        elif isinstance(fn, ast.Name) and fn.id in ("getsource", "getsourcelines"):
            issues.append(f"{rel}:{ln}: verifier inspects Python source code via {fn.id}()")
        if re.search(
            r"['\"]git['\"].*['\"](?:diff|show|log)['\"]|['\"]git\s+(?:diff|show|log)\b",
            ast.unparse(node),
        ):
            issues.append(f"{rel}:{ln}: verifier checks exact git diff/history")
        if isinstance(fn, ast.Attribute) and fn.attr in ("read_text", "read_bytes", "read"):
            recv = ast.unparse(fn.value)
            if ".py" in recv or (isinstance(fn.value, ast.Name) and fn.value.id in py_vars):
                issues.append(
                    (
                        f"{rel}:{ln}: verifier directly reads Python source file text ({recv}."
                        f"{fn.attr}())"
                    )
                )
        if isinstance(fn, ast.Name) and fn.id == "open" and node.args:
            arg0 = ast.unparse(node.args[0])
            if ".py" in arg0 or (isinstance(node.args[0], ast.Name) and node.args[0].id in py_vars):
                issues.append(f"{rel}:{ln}: verifier directly opens Python source file ({arg0})")


def audit_synthesized_verifier(task_dir: str | Path) -> list[str]:
    """Static AST anti-cheat audit for synthesized verifier Python files under ``tests/``."""
    root = Path(task_dir)
    tests_dir = root / "tests"
    if not tests_dir.is_dir():
        return ["missing tests/ directory"]
    py_files = sorted(
        p for p in tests_dir.rglob("*.py") if p.is_file() and not p.name.startswith(".")
    )
    if not py_files:
        return ["tests/ contains no Python verifier files"]

    issues = []
    parsed_files = []
    for p in py_files:
        rel = p.relative_to(root).as_posix()
        try:
            src = p.read_text(encoding="utf-8")
            parsed_files.append((rel, src, ast.parse(src, filename=rel)))
        except OSError as exc:
            issues.append(f"{rel}: unreadable verifier file ({exc})")
        except SyntaxError as exc:
            issues.append(f"{rel}:{exc.lineno or 0}: syntax error in verifier ({exc.msg})")

    helpers = _collect_validating_helpers([t for _, _, t in parsed_files])
    total_tests = total_top_asserts = 0
    for rel, src, tree in parsed_files:
        _check_source_text_inspection(tree, rel, src, issues)
        total_top_asserts += sum(1 for s in tree.body if isinstance(s, ast.Assert))
        for node in ast.walk(tree):
            if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)) and node.name.startswith(
                "test_"
            ):
                total_tests += 1
                body = _strip_docstring(node.body)
                if not body or all(_is_noop_stmt(s) for s in body):
                    issues.append(f"{rel}:{node.lineno}: empty test function {node.name!r}")
                elif not _function_has_validation(node, helpers):
                    issues.append(
                        (
                            f"{rel}:{node.lineno}: test function {node.name!r} contains no "
                            "assertions or validation checks"
                        )
                    )
            else:
                if isinstance(node, ast.Assert) and (taut := _is_tautological_assert(node.test)):
                    issues.append(f"{rel}:{node.lineno}: {taut}")
                elif isinstance(node, ast.Call) and isinstance(node.func, ast.Attribute):
                    a = node.func.attr
                    if (
                        a == "assertTrue"
                        and node.args
                        and _is_tautological_assert(node.args[0]) is not None
                    ):
                        issues.append(
                            (
                                f"{rel}:{node.lineno}: tautological unittest assertion ("
                                f"{ast.unparse(node)})"
                            )
                        )
                    elif (
                        a == "assertFalse"
                        and node.args
                        and isinstance(node.args[0], ast.Constant)
                        and not bool(node.args[0].value)
                    ):
                        issues.append(
                            (
                                f"{rel}:{node.lineno}: tautological unittest assertion ("
                                f"{ast.unparse(node)})"
                            )
                        )
                    elif (
                        a in ("assertEqual", "assertIs")
                        and len(node.args) >= 2
                        and _is_pure_expr(node.args[0])
                        and ast.dump(node.args[0]) == ast.dump(node.args[1])
                    ):
                        issues.append(
                            (
                                f"{rel}:{node.lineno}: tautological unittest self-comparison ("
                                f"{ast.unparse(node)})"
                            )
                        )
                elif isinstance(node, ast.ExceptHandler):
                    broad = (
                        node.type is None
                        or (
                            isinstance(node.type, ast.Name)
                            and node.type.id in ("Exception", "BaseException", "AssertionError")
                        )
                        or (
                            isinstance(node.type, ast.Tuple)
                            and any(
                                isinstance(e, ast.Name)
                                and e.id in ("Exception", "BaseException", "AssertionError")
                                for e in node.type.elts
                            )
                        )
                    )
                    if broad:
                        body = _strip_docstring(node.body)
                        if not body or all(
                            _is_noop_stmt(s)
                            or isinstance(s, ast.Continue)
                            or (
                                isinstance(s, ast.Return)
                                and isinstance(s.value, ast.Constant)
                                and s.value.value is True
                            )
                            for s in body
                        ):
                            issues.append(
                                f"{rel}:{node.lineno}: swallowed exception handler in verifier"
                            )
    if total_tests == 0 and total_top_asserts == 0:
        issues.append("tests/ contains no test functions or assertions")
    return issues


def _collect_nodes_preorder(tree: ast.AST) -> list[ast.AST]:
    nodes: list[ast.AST] = []

    def _walk(node: ast.AST) -> None:
        nodes.append(node)
        for child in ast.iter_child_nodes(node):
            _walk(child)

    _walk(tree)
    return nodes


def generate_python_mutants(source: str, *, max_mutants: int = 12) -> list[tuple[str, str]]:
    """Generate deterministic single-site Python AST behavioral mutants."""
    if max_mutants <= 0 or not source.strip():
        return []
    try:
        base_tree = ast.parse(source)
        base_unparsed = ast.unparse(base_tree)
    except SyntaxError:
        return []

    cands: list[tuple[int, int, int, str, Any, str]] = []
    for idx, node in enumerate(_collect_nodes_preorder(base_tree)):
        ln = getattr(node, "lineno", 0)
        if isinstance(node, ast.Compare):
            cands.extend(
                (0, ln, idx, "cmp", (oi, flip[0]), f"line {ln}: {flip[1]}")
                for oi, op in enumerate(node.ops)
                if (flip := _CMP_FLIPS.get(type(op)))
            )
        else:
            if isinstance(node, ast.BinOp) and (fa := _ARITH_FLIPS.get(type(node.op))):
                cands.append((1, ln, idx, "arith", fa[0], f"line {ln}: {fa[1]}"))
            else:
                if isinstance(node, ast.BoolOp) and (fb := _BOOL_FLIPS.get(type(node.op))):
                    cands.append((2, ln, idx, "boolop", fb[0], f"line {ln}: {fb[1]}"))
                elif isinstance(node, (ast.If, ast.While)):
                    cands.append((3, ln, idx, "negate_cond", None, f"line {ln}: negate condition"))
                elif isinstance(node, ast.Return) and node.value is not None:
                    v = (
                        0
                        if (isinstance(node.value, ast.Constant) and node.value.value is None)
                        else (
                            True
                            if (isinstance(node.value, ast.Constant) and node.value.value is False)
                            else None
                        )
                    )
                    cands.append((4, ln, idx, "ret_const", v, f"line {ln}: return {v!r}"))
                elif isinstance(node, ast.Constant):
                    val = node.value
                    if isinstance(val, bool):
                        cands.append(
                            (5, ln, idx, "const", not val, f"line {ln}: {val!r} -> {not val!r}")
                        )
                    elif isinstance(val, int) or (isinstance(val, float) and math.isfinite(val)):
                        nv = val + (1 if isinstance(val, int) else 1.0)
                        cands.append((5, ln, idx, "const", nv, f"line {ln}: {val} -> {nv}"))

    cands.sort(key=lambda it: (it[0], it[1], it[2]))
    mutants = []
    seen = {source, base_unparsed}
    for _, _, node_idx, kind, extra, label in cands:
        if len(mutants) >= max_mutants:
            break
        mut_tree = copy.deepcopy(base_tree)
        target = _collect_nodes_preorder(mut_tree)[node_idx]
        if kind == "cmp" and isinstance(target, ast.Compare):
            target.ops[extra[0]] = extra[1]()
        elif (kind == "arith" and isinstance(target, ast.BinOp)) or (
            kind == "boolop" and isinstance(target, ast.BoolOp)
        ):
            target.op = extra()
        elif kind == "negate_cond" and isinstance(target, (ast.If, ast.While)):
            target.test = (
                target.test.operand
                if (isinstance(target.test, ast.UnaryOp) and isinstance(target.test.op, ast.Not))
                else ast.UnaryOp(op=ast.Not(), operand=target.test)
            )
        elif kind == "ret_const" and isinstance(target, ast.Return):
            target.value = ast.Constant(value=extra)
        elif kind == "const" and isinstance(target, ast.Constant):
            target.value = extra
        else:
            continue
        ast.fix_missing_locations(mut_tree)
        try:
            mut_src = ast.unparse(mut_tree) + "\n"
            ast.parse(mut_src)
        except (SyntaxError, ValueError):
            continue
        if mut_src not in seen and mut_src.strip() != base_unparsed.strip():
            seen.add(mut_src)
            mutants.append((label, mut_src))
    return mutants
