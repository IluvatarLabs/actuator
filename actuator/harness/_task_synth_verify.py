"""Check a synthesized task: its files, that its tests can fail, and that they catch wrong code."""

from __future__ import annotations

import ast
import base64
import contextlib
import io
import itertools
import json
import math
import re
import shutil
import sys
import tempfile
from collections.abc import Iterator, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Annotated, Any

from pydantic.dataclasses import dataclass as checked

from actuator.harness import _task_synth_parse as parse, hygiene
from actuator.harness.contracts import JsonRecord, read_task_toml, rounded
from actuator.proxy.dialects import as_map
from actuator.recipes.schema.fields import Share, Whole, option
from actuator.recipes.schema.options import NameList, one_of
from actuator.runtime._process import run_group

VERIFY_MODES = ("static", "local_python", "docker")
_PAYLOAD = re.compile(r"""^PAYLOAD_BASE64=(["'])([A-Za-z0-9+/=]+)\1$""", re.M)
_CHECKS = re.compile(
    r"raises|warns|fail|fail(?:If|Unless)\w*|assert\w*|(?:check|verify|expect|validate)_\w*"
)
_BROAD = ("Exception", "BaseException", "AssertionError")
_GIT_HISTORY = re.compile(
    r"['\"]git['\"].*['\"](?:diff|show|log)['\"]|['\"]git\s+(?:diff|show|log)\b"
)
_FLIPPED: dict[type[ast.AST], Any] = {ast.Eq: ast.NotEq, ast.Lt: ast.GtE, ast.LtE: ast.Gt}
_FLIPPED |= {ast.Is: ast.IsNot, ast.In: ast.NotIn, ast.Add: ast.Sub, ast.And: ast.Or}
_FLIPPED |= {ast.Mult: ast.FloorDiv}
_FLIPPED |= {after: before for before, after in _FLIPPED.items()}
_FLIPPED |= {ast.Div: ast.Mult, ast.Mod: ast.Add}
_Function = (ast.FunctionDef, ast.AsyncFunctionDef)


@dataclass(frozen=True)
class TaskVerificationResult(JsonRecord):
    task_id: str
    task_dir: Path
    family: str
    source_trace: str
    passed: bool
    verify_mode: str
    static_issues: tuple[str, ...] = ()
    verifier_audit_issues: tuple[str, ...] = ()
    reference_score: float | None = None
    noop_score: float | None = None
    wrong_score: float | None = None
    alt_valid_score: float | None = None
    mutants_total: int = 0
    mutants_killed: int = 0
    mutant_kill_rate: float | None = rounded(4, None)
    reason: str = ""
    frontier_score: dict[str, Any] | None = None


def _does_nothing(body: Sequence[ast.stmt], *quietly: str) -> bool:
    first = getattr(body[0], "value", None)
    has_text = isinstance(first, ast.Constant) and isinstance(first.value, str)
    return all(ast.unparse(line) in ("pass", "...", *quietly) for line in body[has_text:])


def _claim(node: ast.AST) -> ast.expr | None:
    if isinstance(node, ast.Assert):
        return node.test
    if not isinstance(node, ast.Call) or not node.args:
        return None
    name = getattr(node.func, "attr", "")
    if name == "assertFalse":
        return ast.UnaryOp(ast.Not(), node.args[0])
    if name in ("assertEqual", "assertIs") and len(node.args) > 1:
        return ast.Compare(node.args[0], [ast.Eq()], [node.args[1]])
    return node.args[0] if name == "assertTrue" else None


def _always_true(claim: ast.expr) -> bool:
    if isinstance(claim, ast.UnaryOp) and isinstance(claim.op, ast.Not):
        return isinstance(claim.operand, ast.Constant) and not claim.operand.value
    if isinstance(claim, ast.Compare) and len(claim.ops) == 1:
        same = isinstance(claim.ops[0], (ast.Eq, ast.Is, ast.LtE, ast.GtE))
        plain = isinstance(claim.left, (ast.Name, ast.Constant, ast.Attribute, ast.Subscript))
        return same and plain and ast.dump(claim.left) == ast.dump(claim.comparators[0])
    return isinstance(claim, ast.Constant) and bool(claim.value)


def _checks_something(function: ast.AST, helpers: set[str]) -> bool:
    pending = list(ast.iter_child_nodes(function))
    while pending:
        node = pending.pop()
        if isinstance(node, (*_Function, ast.ClassDef, ast.Lambda)):
            continue
        if isinstance(node, ast.Assert):
            return True
        if isinstance(node, ast.Call):
            name = getattr(node.func, "id", None) or getattr(node.func, "attr", "")
            if name in helpers or _CHECKS.fullmatch(name):
                return True
        pending.extend(ast.iter_child_nodes(node))
    return False


def _reads_source(call: ast.Call, source_names: set[str]) -> str | None:
    name = getattr(call.func, "id", None) or getattr(call.func, "attr", "")
    if name in ("getsource", "getsourcelines"):
        return f"verifier inspects Python source code via {name}()"
    if _GIT_HISTORY.search(ast.unparse(call)):
        return "verifier checks exact git diff/history"
    read: ast.expr | None = None
    if name == "open" and isinstance(call.func, ast.Name) and call.args:
        read = call.args[0]
    elif name in ("read_text", "read_bytes", "read") and isinstance(call.func, ast.Attribute):
        read = call.func.value
    text = ast.unparse(read) if read else ""
    if ".py" in text or text in source_names:
        return f"verifier reads Python source file text ({ast.unparse(call)})"
    return None


def _audit_verifier(root: Path) -> list[str]:
    tests = root / "tests"
    if not tests.is_dir():
        return ["missing tests/ directory"]
    files = sorted(p for p in tests.rglob("*.py") if p.is_file() and not p.name.startswith("."))
    if not files:
        return ["tests/ contains no Python verifier files"]
    issues: list[str] = []
    trees: dict[str, ast.Module] = {}
    for path in files:
        name = path.relative_to(root).as_posix()
        try:
            source = path.read_text(encoding="utf-8")
            trees[name] = ast.parse(source, filename=name)
        except OSError as exc:
            issues.append(f"{name}: unreadable verifier file ({exc})")
            continue
        except SyntaxError as exc:
            issues.append(f"{name}:{exc.lineno or 0}: syntax error in verifier ({exc.msg})")
            continue
        if "/solution/" in source or "solve.sh" in source:
            issues.append(f"{name}: verifier references oracle solution path")
    nodes = [node for tree in trees.values() for node in ast.walk(tree)]
    functions = [n for n in nodes if isinstance(n, _Function) and not n.name.startswith("test_")]
    helpers: set[str] = set()
    while True:
        found = {f.name for f in functions if _checks_something(f, helpers)} - helpers
        if not found:
            break
        helpers |= found
    checks = 0
    for name, tree in trees.items():
        checks += sum(isinstance(statement, ast.Assert) for statement in tree.body)
        source_names: set[str] = set()
        for node in ast.walk(tree):
            if not isinstance(node, ast.Assign):
                continue
            value = ast.unparse(node.value)
            if ".py" not in value or not re.search(r"Path\(|open\(|read_text|read_bytes", value):
                continue
            for target in node.targets:
                if isinstance(target, ast.Name):
                    source_names.add(target.id)
        for node in ast.walk(tree):
            issue = None
            claim = _claim(node)
            if isinstance(node, _Function) and node.name.startswith("test_"):
                checks += 1
                if _does_nothing(node.body):
                    issue = f"empty test function {node.name!r}"
                elif not _checks_something(node, helpers):
                    issue = f"test function {node.name!r} contains no assertions or checks"
            elif claim and _always_true(claim):
                issue = f"tautological assertion ({ast.unparse(node)})"
            elif isinstance(node, ast.Call):
                issue = _reads_source(node, source_names)
            elif isinstance(node, ast.ExceptHandler):
                caught = node.type.elts if isinstance(node.type, ast.Tuple) else [node.type]
                broad = any(kind is None or getattr(kind, "id", None) in _BROAD for kind in caught)
                if broad and _does_nothing(node.body, "continue", "return True"):
                    issue = "swallowed exception handler in verifier"
            if issue:
                issues.append(f"{name}:{node.lineno}: {issue}")
    if not checks:
        issues.append("tests/ contains no test functions or assertions")
    return issues


def _changes(node: ast.AST) -> Iterator[tuple[int, str, Any]]:
    if isinstance(node, ast.Compare):
        for index, op in enumerate(node.ops):
            yield 0, "ops", [*node.ops[:index], _FLIPPED[type(op)](), *node.ops[index + 1 :]]
    elif isinstance(node, (ast.BinOp, ast.BoolOp)) and type(node.op) in _FLIPPED:
        yield 1 if isinstance(node, ast.BinOp) else 2, "op", _FLIPPED[type(node.op)]()
    elif isinstance(node, (ast.If, ast.While)):
        test = node.test
        is_not = isinstance(test, ast.UnaryOp) and isinstance(test.op, ast.Not)
        yield 3, "test", test.operand if is_not else ast.UnaryOp(ast.Not(), test)
    elif isinstance(node, ast.Return) and node.value is not None:
        given = node.value.value if isinstance(node.value, ast.Constant) else ...
        yield 4, "value", ast.Constant({None: 0, False: True}.get(given))
    elif isinstance(node, ast.Constant):
        if isinstance(node.value, bool):
            yield 5, "value", not node.value
        elif isinstance(node.value, int) or (
            isinstance(node.value, float) and math.isfinite(node.value)
        ):
            yield 5, "value", node.value + 1


def generate_python_mutants(source: str) -> Iterator[str]:
    """``source`` with one operator, condition or value changed, the most telling ones first."""
    try:
        tree = ast.parse(source)
    except SyntaxError:
        return
    changes = [(node, *change) for node in ast.walk(tree) for change in _changes(node)]
    changes.sort(key=lambda change: (change[1], change[0].lineno, change[0].col_offset))
    seen = {ast.unparse(tree)}
    for node, _, part, value in changes:
        original = getattr(node, part)
        setattr(node, part, value)
        mutant = ast.unparse(tree)
        setattr(node, part, original)
        if mutant not in seen:
            seen.add(mutant)
            yield f"{mutant}\n"


def _run_script(script: Path, folder: Path, timeout: float, what: str) -> str | None:
    workspace = folder / "workspace"
    env = {
        "PATH": f"{Path(sys.executable).resolve().parent}:/usr/local/bin:/usr/bin:/bin",
        "TMPDIR": str(folder / "tmp"),
        "HOME": str(folder / "home"),
        "REWARD_PATH": str(folder / "reward.txt"),
        "WORKSPACE_DIR": str(workspace),
        "PYTHON_BIN": sys.executable,
        "PYTHONDONTWRITEBYTECODE": "1",
        "LC_ALL": "C.UTF-8",
    }
    command = ["bash", str(script)]
    with tempfile.TemporaryFile() as out:
        try:
            run = run_group(command, timeout=timeout, stdout=out, env=env, cwd=workspace)
        except OSError as exc:
            return f"{what} failed to execute ({exc})"
        out.seek(max(0, out.tell() - 4096))
        tail = out.read().decode("utf-8", errors="replace").strip()[-400:]
    if run.timed_out:
        return f"{what} timed out after {timeout:.1f}s"
    return f"{what} exited with code {run.returncode}: {tail}" if run.returncode else None


@dataclass
class _LocalRunner:
    timeout: float
    solved: parse.Files = field(default_factory=dict)  # the workspace after the reference solution

    def __call__(self, task: Path, control: str) -> tuple[float | None, str | None]:
        solutions = {"reference": "reference solution", "alt_valid": "alternative valid solution"}
        with tempfile.TemporaryDirectory(prefix=f"actuator-synth-{control}-") as temporary:
            folder = Path(temporary)
            for name in ("home", "tmp", "workspace"):
                (folder / name).mkdir()
            start = task / "environment" / "workspace"
            if start.is_dir():
                shutil.copytree(start, folder / "workspace", dirs_exist_ok=True)
            if control == "wrong":
                (folder / "tmp" / ".actuator_wrong_canary").write_text("actuator-wrong-canary\n")
            if control in solutions:
                script = task / hygiene.SOLUTIONS[control]
                error = _run_script(script, folder, self.timeout, solutions[control])
                if error:
                    return None, error
            if control == "reference":
                self.solved = _read_files(folder / "workspace")
            error = _run_script(task / "tests" / "test.sh", folder, self.timeout, "verifier")
            reward = folder / "reward.txt"
            if not reward.is_file():
                return None, error or "verifier did not write reward file"
            said = reward.read_text(encoding="utf-8", errors="replace").strip()
            try:
                return float(said.splitlines()[-1]), None
            except (IndexError, ValueError):
                return None, f"non-numeric verifier reward {said!r}"


def _read_files(folder: Path) -> parse.Files:
    out: parse.Files = {}
    for path in sorted(folder.rglob("*")):
        if not path.is_file() or path.is_symlink() or path.name == ".gitkeep":
            continue
        name = path.relative_to(folder).as_posix()
        if parse._normalize_workspace_path(name) == name:
            out[name] = path.read_text(encoding="utf-8", errors="replace")
    return out


def _parse_solution_payload(script: Path) -> tuple[dict[str, Any] | None, str | None]:
    if not script.is_file():
        return None, "missing solution/solve.sh"
    why = "cannot materialize non-synthesized solve.sh safely without host execution"
    found = _PAYLOAD.search(script.read_text(encoding="utf-8", errors="replace"))
    if found is None:
        return None, why
    try:
        payload = json.loads(base64.b64decode(found[2], validate=True))
        writes = {
            item["path"]: base64.b64decode(item["b64"], validate=True).decode(errors="replace")
            for item in payload["writes"]
        }
        deletes = list(payload["deletes"])
    except (KeyError, TypeError, ValueError):
        return None, f"{why} (invalid payload)"
    if any(parse._normalize_workspace_path(name) != name for name in (*writes, *deletes)):
        return None, f"{why} (unsafe path)"
    return {"writes": writes, "deletes": deletes}, None


def _extract_solved_files_pure_python(task: Path) -> tuple[parse.Files, parse.Files, str | None]:
    before = _read_files(task / "environment" / "workspace")
    payload, error = _parse_solution_payload(task / "solution" / "solve.sh")
    if payload is None:
        return before, {}, error
    solved = {**before, **payload["writes"]}
    return before, {name: solved[name] for name in solved if name not in payload["deletes"]}, None


def _score_mutants(
    task: Path, runner: hygiene.ControlRunner | None, most: int
) -> tuple[int, int, str | None]:
    before, solved, error = _extract_solved_files_pure_python(task)
    if error and isinstance(runner, _LocalRunner) and runner.solved:
        solved = runner.solved  # what it wrote when it ran as the reference
        error = None
    if error:
        return 0, 0, error
    broken = (
        {**solved, name: mutant}
        for name in sorted(solved)
        if name.endswith(".py") and not parse.is_test_file(name)
        for mutant in generate_python_mutants(solved[name])
    )
    with tempfile.TemporaryDirectory(prefix="actuator-synth-mutants-") as temporary:
        jobs: list[tuple[Path, str]] = []
        for number, files in enumerate(itertools.islice(broken, max(0, most))):
            copy = Path(temporary) / f"mut-{number:03d}" / task.name
            shutil.copytree(task, copy)
            script = copy / "solution" / "solve.sh"
            script.write_text(parse._render_solution_script(files, before), encoding="utf-8")
            jobs.append((copy, "reference"))
        if runner is not None:
            results = {job: hygiene.ControlResult(*runner(*job)) for job in jobs}
        else:
            results = hygiene.run_control_trials(jobs, max_concurrent=min(4, len(jobs)))
    failed = [
        f"mutant {number}: {results[job].error or 'container infrastructure error'}"
        for number, job in enumerate(jobs)
        if results[job].infra
    ]
    if failed:
        why = "docker mutant verification infrastructure error: " + "; ".join(failed[:3])
        return len(jobs), 0, why
    caught = sum((result.score or 0) <= hygiene.SCORE_TOLERANCE for result in results.values())
    return len(jobs), caught, None


@checked(frozen=True)
class VerifyOptions:
    verify_mode: Annotated[
        one_of(*VERIFY_MODES, **{"local-python": "local_python"}), option("How they are checked.")
    ] = "static"
    min_mutant_kill_rate: Annotated[
        Share, option("Share of the broken versions that its check must catch.")
    ] = 0.5
    runner: hygiene.ControlRunner | None = None
    allow_task_env: Annotated[NameList, option("Environment variables a task may read.")] = ()
    max_mutants: Annotated[Whole, option("Broken versions of each task.")] = 12
    include_alt_valid: Annotated[bool, option("Also try other right answers.")] = False

    def __post_init__(self) -> None:
        if self.verify_mode == "local_python":
            print(
                "actuator: warning: verify_mode='local_python' executes synthesized task code "
                "directly on the host without container sandboxing (use for trusted traces only; "
                "prefer 'static' or 'docker').",
                file=sys.stderr,
            )


def _run_checks(task: Path, how: VerifyOptions) -> tuple[dict[str, Any], str]:
    runner = how.runner
    if how.verify_mode == "local_python" and runner is None:
        limit = as_map(read_task_toml(task).get("verifier")).get("timeout_sec", 60.0)
        runner = _LocalRunner(max(1.0, float(limit)))
    name = f"task-synth:{task.name}"
    options = {"allow_task_env": how.allow_task_env, "include_alt_valid": how.include_alt_valid}
    report = hygiene.run_verifier_hygiene(
        [task], dataset=name, runner=runner, use_cache=False, **options
    )
    status = (*report.passed, *report.quarantined, *report.unchecked)[0]
    found = {f"{name}_score": getattr(status, f"{name}_score") for name in hygiene.CONTROLS}
    if not status.passed:
        return found, status.reason
    tried, caught, error = _score_mutants(task, runner, how.max_mutants)
    rate = caught / tried if tried else None
    found.update(mutants_total=tried, mutants_killed=caught, mutant_kill_rate=rate)
    least = how.min_mutant_kill_rate
    if not error and rate is None and least > 0:
        error = f"mutant check produced 0 mutants (min_mutant_kill_rate={least:.2f})"
    elif not error and rate is not None and rate < least - hygiene.SCORE_TOLERANCE:
        error = f"mutant kill rate {rate:.2f} ({caught}/{tried}) is below minimum {least:.2f}"
    return found, error or ""


def check_task(task: Path, how: VerifyOptions) -> TaskVerificationResult:
    """Check one task's files; outside ``static`` mode also run its controls and mutants."""
    task = task.resolve()  # its scripts run in other folders
    metadata = as_map(read_task_toml(task).get("metadata"))
    families = (metadata.get(key) for key in ("synth_family", "category", "family"))
    static = hygiene.audit_task_static(task, allow_task_env=how.allow_task_env)
    audit = _audit_verifier(task)
    parts = (("static audit", static), ("verifier anti-cheat audit", audit))
    reason = "; ".join(f"{what} failed: {'; '.join(why)}" for what, why in parts if why)
    passed = "static and verifier AST checks passed (runtime controls skipped in static mode)"
    found: dict[str, Any] = {}
    if not reason and how.verify_mode != "static":
        found, reason = _run_checks(task, how)
        passed = "passed all controls and mutant kill-rate checks"
    return TaskVerificationResult(
        task_id=task.name,
        task_dir=task,
        family=next((f.strip() for f in families if isinstance(f, str) and f.strip()), "unknown"),
        source_trace=str(metadata.get("source_trace") or task.name),
        passed=not reason,
        verify_mode=how.verify_mode,
        static_issues=tuple(static),
        verifier_audit_issues=tuple(audit),
        reason=reason or passed,
        **found,
    )


def verify_synthesized_task(
    task_dir: str | Path,
    *,
    _emit_local_python_warning: bool = True,
    **options: Any,
) -> TaskVerificationResult:
    """Check one task, with ``options`` as in :class:`VerifyOptions`."""
    if _emit_local_python_warning:
        how = VerifyOptions(**options)
    else:
        with contextlib.redirect_stderr(io.StringIO()):
            how = VerifyOptions(**options)
    return check_task(Path(task_dir), how)
