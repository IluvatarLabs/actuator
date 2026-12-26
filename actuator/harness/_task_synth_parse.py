"""Turn an agent's trace into Harbor tasks: replay its file edits, find where tests went green."""

from __future__ import annotations

import ast
import base64
import hashlib
import json
import logging
import re
import shlex
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path, PurePosixPath
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.harness._traces_records import pick, tool_kind, unwrap_reply
from actuator.harness.traces import CapturedTrace, collect_trace_files, load_traces
from actuator.net.redact import redact_text
from actuator.proxy.dialects import as_map

logger = logging.getLogger(__name__)
_SUFFIXES = (".jsonl", ".json")
_SAFE_PART = re.compile(r"(?!-)[A-Za-z0-9._-]+")
_IMAGE = re.compile(r"[A-Za-z0-9][A-Za-z0-9._/@:-]{0,254}")
_PATHS = ("file_path", "filePath", "path", "target_file")
_CONTENTS = ("content", "file_text", "text")
_OLD = ("old_string", "oldString", "old_str", "oldText", "target_content")
_NEW = ("new_string", "newString", "new_str", "newText", "replacement_content")
_LINE_NUMBERS = re.compile(r"^ *\d+(?:\t|→)", re.M)
_TEST_COMMAND = re.compile(
    r"(?i)(?:^|[;&|\s])(?:pytest|py\.test|python3?\s+-m\s+(?:pytest|unittest)|unittest|nosetests|tox)\b"
    r"|python3?\s+(?:[^\s;&|]*/)?(?:test_[^\s;&|]+\.py|[^\s;&|]+_test\.py)\b",
)
_NO_TESTS = re.compile(r"\bno tests ran\b|\bcollected 0 items\b", re.I)
_TESTS_FAILED = re.compile(
    r"\b\d+\s+failed\b|\bFAILED\b|ERROR collecting|AssertionError|"
    r"Traceback \(most recent call last\)"
)
_TESTS_PASSED = re.compile(r"\b\d+\s+passed\b|Ran\s+\d+\s+tests?\b.*\bOK\b", re.S)
_WHAT_TO_DO = {
    "repair": "Fix the bug in the workspace implementation",
    "build": "Implement the required functionality in the workspace",
    "extend": "Extend the existing workspace implementation with the requested behavior",
}
_SCRIPT_START = """\
#!/usr/bin/env bash
set -euo pipefail
WORKSPACE_DIR="${WORKSPACE_DIR:-/workspace}"
PYTHON_BIN="${PYTHON_BIN:-python3}"
"""
_APPLY_SOLUTION = """\
import base64, json, pathlib, sys

workspace = pathlib.Path(sys.argv[1])
payload = json.loads(base64.b64decode(sys.stdin.read()))
for item in payload["writes"]:
    path = workspace / item["path"]
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(base64.b64decode(item["b64"]))
for name in payload["deletes"]:
    (workspace / name).unlink(missing_ok=True)
"""
# Python and pytest load before the workspace is on the path, so nothing in it can stand in for them.
# The tests then get a module of the workspace before one of Python's with the same name, as usual.
_RUN_TESTS = """\
import importlib.util, pathlib, sys, types, unittest
pytest = importlib.util.find_spec("pytest") and importlib.import_module("pytest")
with open(3) as given:
    secret = given.read()
workspace, tests, answer = map(pathlib.Path, sys.argv[1:])
sys.path[:0] = [str(workspace), str(tests)]
for path in workspace.iterdir():
    if path.stem not in ("pytest", "_pytest", "unittest"):
        sys.modules.pop(path.stem, None)
if pytest:
    passed = pytest.main(["-q", "-p", "no:cacheprovider", str(tests)]) == 0
else:
    suite = unittest.TestSuite()
    for path in sorted({*tests.rglob("test_*.py"), *tests.rglob("*_test.py")}):
        sys.path.append(str(path.parent))
        spec = importlib.util.spec_from_file_location(path.stem, path)
        module = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(module)
        suite.addTests(unittest.defaultTestLoader.loadTestsFromModule(module))
        for name, test in vars(module).items():
            is_own = getattr(test, "__module__", None) == module.__name__
            if name.startswith("test_") and is_own and isinstance(test, types.FunctionType):
                suite.addTest(unittest.FunctionTestCase(test))
    passed = suite.countTestCases() and unittest.TextTestRunner().run(suite).wasSuccessful()
answer.write_text(secret if passed else "")
"""
# Only a test program that gets to its end can hand back the secret, which is new for each grading
# and read before any code of the workspace runs. Code in that process could still dig it out.
_TEST_SCRIPT = """\
REWARD_PATH="${REWARD_PATH:-/logs/verifier/reward.txt}"
TEST_DIR="$(cd "$(dirname "$0")" && pwd)"
mkdir -p "$(dirname "${REWARD_PATH}")"
export PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH="${WORKSPACE_DIR}:${TEST_DIR}${PYTHONPATH:+:${PYTHONPATH}}"
SECRET="${RANDOM}-${RANDOM}-${RANDOM}"
ANSWER="$(mktemp)"
"${PYTHON_BIN}" -I -B - "${WORKSPACE_DIR}" "${TEST_DIR}" "${ANSWER}" 3<<<"${SECRET}" <<'PYEOF' || true
%s
PYEOF
if [ "$(cat "${ANSWER}")" = "${SECRET}" ]; then PASSED=1; else PASSED=0; fi
echo "${PASSED}" > "${REWARD_PATH}"
"""

Files = dict[str, str]


@dataclass(frozen=True)
class Episode:
    source_trace: str
    family: str
    request: str
    before: Files
    after: Files
    tests: Files


@dataclass(frozen=True)
class _Edit:
    path: str
    old: str
    new: str | None
    everywhere: bool = False


@dataclass(frozen=True)
class _TestRun:
    command: str
    passed: bool | None
    files: Files


def refused(message: str, code: str = "invalid_config") -> ActuatorRefusal:
    return ActuatorRefusal(message, code=code)


def _scrub_text(text: str, *, scrub_homebrew: bool = False) -> str:
    text = redact_text(text, home_replacement="/workspace")[0]
    if scrub_homebrew:
        text = text.replace("/opt/homebrew/", "/usr/local/")
        text = re.sub(r"[A-Za-z]:\\{1,2}", "/workspace/", text)
    return text


def _slug(text: str, longest: int) -> str:
    return re.sub(r"[^a-z0-9]+", "-", text.lower()).strip("-")[:longest].rstrip("-") or "trace"


def _validate_base_image(base_image: Any) -> str:
    named = isinstance(base_image, str) and _IMAGE.fullmatch(base_image)
    if not named or ".." in base_image:
        raise refused(
            f"Invalid base_image {base_image!r}: must match ^[A-Za-z0-9][A-Za-z0-9._/@:-]*$, be "
            "<=255 chars, and contain no whitespace, control chars, or '..'."
        )
    return base_image


def _normalize_workspace_path(path: Any, *, project_dir: str = "") -> str | None:
    path = str(path or "").strip().replace("\\", "/")
    for base in (project_dir.replace("\\", "/").rstrip("/"), "/workspace"):
        path = path.removeprefix(f"{base}/") if base else path
    while path.startswith("./"):
        path = path[2:]
    parts = re.split("/+", path)
    if any(part in (".", "..", ".git") or not _SAFE_PART.fullmatch(part) for part in parts):
        return None
    return "/".join(parts)


def _collect_safe_trace_files(root: Path) -> list[Path]:
    return [path for path in collect_trace_files(root) if path.suffix.lower() in _SUFFIXES]


def read_operational_traces(traces_path: str | Path) -> Iterator[tuple[str, CapturedTrace]]:
    """Every trace in a file or folder, with a name for it that stays the same between runs."""
    root = Path(traces_path).expanduser()
    if not root.exists():
        raise ActuatorRefusal(
            f"Traces path does not exist: {root}. Provide a .jsonl/.json file or directory."
        )
    if root.is_file() and root.suffix.lower() not in _SUFFIXES:
        raise ActuatorRefusal(
            f"Expected a .jsonl or .json trace file, got {root.suffix or 'no extension'}: {root}"
        )
    for file in [root] if root.is_file() else _collect_safe_trace_files(root):
        try:
            traces = load_traces(file)
        except ActuatorRefusal as exc:
            logger.warning("Skipped %s: %s", file, exc)
            continue
        for trace in traces:
            digest = hashlib.sha256(f"{file.name}::{trace.trace_id}".encode()).hexdigest()[:8]
            own_id = trace.trace_id not in ("", file.stem)
            session = f"{_slug(trace.trace_id, 16)}-" if own_id else ""
            yield f"{_slug(file.stem, 24)}-{session}{digest}", trace


def _argument(arguments: Mapping[str, Any], names: Sequence[str]) -> Any:
    return next((arguments[n] for n in names if n in arguments), None)


def _read_edits(kind: str, arguments: Mapping[str, Any]) -> Iterator[_Edit]:
    if kind == "patch":
        patch = str(pick(arguments, "patch", "input", "diff", "raw") or "")
        for section in re.split(r"^\*\*\* ", patch, flags=re.M)[1:]:
            header, _, body = section.partition("\n")
            action, _, path = header.partition(" File:")
            if action == "Delete":
                yield _Edit(path, "", None)
            elif action == "Add":
                yield _Edit(
                    path, "", "".join(f"{l.removeprefix('+')}\n" for l in body.splitlines())
                )
            elif action == "Update":
                for hunk in re.split(r"^@@.*$", body, flags=re.M):
                    lines = hunk.splitlines()
                    old = "\n".join(l[1:] for l in lines if l[:1] in ("-", " "))
                    new = "\n".join(l[1:] for l in lines if l[:1] in ("+", " "))
                    if old:
                        yield _Edit(path, old, new)
        return
    path = str(pick(arguments, *_PATHS) or "")
    if kind == "delete":
        yield _Edit(path, "", None)
    elif kind == "write":
        content = _argument(arguments, _CONTENTS)
        if isinstance(content, str):
            yield _Edit(path, "", content)
    else:
        edits = arguments.get("edits")
        for edit in map(as_map, edits if isinstance(edits, list) else [arguments]):
            old = _argument(edit, _OLD)
            new = _argument(edit, _NEW)
            if isinstance(old, str) and isinstance(new, str):
                yield _Edit(path, old, new, bool(edit.get("replace_all")))


def _replay(trace: CapturedTrace) -> tuple[Files, list[_TestRun]]:
    replies = {t.tool_call_id: t for t in trace.turns if t.role == "tool"}
    project = str(trace.metadata.get("cwd") or "").strip()
    found: Files = {}
    steps: list[_Edit | tuple[str, bool | None]] = []
    changed: set[str] = set()
    for call in (c for turn in trace.turns for c in turn.tool_calls):
        asked = str(call.arguments.get("command") or "").strip().lower()
        kind = tool_kind(call.name)
        if kind == "edit" and asked in ("create", "view"):
            kind = "write" if asked == "create" else "read"
        said: Any = call if call.output is not None else replies.get(call.call_id, call)
        output = (call.output if said is call else said.content) or ""
        exit_code = 1 if said.exit_code is None and said.is_error else said.exit_code
        if kind == "read":
            path = _normalize_workspace_path(pick(call.arguments, *_PATHS), project_dir=project)
            if path and output and not exit_code and path not in changed:
                numbered = len(_LINE_NUMBERS.findall(output)) == len(output.splitlines())
                found.setdefault(path, _LINE_NUMBERS.sub("", output) if numbered else output)
            continue
        output, exit_code = unwrap_reply(output, exit_code)
        if kind == "shell":
            cmd = pick(call.arguments, "command", "cmd", "script") or ""
            if isinstance(cmd, str):
                command = cmd.strip()
            else:
                parts = [str(p) for p in cmd]
                sh = len(parts) > 2 and parts[0].endswith("sh") and parts[1] in ("-c", "-lc")
                command = parts[2].strip() if sh else " ".join(parts)
            if _TEST_COMMAND.search(command):
                if _NO_TESTS.search(output):
                    passed: bool | None = False
                elif exit_code is not None:
                    passed = exit_code == 0
                elif _TESTS_FAILED.search(output):
                    passed = False
                else:
                    passed = True if _TESTS_PASSED.search(output) else None
                steps.append((command, passed))
        elif kind and not exit_code:
            for edit in _read_edits(kind, call.arguments):
                path = _normalize_workspace_path(edit.path, project_dir=project)
                if path:
                    steps.append(_Edit(path, edit.old, edit.new, edit.everywhere))
                    changed.add(path)
    files = dict(found)
    runs: list[_TestRun] = []
    for step in steps:
        if isinstance(step, tuple):
            runs.append(_TestRun(*step, dict(files)))
        elif step.new is None:
            files.pop(step.path, None)
        elif not step.old:
            files[step.path] = step.new
        else:
            text = files.get(step.path, "")
            if step.old in text:
                files[step.path] = text.replace(step.old, step.new, -1 if step.everywhere else 1)
    return found, runs


def is_test_file(name: str) -> bool:
    path = PurePosixPath(name)
    named = path.name == "conftest.py" or _runs_in_pytest(path.name)
    return path.suffix == ".py" and (named or "tests" in path.parts[:-1])


def _runs_in_pytest(name: str) -> bool:
    return name.endswith("_test.py") or (name.startswith("test_") and name.endswith(".py"))


def _split_tests(files: Files) -> tuple[Files, Files]:
    tests = {name: files[name] for name in sorted(files) if is_test_file(name)}
    return {name: files[name] for name in sorted(files) if name not in tests}, tests


def _inline_test(command: str) -> Files:
    try:
        words = shlex.split(command)
        code = words[words.index("-c") + 1]
        ast.parse(code)
    except (IndexError, SyntaxError, ValueError):
        return {}
    if "assert" not in code:
        return {}
    body = "\n".join(f"    {line}" if line.strip() else "" for line in code.splitlines())
    return {"test_verifier.py": f"def test_inline_check():\n{body}\n"}


def _definitions(source: str) -> int:
    try:
        nodes = ast.walk(ast.parse(source))
    except SyntaxError:
        return 0
    return sum(isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef, ast.ClassDef)) for n in nodes)


def find_episodes(name: str, trace: CapturedTrace, families: Sequence[str]) -> list[Episode]:
    """The tasks whose solution is the code at the trace's last passing test run."""
    found, runs = _replay(trace)
    passed = [i for i, run in enumerate(runs) if run.passed]
    if not passed:
        return []
    last = runs[passed[-1]]
    after, tests = _split_tests(last.files)
    tests = tests or _inline_test(last.command)
    if not after or not tests:
        return []
    begun = _split_tests(found)[0]
    before: dict[str, Files] = {}
    if "repair" in families:
        failed = [r for r in runs[: passed[-1]] if r.passed is False]
        code = None
        for r in reversed(failed):
            candidate = _split_tests(r.files)[0]
            if candidate and candidate != after:
                code = candidate
                break
        if code:
            before["repair"] = code
    if "extend" in families:
        first, first_tests = _split_tests(runs[passed[0]].files)
        if first and first != after and first_tests != tests:
            before["extend"] = first
        elif not before and begun and begun != after:
            if len(after) > len(begun) or any(
                _definitions(after.get(n, "")) > _definitions(begun[n]) for n in begun
            ):
                before["extend"] = begun
    if "build" in families and not before and not after.keys() <= begun.keys():
        before["build"] = begun
    request = next(
        (t.content.strip() for t in trace.turns if t.role == "user" and t.content.strip()), ""
    )
    return [Episode(name, family, request, code, after, tests) for family, code in before.items()]


def _render_solution_script(after: Files, before: Files) -> str:
    for name in (*after, *before):
        if _normalize_workspace_path(name) != name:
            raise refused(f"Unsafe workspace path in synthesized solution: {name!r}.")

    def encoded(text: str) -> str:
        return base64.b64encode(text.encode()).decode()

    writes = [{"path": name, "b64": encoded(after[name])} for name in sorted(after)]
    payload = {"writes": writes, "deletes": sorted(before.keys() - after.keys())}
    return (
        f'{_SCRIPT_START}mkdir -p "${{WORKSPACE_DIR}}"\n'
        f'PAYLOAD_BASE64="{encoded(json.dumps(payload, sort_keys=True))}"\n'
        f'printf %s "${{PAYLOAD_BASE64}}" | "${{PYTHON_BIN}}" -c \'{_APPLY_SOLUTION}\' '
        '"${WORKSPACE_DIR}"\n'
    )


def _verifier_files(tests: Files) -> Files:
    placed: Files = {}
    names = {name: PurePosixPath(name.removeprefix("tests/")) for name in sorted(tests)}
    if not any(_runs_in_pytest(path.name) for path in names.values()):
        helpers = ("conftest.py", "__init__.py")
        usable = [name for name, path in names.items() if path.name not in helpers]
        usable.sort(key=lambda name: not re.search(r"def test_|assert ", tests[name]))
        for name in usable[:1]:
            names[name] = names[name].with_name(f"test_{names[name].name}")
    for name, path in names.items():
        free = path
        number = 2
        while free.as_posix() in placed:
            free = path.with_name(f"{path.stem}_{number}.py")
            number += 1
        placed[free.as_posix()] = tests[name]
    return placed


def write_task(
    folder: Path, episode: Episode, *, base_image: str, agent_sec: float, verifier_sec: float
) -> None:
    """Write an episode as a Harbor task that runs without network, with secrets removed. Its tests
    run in a container of their own, where nothing the agent left running can touch them."""
    held = (episode.before, episode.after, episode.tests)
    before, after, tests = ({n: _scrub_text(text) for n, text in part.items()} for part in held)
    # JSON strings are valid TOML strings.
    source = json.dumps(episode.source_trace, ensure_ascii=False)
    family = json.dumps(episode.family)
    config = (
        'artifacts = ["/workspace"]\n\n'
        f"[metadata]\nsource_trace = {source}\nfamily = {source}\n"
        f"synth_family = {family}\ncategory = {family}\n"
        'synthesized_by = "actuator.task_synth"\nlicense = "proprietary-derived"\n'
        f"base_image = {json.dumps(base_image)}\n\n"
        '[environment]\nnetwork_mode = "no-network"\ncpus = 1\nmemory_mb = 2048\n\n'
        f'[agent]\ntimeout_sec = {agent_sec:.1f}\nnetwork_mode = "no-network"\n\n'
        f'[verifier]\ntimeout_sec = {verifier_sec:.1f}\nnetwork_mode = "no-network"\n'
        'environment_mode = "separate"\n'
    )
    request = _scrub_text(episode.request, scrub_homebrew=True).strip()
    instruction = (
        f"# Task ({episode.family})\n\n{_WHAT_TO_DO[episode.family]} under `/workspace` so that "
        "all behavior checks pass offline.\n\n"
        + (f"## Request\n\n{request}\n\n" if request else "")
        + "## Workspace Files\n\n"
        + "".join(f"- `{name}`\n" for name in sorted(after))
    )
    files = {
        "task.toml": config,
        "instruction.md": instruction,
        "environment/Dockerfile": (
            f"FROM {base_image}\nWORKDIR /workspace\nCOPY workspace/ /workspace/\n"
        ),
        "solution/solve.sh": _render_solution_script(after, before),
        "tests/test.sh": _SCRIPT_START + _TEST_SCRIPT % _RUN_TESTS.rstrip(),
        **{f"environment/workspace/{name}": text for name, text in before.items()},
        **{f"tests/{name}": text for name, text in _verifier_files(tests).items()},
    }
    if not before:
        files["environment/workspace/.gitkeep"] = ""
    for name, text in files.items():
        path = folder / name
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(text, encoding="utf-8")
        if path.suffix == ".sh":
            path.chmod(0o755)
