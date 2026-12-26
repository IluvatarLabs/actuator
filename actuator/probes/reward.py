"""``transform.reward``: validating reward specs and building their callables."""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
import urllib.parse
from collections.abc import Iterable, Mapping
from pathlib import Path
from typing import Any

from actuator.errors import install_command
from actuator.probes import PACK_NAMES, Probe, load_pack
from actuator.probes.envs import BUILTIN_ENV_NAMES, load_environment
from actuator.probes.envs.base import completion_text

TRL_REWARDS = ("accuracy_reward", "reasoning_accuracy_reward", "think_format_reward")
_TRL_FACTORIES = (
    "get_cosine_scaled_reward",
    "get_repetition_penalty_reward",
    "get_soft_overlong_punishment",
)
_NEEDS_MATH_VERIFY = ("accuracy_reward", "reasoning_accuracy_reward")


def spec_problem(spec: str) -> str | None:
    try:
        for entry, _ in _entries(spec):
            problem = _entry_problem(entry)
            if problem:
                return f"transform.reward: {problem}"
    except ValueError as exc:
        return f"transform.reward: {exc}."
    return None


def _entry_problem(entry: str) -> str | None:
    kind, colon, rest = entry.partition(":")
    name = rest.strip()
    if entry.startswith("judge:group:"):
        from actuator.probes.group_judge import parse_group_judge_spec

        parse_group_judge_spec(entry)
        return None
    if colon and kind == "judge":
        from actuator.probes.judge import parse_judge_spec

        parse_judge_spec(entry)
        return None
    if colon and kind == "env":
        if name.lower() in BUILTIN_ENV_NAMES:
            return None
        avail = ", ".join(f"env:{k}" for k in BUILTIN_ENV_NAMES)
        return f"unknown built-in RL environment {name.lower()!r}; available: {avail}."
    if colon and kind == "verifier":
        return f"unknown verifier {name.lower()!r}; use env:<name>, trl:<name>, judge:<model>, or file.py:fn."
    if colon and kind == "rm":
        return (
            None if name else "rm: requires a reward model (rm:owner/repo@rev or rm:path/to/model)."
        )
    if colon and kind == "trl":
        if rest in _TRL_FACTORIES:
            return f"trl:{rest} is a factory; wrap 'reward = {rest}(...)' in a .py file and pass file.py:reward."
        if rest not in TRL_REWARDS:
            avail = ", ".join(f"trl:{k}" for k in TRL_REWARDS)
            return f"TRL has no reward {rest!r}; available: {avail}."
        if rest in _NEEDS_MATH_VERIFY and importlib.util.find_spec("math_verify") is None:
            return f"trl:{rest} requires math-verify ({install_command('trl')}), or a probe pack."
        return None
    found = _file_entry(entry)
    if found:
        problem = _file_problem(*found)
        return problem.removeprefix("transform.reward: ") if problem else None
    if entry in PACK_NAMES:
        return None
    packs = ", ".join(PACK_NAMES)
    return f"{entry!r} is not a probe pack ({packs}), env:<name>, judge:<model>, trl:<name>, or file.py:fn."


def reward_problem(spec: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    for entry, _ in _entries(spec):
        problem = None
        if entry.startswith("trl:") and entry.removeprefix("trl:") in _NEEDS_MATH_VERIFY:
            for num, row in enumerate(rows, start=1):
                if row.get("solution") is None:
                    return (
                        f"transform.reward: {entry} requires 'solution' column, "
                        f"missing on row {num} (fields: {sorted(row)})"
                    )
        elif entry.startswith("verifier:"):
            problem = f"transform.reward: built-in verifier {entry!r} is not installed here"
        elif entry.startswith("env:"):
            check = getattr(load_environment(entry), "rows_problem", None)
            problem = check(rows) if check else None
        elif not entry.startswith(("trl:", "rm:", "judge:")) and not _file_entry(entry):
            problem = _pack_problem(entry, rows)
        if problem:
            return problem
    return None


def row_checking_environments(spec: str) -> list[str]:
    return [
        e
        for e, _ in _entries(spec)
        if e.startswith("env:") and hasattr(load_environment(e), "rows_problem")
    ]


def reward_functions(
    spec: str, dataset: Any, *, training: bool = False
) -> tuple[list[Any], list[float] | None]:
    from actuator.recipes.pipeline import FlowError

    problem = reward_problem(spec, dataset)
    if problem:
        raise FlowError(f"{problem}. Fix those rows, or name another reward.")
    entries = _entries(spec)
    modules: dict[Path, Any] = {}
    weights = [w for _, w in entries]
    fns = [_reward_function(e, modules, training=training) for e, _ in entries]
    return fns, None if all(w is None for w in weights) else [
        1.0 if w is None else w for w in weights
    ]


def _reward_function(entry: str, modules: dict[Path, Any], *, training: bool) -> Any:
    if entry.startswith("judge:group:"):
        from actuator.probes.group_judge import group_judge_reward

        return group_judge_reward(entry)
    if entry.startswith("judge:"):
        from actuator.probes.judge import judge_reward

        return judge_reward(entry)
    if entry.startswith("env:"):
        return load_environment(entry).reward_func()
    if entry.startswith("trl:"):
        from actuator.adapters.trl.methods import trl_reward

        return trl_reward(entry.removeprefix("trl:"))
    if entry.startswith("rm:"):
        from actuator.adapters.trl.methods import model_reward

        return model_reward(entry.removeprefix("rm:").strip(), training=training)
    found = _file_entry(entry)
    if found:
        path = found[0].resolve()
        modules.setdefault(path, _run_file(path))
        return getattr(modules[path], found[1])
    return _pack_reward(entry)


def default_for(columns: Iterable[str]) -> tuple[str, str] | None:
    names = set(columns)
    if "prompt" not in names:
        return None
    if "solution" in names:
        return ("trl:accuracy_reward", "rows have 'solution'; graded with TRL accuracy_reward")
    if "answer" in names:
        return ("gsm8k-mini", "rows have 'answer'; graded with gsm8k-mini")
    return None


def _parse_weight(raw: str, ctx: str, ex: str) -> float:
    try:
        w = float(raw)
    except ValueError:
        w = math.nan
    if not math.isfinite(w):
        raise ValueError(f"weight in {ctx!r} is not a number; write as {ex}")
    return w


def _entries(spec: str) -> list[tuple[str, float | None]]:
    found: list[tuple[str, float | None]] = []
    for item in (p.strip() for p in spec.split(",")):
        entry = item
        weight: float | None = None
        if item.startswith("judge:") and "?" in item:
            target, _, opts = item.partition("?")
            query = urllib.parse.parse_qsl(opts)
            for k, v in query:
                if k.strip() == "weight":
                    weight = _parse_weight(v, item, "weight=0.5")
            kept = urllib.parse.urlencode([p for p in query if p[0].strip() != "weight"])
            entry = f"{target}?{kept}" if kept else target
        elif "=" in item:
            head, _, tail = item.rpartition("=")
            entry = head.strip()
            weight = _parse_weight(tail, item, f"{entry}=0.5") if entry else None
        if not entry:
            raise ValueError(f"{spec!r} has an empty entry; separate rewards with commas")
        found.append((entry, weight))
    return found


def _file_entry(entry: str) -> tuple[Path, str] | None:
    path, colon, name = entry.rpartition(":")
    return (Path(path).expanduser(), name) if colon and name and path.endswith(".py") else None


def _file_problem(path: Path, name: str, key: str = "transform.reward") -> str | None:
    if not path.is_file():
        return f"{key}: {str(path)!r} does not exist (resolved to {path.resolve()})."
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        return f"{key}: {path} cannot be parsed as Python ({exc})."
    defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef)):
            defined.add(node.name)
        elif isinstance(node, (ast.Assign, ast.AnnAssign)):
            targets = node.targets if isinstance(node, ast.Assign) else [node.target]
            defined.update(t.id for t in targets if isinstance(t, ast.Name))
    return (
        None if name in defined else f"{key}: {path} defines no {name!r} (found {sorted(defined)})."
    )


def _run_file(path: Path) -> Any:
    name = f"actuator_reward_{path.stem}"
    spec = importlib.util.spec_from_file_location(name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} cannot be loaded as a Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[name] = module
    spec.loader.exec_module(module)
    return module


def _pack_col(pack_name: str) -> tuple[Any, str]:
    pack = load_pack(pack_name)
    return pack, "check" if pack.rubric.kind == "format_adherence" else "answer"


def _pack_problem(pack_name: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    pack, col = _pack_col(pack_name)
    values: set[str] = set()
    for num, row in enumerate(rows, start=1):
        if row.get(col) is None:
            return f"transform.reward: {pack_name!r} requires {col!r}, missing on row {num} (fields: {sorted(row)})"
        values.add(row[col] if isinstance(row[col], str) else json.dumps(row[col]))
    try:
        for val in values:
            pack.rubric.score_one("", Probe("", "", **{col: val}))
    except ValueError as exc:
        return f"transform.reward: {pack_name!r} cannot grade {col!r}: {exc}"
    return None


def _pack_reward(pack_name: str) -> Any:
    pack, col = _pack_col(pack_name)

    def reward(completions: list[Any], **columns: Any) -> list[float]:
        return [
            pack.rubric.score_one(
                completion_text(c),
                Probe("", "", **{col: v if isinstance(v, str) else json.dumps(v)}),
            )
            for c, v in zip(completions, columns[col], strict=True)
        ]

    reward.__name__ = pack_name
    return reward
