"""``transform.reward`` parsing, pre-flight validation, and GRPO reward assembly (stdlib-only)."""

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

__all__ = [
    "TRL_REWARDS",
    "default_for",
    "graded",
    "graded_field",
    "reward_functions",
    "reward_problem",
    "spec_problem",
]

TRL_REWARDS: tuple[str, ...] = (
    "accuracy_reward",
    "reasoning_accuracy_reward",
    "think_format_reward",
)
_TRL_FACTORIES = (
    "get_cosine_scaled_reward",
    "get_repetition_penalty_reward",
    "get_soft_overlong_punishment",
)
_NEEDS_MATH_VERIFY = ("accuracy_reward", "reasoning_accuracy_reward")
_LAST_NUMBER_PACK = "gsm8k-mini"


def spec_problem(spec: str) -> str | None:
    """Validate a ``transform.reward`` spec statically before spending compute, or return ``None``."""
    from actuator.probes import PACK_NAMES
    from actuator.probes.envs import BUILTIN_ENV_NAMES
    from actuator.probes.judge import parse_judge_spec

    try:
        from actuator.probes.verifiers import BUILTIN_VERIFIER_NAMES
    except ImportError:
        BUILTIN_VERIFIER_NAMES = ()

    try:
        entries = _entries(spec)
    except ValueError as exc:
        return f"transform.reward: {exc}."

    for entry, _weight in entries:
        if entry.startswith("judge:group:"):
            from actuator.probes.group_judge import parse_group_judge_spec

            try:
                parse_group_judge_spec(entry)
            except ValueError as exc:
                return f"transform.reward: {exc}."
        elif entry.startswith("judge:"):
            try:
                parse_judge_spec(entry)
            except ValueError as exc:
                return f"transform.reward: {exc}."
        elif entry.startswith("env:"):
            name = entry.removeprefix("env:").strip().lower()
            if name not in BUILTIN_ENV_NAMES:
                return (
                    f"transform.reward: unknown built-in RL environment {name!r}. Available "
                    f"environments are {', '.join(f'env:{n}' for n in BUILTIN_ENV_NAMES)}."
                )
        elif entry.startswith("verifier:"):
            name = entry.removeprefix("verifier:").strip().lower()
            if not BUILTIN_VERIFIER_NAMES:
                return (
                    f"transform.reward: unknown verifier {name!r}; no built-in verifiers are installed here. "
                    f"Use an environment (env:<name>), TRL reward (trl:<name>), LLM judge (judge:<model>), or reward file (path/to/file.py:function)."
                )
            if name not in BUILTIN_VERIFIER_NAMES:
                return (
                    f"transform.reward: unknown built-in verifier {name!r}. Available "
                    "verifiers are "
                    f"{', '.join(f'verifier:{n}' for n in BUILTIN_VERIFIER_NAMES)}."
                )
        elif entry.startswith("rm:"):
            if not entry.removeprefix("rm:").strip():
                return (
                    "transform.reward: rm: is followed by no reward model. Name one as "
                    "rm:owner/repo@revision, or rm:path/to/model for one on this computer."
                )
        elif entry.startswith("trl:"):
            name = entry.removeprefix("trl:")
            if name in _TRL_FACTORIES:
                return (
                    f"transform.reward: trl:{name} builds a reward from arguments you choose, and trl:<name> takes none. "
                    f"In your own .py file write 'from trl.rewards import {name}' and 'reward = {name}(...)' with your arguments, then name it as path/to/file.py:reward."
                )
            if name not in TRL_REWARDS:
                return (
                    f"transform.reward: TRL has no reward function {name!r}. Its reward "
                    f"functions are {', '.join(f'trl:{n}' for n in TRL_REWARDS)}."
                )
            if name in _NEEDS_MATH_VERIFY and importlib.util.find_spec("math_verify") is None:
                from actuator.errors import install_command

                return (
                    f"transform.reward: trl:{name} checks answers with math-verify, which is "
                    f"not installed here. Install it with {install_command('trl')}, or reward "
                    "with a probe pack."
                )
        else:
            found = _file_entry(entry)
            if found is not None:
                problem = _file_problem(*found)
                if problem is not None:
                    return problem
            elif entry not in PACK_NAMES:
                verifier_hint = (
                    "a built-in verifier (verifier:<name>), " if BUILTIN_VERIFIER_NAMES else ""
                )
                return (
                    f"transform.reward: {entry!r} is not an installed probe pack ({', '.join(PACK_NAMES)}), "
                    f"a built-in environment (env:<name>), {verifier_hint}an LLM judge (judge:<model>), "
                    f"a TRL reward (trl:<name>), or a function in a reward file (path/to/file.py:function). Name one of those."
                )
    return None


def reward_problem(spec: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """Return why a reward in ``spec`` cannot grade ``rows``, or ``None``."""
    for entry, _weight in _entries(spec):
        if entry.startswith("trl:"):
            problem = _solution_problem(entry, rows)
        elif entry.startswith("verifier:"):
            problem = _verifier_problem(entry, rows)
        elif entry.startswith("env:"):
            problem = _environment_problem(entry, rows)
        elif entry.startswith(("rm:", "judge:group:", "judge:")) or _file_entry(entry) is not None:
            continue
        else:
            problem = _pack_problem(entry, rows)
        if problem is not None:
            return problem
    return None


def _verifier_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    del rows
    from actuator.probes.verifiers import BUILTIN_VERIFIER_NAMES

    name = entry.removeprefix("verifier:").strip().lower()
    return (
        None
        if name in BUILTIN_VERIFIER_NAMES
        else f"transform.reward: built-in verifier {entry!r} is not installed here"
    )


def _environment_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    from actuator.probes.envs import load_environment

    check = getattr(load_environment(entry), "rows_problem", None)
    return None if check is None else check(rows)


def row_checking_environments(spec: str) -> list[str]:
    """Return ``env:`` entries in ``spec`` that declare a pre-flight ``rows_problem`` check."""
    from actuator.probes.envs import load_environment

    return [
        entry
        for entry, _ in _entries(spec)
        if entry.startswith("env:") and hasattr(load_environment(entry), "rows_problem")
    ]


def _solution_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    if entry.removeprefix("trl:") not in _NEEDS_MATH_VERIFY:
        return None
    for number, row in enumerate(rows, start=1):
        if row.get("solution") is None:
            return (
                f"transform.reward: {entry} compares each answer with the row's 'solution' column, and row {number} of "
                f"transform.dataset has none (its fields: {sorted(row)}). Give the column that holds each prompt's correct "
                f"answer as 'solution', for example actuator train --columns YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=solution "
                f"(a mapping reads exactly the columns it names, so name the prompt's too), or reward with a reward file "
                f"that reads the column you have (path/to/file.py:function)"
            )
    return None


def reward_functions(
    spec: str, dataset: Any, *, training: bool = False
) -> tuple[list[Any], list[float] | None]:
    """Build GRPO reward functions and optional weights for ``spec``."""
    from actuator.recipes.pipeline import FlowError

    problem = reward_problem(spec, dataset)
    if problem is not None:
        raise FlowError(f"{problem}. Fix those rows, or name another reward.")
    entries = _entries(spec)
    modules: dict[Path, Any] = {}
    funcs: list[Any] = []
    for entry, _weight in entries:
        if entry.startswith("judge:group:"):
            from actuator.probes.group_judge import group_judge_reward

            funcs.append(group_judge_reward(entry))
        elif entry.startswith("judge:"):
            from actuator.probes.judge import judge_reward

            funcs.append(judge_reward(entry))
        elif entry.startswith("env:"):
            from actuator.probes.envs import load_environment

            funcs.append(load_environment(entry).reward_func())
        elif entry.startswith("verifier:"):
            try:
                from actuator.probes.verifiers import load_verifier
            except ImportError as exc:
                raise FlowError(
                    f"transform.reward: built-in verifier {entry!r} is not installed here."
                ) from exc
            funcs.append(load_verifier(entry))
        elif entry.startswith("trl:"):
            from actuator.adapters.trl.methods import trl_reward

            funcs.append(trl_reward(entry.removeprefix("trl:")))
        elif entry.startswith("rm:"):
            from actuator.adapters.trl.methods import model_reward

            funcs.append(model_reward(entry.removeprefix("rm:").strip(), training=training))
        else:
            found = _file_entry(entry)
            if found is None:
                funcs.append(_pack_reward(entry))
            else:
                path = found[0].resolve()
                name = found[1]
                modules.setdefault(path, _run_file(path))
                funcs.append(getattr(modules[path], name))
    declared = [weight for _, weight in entries]
    if all(w is None for w in declared):
        return funcs, None
    return funcs, [1.0 if w is None else w for w in declared]


def default_for(columns: Iterable[str]) -> tuple[str, str] | None:
    """Pick a default reward spec and plain-English reason from dataset column names."""
    names = set(columns)
    if "prompt" not in names:
        return None
    if "solution" in names:
        return (
            "trl:accuracy_reward",
            (
                "the rows have a 'solution' column, so each answer is checked against it "
                "(TRL's accuracy_reward, which compares the math)"
            ),
        )
    if "answer" in names:
        return (
            _LAST_NUMBER_PACK,
            (
                "the rows have an 'answer' column, so each answer's last number is compared "
                f"with it (the {_LAST_NUMBER_PACK} rubric)"
            ),
        )
    return None


def graded_field(pack: Any) -> str:
    return "check" if pack.rubric.kind == "format_adherence" else "answer"


def graded(value: Any) -> str:
    return value if isinstance(value, str) else json.dumps(value)


def _parse_weight(raw: str, context: str, example: str) -> float:
    try:
        weight = float(raw)
    except ValueError:
        weight = math.nan
    if not math.isfinite(weight):
        raise ValueError(f"the weight in {context!r} is not a number; write it as {example}")
    return weight


def _entries(spec: str) -> list[tuple[str, float | None]]:
    """Parse ``spec`` into ``(entry, weight)`` pairs."""
    out: list[tuple[str, float | None]] = []
    for item in spec.split(","):
        stripped = item.strip()
        if not stripped:
            raise ValueError(
                (
                    f"{spec!r} has an empty entry; name each reward once, separated by "
                    "commas, for example gsm8k-mini,trl:think_format_reward=0.5"
                )
            )
        if stripped.startswith(("judge:group:", "judge:")) and "?" in stripped:
            target, query = stripped.split("?", 1)
            weight: float | None = None
            kept: list[tuple[str, str]] = []
            for qk, qv in urllib.parse.parse_qsl(query, keep_blank_values=False):
                if qk.strip() == "weight":
                    weight = _parse_weight(qv, stripped, "weight=0.5")
                else:
                    kept.append((qk, qv))
            out.append((f"{target}?{urllib.parse.urlencode(kept)}" if kept else target, weight))
            continue

        head, equals, tail = item.rpartition("=")
        entry = (head if equals else item).strip()
        if not entry:
            raise ValueError(
                (
                    f"{spec!r} has an empty entry; name each reward once, separated by "
                    "commas, for example gsm8k-mini,trl:think_format_reward=0.5"
                )
            )
        weight = _parse_weight(tail, stripped, f"{entry}=0.5") if equals else None
        out.append((entry, weight))
    return out


def _file_entry(entry: str) -> tuple[Path, str] | None:
    path, colon, name = entry.rpartition(":")
    return (Path(path).expanduser(), name) if colon and name and path.endswith(".py") else None


def _file_problem(path: Path, name: str, key: str = "transform.reward") -> str | None:
    """Validate via AST that ``path`` exists, parses, and defines ``name`` at top level."""
    if not path.is_file():
        return (
            f"{key}: the file {str(path)!r} does not exist (it resolves to {path.resolve()}; "
            f"relative paths resolve from the directory actuator runs in). Name a .py file and the function in it: path/to/file.py:function."
        )
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        return f"{key}: {path} cannot be read as Python ({exc}). Fix the file."
    defined: set[str] = set()
    for node in tree.body:
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    if name not in defined:
        return (
            f"{key}: {path} defines no {name!r} at its top level (it defines {sorted(defined)}"
            f"). Name a function the file defines: {path}:<function>."
        )
    return None


def _run_file(path: Path) -> Any:
    """Load a user reward Python file under a prefixed module name."""
    module_name = f"actuator_reward_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:
        raise ImportError(f"{path} cannot be loaded as a Python module")
    module = importlib.util.module_from_spec(spec)
    sys.modules[module_name] = module
    spec.loader.exec_module(module)
    return module


def _pack_problem(pack_name: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    from actuator.probes import Probe, load_pack

    pack = load_pack(pack_name)
    column = graded_field(pack)
    where = f"transform.reward: {pack_name!r} grades with its {pack.rubric.kind} rubric"
    values: set[str] = set()
    for number, row in enumerate(rows, start=1):
        if row.get(column) is None:
            return (
                f"{where} against each row's {column!r} field, and row {number} of "
                f"transform.dataset has none (its fields: {sorted(row)})"
            )
        values.add(graded(row[column]))
    try:
        for value in values:
            pack.rubric.score_one("", Probe("", "", **{column: value}))
    except ValueError as exc:
        return f"{where}, and a row's {column!r} cannot be graded: {exc}"
    return None


def _pack_reward(pack_name: str) -> Any:
    from actuator.probes import Probe, load_pack

    pack = load_pack(pack_name)
    column = graded_field(pack)

    def reward(completions: list[Any], **row: Any) -> list[float]:
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        return [
            pack.rubric.score_one(t, Probe("", "", **{column: graded(v)}))
            for t, v in zip(texts, row[column], strict=True)
        ]

    reward.__name__ = pack_name
    return reward
