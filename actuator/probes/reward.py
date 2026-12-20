"""``transform.reward``: what GRPO is rewarded by, checked before anything is spent.

The grammar is a comma-separated list of entries, each optionally followed by
``=<weight>``:

- ``<pack>``: a probe pack's deterministic rubric over each row's graded field (``check``
  for ``format_adherence``, ``answer`` for the exact-match rubrics);
- ``trl:<name>``: one of TRL's own reward functions, :data:`TRL_REWARDS`;
- ``rm:<id>@<revision>``: a reward model, a sequence classifier with one output, at its pinned
  revision (or ``rm:<directory>``, such as a reward run's ``export-native``), scoring each
  prompt and completion as TRL scores a reward model;
- ``judge:group:<model_or_spec>``: a position-debiased relative group LLM judge
  (:mod:`actuator.probes.group_judge`) grading all ``G`` rollouts of a prompt side by side
  across ``permutations >= 2`` orderings;
- ``judge:<model_or_spec>``: an LLM-as-a-judge grader (:mod:`actuator.probes.judge`) calling any
  OpenAI-compatible endpoint (local vLLM, Ollama ``judge:ollama/<model>``, or BYO API key),
  with async batched grading, structured score/rubric parsing, retries, and token accounting;
- ``env:<name>``: a built-in zero-config RL environment verifier (:mod:`actuator.probes.envs`,
  e.g. ``env:math-verify``, ``env:python-exec``, ``env:json-schema``, ``env:sql-exec``,
  ``env:format-follow``, ``env:tool-call``);
- ``verifier:<name>``: a built-in stdlib deterministic RLVR reward verifier
  (:mod:`actuator.probes.verifiers`, e.g. ``verifier:multidoc``);
- ``<path.py>:<function>``: a function in the user's own file, called as TRL calls every
  reward function: the completions and the prompts, plus each dataset column by name
  (TRL 1.14.2 ``grpo_trainer.py:193-203``; the call, ``:1679-1689,1721-1722``). The
  completions arrive in TRL's form for the prompts (``grpo_trainer.py:2296-2309``; TRL's
  documentation, ``docs/source/grpo_trainer.md:433-435``): for prompts given as text, each
  completion is the text itself; for prompts in chat turns, a list of messages, ``[{"role":
  "assistant", "content": "..."}]``, so its text is ``completion[0]["content"]``, as TRL's own
  rewards read it (``rewards/accuracy_rewards.py:67``). The held-out ``reward`` check calls the
  function the same way. A file rather than TRL's CLI's
  dotted import path (``trl/scripts/grpo.py:94-103``), so a reward needs no package; relative
  paths resolve from the working directory, as every path a recipe holds does
  (``flows.local_dataset_path``).

The weights become ``GRPOConfig.reward_weights``; with none declared, TRL weighs every
reward 1.0 (``grpo_config.py:213-215``), and an entry without one among weighted entries
takes that 1.0.

Base tier: the stdlib and :mod:`actuator.probes` (the import rule grants ``probes`` no
third-party import). :func:`spec_problem` runs in ``compile``, before anything
is spent, and reads a reward file without running it; a user's code runs only where
:func:`reward_functions` builds the rewards. A ``trl:`` or ``rm:`` entry reaches TRL through one
lazy import of the TRL adapter (:func:`actuator.adapters.trl.methods.trl_reward`,
:func:`~actuator.adapters.trl.methods.model_reward`), the way
``recipes.pipeline`` reaches the appliance. The graded-field check lives here, not in the
adapter, because from there the pre-spend caller would pull torch and TRL into ``actuator
validate``.

:func:`default_for` picks the reward from the rows' columns when the user names none.
"""

from __future__ import annotations

import ast
import importlib.util
import json
import math
import sys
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
"""The reward functions ``trl.rewards`` exports that GRPO calls as they are (TRL 1.14.2
``trl/rewards/__init__.py:21-25``; TRL's own CLI registers these three, plus one factory
called with fixed arguments, ``trl/scripts/grpo.py:82-87``). Its other exports
(``get_cosine_scaled_reward``, ``get_repetition_penalty_reward``,
``get_soft_overlong_punishment``) are factories that build a reward from arguments this
grammar cannot carry: a reward file calls one and names the result."""

_TRL_FACTORIES = (
    "get_cosine_scaled_reward",
    "get_repetition_penalty_reward",
    "get_soft_overlong_punishment",
)
"""``trl.rewards``' factories (``accuracy_rewards.py:118``, ``other_rewards.py:18,83``): each
needs arguments, so ``trl:<name>`` refuses them and points to a reward file, where the user
calls one with their own; the grammar has no argument syntax."""

_NEEDS_MATH_VERIFY = ("accuracy_reward", "reasoning_accuracy_reward")
"""Both check answers with math-verify, TRL's own optional dependency, and raise without it
(``trl/rewards/accuracy_rewards.py:64-65,280-281``; TRL's check is ``find_spec``,
``trl/import_utils.py:77-78``). Both compare each answer with the row's ``solution`` column,
a required argument (``:28-32``, ``:223-228``)."""


def spec_problem(spec: str) -> str | None:
    """Why ``transform.reward`` cannot reward a run here, or ``None``: an entry that is
    malformed, a pack that is not installed, a TRL name TRL does not export, a TRL reward
    whose math-verify is not installed, an ``rm:`` that names no model, a reward file that
    does not exist, does not parse, or does not define the function at its top level (read
    with ``ast``; nothing in it runs). ``compile`` asks this before anything is spent."""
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
            continue
        if entry.startswith("judge:"):
            try:
                parse_judge_spec(entry)
            except ValueError as exc:
                return f"transform.reward: {exc}."
            continue
        if entry.startswith("env:"):
            name = entry.removeprefix("env:").strip().lower()
            if name not in BUILTIN_ENV_NAMES:
                return (
                    f"transform.reward: unknown built-in RL environment {name!r}. "
                    f"Available environments are {', '.join(f'env:{n}' for n in BUILTIN_ENV_NAMES)}."
                )
            continue
        if entry.startswith("verifier:"):
            name = entry.removeprefix("verifier:").strip().lower()
            if not BUILTIN_VERIFIER_NAMES:
                return (
                    f"transform.reward: unknown verifier {name!r}; no built-in verifiers are "
                    f"installed here. Use an environment (env:<name>), TRL reward (trl:<name>), "
                    f"LLM judge (judge:<model>), or reward file (path/to/file.py:function)."
                )
            if name not in BUILTIN_VERIFIER_NAMES:
                return (
                    f"transform.reward: unknown built-in verifier {name!r}. "
                    f"Available verifiers are {', '.join(f'verifier:{n}' for n in BUILTIN_VERIFIER_NAMES)}."
                )
            continue
        if entry.startswith("rm:"):
            if not entry.removeprefix("rm:").strip():
                return (
                    "transform.reward: rm: is followed by no reward model. Name one as "
                    "rm:owner/repo@revision, or rm:path/to/model for one on this computer."
                )
            continue
        if entry.startswith("trl:"):
            name = entry.removeprefix("trl:")
            if name in _TRL_FACTORIES:
                return (
                    f"transform.reward: trl:{name} builds a reward from arguments you choose, "
                    f"and trl:<name> takes none. In your own .py file write "
                    f"'from trl.rewards import {name}' and 'reward = {name}(...)' with your "
                    f"arguments, then name it as path/to/file.py:reward."
                )
            if name not in TRL_REWARDS:
                return (
                    f"transform.reward: TRL has no reward function {name!r}. Its reward "
                    f"functions are {', '.join(f'trl:{n}' for n in TRL_REWARDS)}."
                )
            if name in _NEEDS_MATH_VERIFY and importlib.util.find_spec("math_verify") is None:
                from actuator.errors import install_command

                return (
                    f"transform.reward: trl:{name} checks answers with math-verify, which "
                    f"is not installed here. Install it with {install_command('trl')}, "
                    f"or reward with a probe pack."
                )
            continue
        found = _file_entry(entry)
        if found is not None:
            problem = _file_problem(*found)
            if problem is not None:
                return problem
            continue
        if entry not in PACK_NAMES:
            verifier_hint = (
                "a built-in verifier (verifier:<name>), " if BUILTIN_VERIFIER_NAMES else ""
            )
            return (
                f"transform.reward: {entry!r} is not an installed probe pack "
                f"({', '.join(PACK_NAMES)}), a built-in environment (env:<name>), "
                f"{verifier_hint}an LLM judge (judge:<model>), "
                f"a TRL reward (trl:<name>), or a function in a reward file "
                f"(path/to/file.py:function). Name one of those."
            )
    return None


def reward_problem(spec: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """Why a reward in ``spec`` cannot grade these rows, or ``None``.

    A pack's graded field is the one ``Rubric.score_one`` reads off a probe: ``check`` for
    ``format_adherence``, ``answer`` for the exact-match rubrics. A row without it, or a value
    the rubric cannot grade (an unknown check), is a problem; so is a row without the
    ``solution`` that ``trl:accuracy_reward`` and ``trl:reasoning_accuracy_reward`` compare
    with (:data:`_NEEDS_MATH_VERIFY`); so is whatever a built-in environment's ``rows_problem``
    finds (``env:python-exec``: a row without tests, a test in a form it cannot check, a
    computer where its code cannot be limited). Unchecked, the first reward call raises mid-run,
    or in the reference measurement (exit 3). ``flows.refuse_before_spending`` asks this of a
    local dataset's rows before any model work (and, for :func:`row_checking_environments`, of a
    split's other files and a Hub dataset's rows too); :func:`reward_functions` asks it of the
    loaded rows, which is where a Hub dataset's are first seen. ``rows`` is a list or a
    dataset, read once per entry. A file entry reads whatever columns its function names and
    is not checked here; a reward model reads the prompt and completion only.
    """
    for entry, _weight in _entries(spec):
        if entry.startswith("trl:"):
            problem = _solution_problem(entry, rows)
        elif entry.startswith("verifier:"):
            problem = _verifier_problem(entry, rows)
        elif entry.startswith("env:"):
            problem = _environment_problem(entry, rows)
        elif (
            entry.startswith(("rm:", "judge:group:", "judge:"))
            or _file_entry(entry) is not None
        ):
            continue
        else:
            problem = _pack_problem(entry, rows)
        if problem is not None:
            return problem
    return None


def _verifier_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """Pre-flight validate grading metadata/answer columns required by a built-in verifier."""
    name = entry.removeprefix("verifier:").strip().lower()
    if name == "multidoc":
        try:
            from actuator.probes.verifiers.multidoc import (
                validate_multidoc_metadata as validate_meta,
            )
        except ImportError:
            return f"transform.reward: built-in verifier {entry!r} is not installed here"
    elif name in ("long_context_rlvr", "long_context"):
        try:
            from actuator.probes.verifiers.long_context_rlvr import (
                validate_long_context_metadata as validate_meta,
            )
        except ImportError:
            return f"transform.reward: built-in verifier {entry!r} is not installed here"
    else:
        return None

    for number, row in enumerate(rows, start=1):
        meta = row.get("metadata")
        if meta is None:
            meta = row.get("metadata_json")
        if meta is not None:
            if name in ("long_context_rlvr", "long_context") and "answerable" in row:
                problem = validate_meta(meta, answerable=row.get("answerable"))
            else:
                problem = validate_meta(meta)
            if problem is not None:
                return (
                    f"transform.reward: {entry} cannot grade row {number} of transform.dataset: "
                    f"{problem}"
                )
            continue
        ans = row.get("answer")
        sol = row.get("solution")
        if ans is None and sol is None:
            return (
                f"transform.reward: {entry} grades each completion against a 'metadata', "
                f"'metadata_json', 'answer', or 'solution' column, and row {number} of "
                f"transform.dataset has none (its fields: {sorted(row)})"
            )
        has_ans = ans is not None and bool(str(ans).strip())
        has_sol = sol is not None and bool(str(sol).strip())
        if not has_ans and not has_sol:
            return (
                f"transform.reward: {entry} requires a non-empty answer/solution on row {number} "
                f"of transform.dataset"
            )
    return None


def _environment_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """What a built-in environment's ``rows_problem`` finds in ``rows`` (``None`` for one that
    declares no such check)."""
    from actuator.probes.envs import load_environment

    check = getattr(load_environment(entry), "rows_problem", None)
    return None if check is None else check(rows)


def row_checking_environments(spec: str) -> list[str]:
    """The built-in environments in ``spec`` (a reward spec or one ``env:`` name) that check
    every row before a run (``rows_problem``: ``env:python-exec``), in order."""
    from actuator.probes.envs import load_environment

    return [
        entry
        for entry, _weight in _entries(spec)
        if entry.startswith("env:") and hasattr(load_environment(entry), "rows_problem")
    ]


def _solution_problem(entry: str, rows: Iterable[Mapping[str, Any]]) -> str | None:
    """A ``trl:`` reward that compares with ``solution``, on rows without one."""
    if entry.removeprefix("trl:") not in _NEEDS_MATH_VERIFY:
        return None
    for number, row in enumerate(rows, start=1):
        if row.get("solution") is None:
            return (
                f"transform.reward: {entry} compares each answer with the row's 'solution' "
                f"column, and row {number} of transform.dataset has none (its fields: "
                f"{sorted(row)}). Give the column that holds each prompt's correct answer as "
                f"'solution', for example actuator train --columns "
                f"YOUR_PROMPT_COLUMN=prompt,YOUR_ANSWER_COLUMN=solution (a mapping reads exactly "
                f"the columns it names, so name the prompt's too), or reward with a reward file "
                f"that reads the column you have (path/to/file.py:function)"
            )
    return None


def reward_functions(
    spec: str, dataset: Any, *, training: bool = False
) -> tuple[list[Any], list[float] | None]:
    """GRPO's reward functions for ``spec``, in order, and their weights (``None`` when no
    entry declares one: TRL's default, 1.0 each).

    A pack's rubric is refused by name (exit 2) when it cannot grade ``dataset``'s rows
    (:func:`reward_problem`). A reward file is run here, as the ``importlib`` documentation's
    "importing a source file directly" recipe runs one, once however many entries name it.
    Called by the GRPO builder (``training``: its trainer calls them every step, so a reward
    model stays on the device) and by the held-out reward score, after whose call a reward
    model gives the device back (:func:`~actuator.adapters.trl.methods.model_reward`).
    """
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
            continue
        if entry.startswith("judge:"):
            from actuator.probes.judge import judge_reward

            funcs.append(judge_reward(entry))
            continue
        if entry.startswith("env:"):
            from actuator.probes.envs import load_environment

            funcs.append(load_environment(entry).reward_func())
            continue
        if entry.startswith("verifier:"):
            try:
                from actuator.probes.verifiers import load_verifier
            except ImportError as exc:
                raise FlowError(
                    f"transform.reward: built-in verifier {entry!r} is not installed here."
                ) from exc

            funcs.append(load_verifier(entry))
            continue
        if entry.startswith("trl:"):
            from actuator.adapters.trl.methods import trl_reward

            funcs.append(trl_reward(entry.removeprefix("trl:")))
            continue
        if entry.startswith("rm:"):
            from actuator.adapters.trl.methods import model_reward

            funcs.append(model_reward(entry.removeprefix("rm:").strip(), training=training))
            continue
        found = _file_entry(entry)
        if found is None:
            funcs.append(_pack_reward(entry))
            continue
        path, name = found[0].resolve(), found[1]
        if path not in modules:
            modules[path] = _run_file(path)
        funcs.append(getattr(modules[path], name))
    declared = [weight for _entry, weight in entries]
    if all(weight is None for weight in declared):
        return funcs, None
    return funcs, [1.0 if weight is None else weight for weight in declared]


_LAST_NUMBER_PACK = "gsm8k-mini"
"""The installed pack whose rubric compares a completion's last number with the row's ``answer``
(``final_number_exact_match``, ``probes/rubrics.py``; ``packs/gsm8k-mini/pack.json``)."""


def default_for(columns: Iterable[str]) -> tuple[str, str] | None:
    """The reward for prompt rows whose recipe names none, from their columns, and why in a
    plain sentence for the receipt; ``None`` when the columns call for no default (no
    ``prompt``, or nothing to check an answer against).

    ``solution`` (the column TRL's accuracy rewards compare with, TRL 1.14.2
    ``trl/rewards/accuracy_rewards.py:26-31``) gets ``trl:accuracy_reward``, which checks the
    answer with math-verify; else ``answer`` gets the last-number rubric
    (:data:`_LAST_NUMBER_PACK`). ``actuator train`` asks it when the user names no
    ``--reward``."""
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
    """A row's graded field as the rubric reads it: text, or a JSON list written as JSON."""
    return value if isinstance(value, str) else json.dumps(value)


def _entries(spec: str) -> list[tuple[str, float | None]]:
    """``spec``'s ``(entry, weight)`` pairs; a ``ValueError`` names a malformed one."""
    import urllib.parse

    out: list[tuple[str, float | None]] = []
    for item in spec.split(","):
        stripped = item.strip()
        if not stripped:
            raise ValueError(
                f"{spec!r} has an empty entry; name each reward once, separated by commas, "
                f"for example gsm8k-mini,trl:think_format_reward=0.5"
            )
        # Entries with a query string (e.g. judge:group:model?permutations=2 or
        # judge:model?mode=binary&weight=0.5) keep query '=' pairs intact; optional `weight=`
        # in the query acts as the reward weight.
        if stripped.startswith(("judge:group:", "judge:")) and "?" in stripped:
            target, query = stripped.split("?", 1)
            pairs = urllib.parse.parse_qsl(query, keep_blank_values=False)
            weight: float | None = None
            kept: list[tuple[str, str]] = []
            for qk, qv in pairs:
                if qk.strip() == "weight":
                    try:
                        weight = float(qv)
                    except ValueError:
                        weight = math.nan
                    if not math.isfinite(weight):
                        raise ValueError(
                            f"the weight in {stripped!r} is not a number; write it as weight=0.5"
                        )
                else:
                    kept.append((qk, qv))
            entry = f"{target}?{urllib.parse.urlencode(kept)}" if kept else target
            out.append((entry, weight))
            continue

        head, equals, tail = item.rpartition("=")
        entry = (head if equals else item).strip()
        if not entry:
            raise ValueError(
                f"{spec!r} has an empty entry; name each reward once, separated by commas, "
                f"for example gsm8k-mini,trl:think_format_reward=0.5"
            )
        weight = None
        if equals:
            try:
                weight = float(tail)
            except ValueError:
                weight = math.nan
            if not math.isfinite(weight):
                raise ValueError(
                    f"the weight in {item.strip()!r} is not a number; write it as {entry}=0.5"
                )
        out.append((entry, weight))
    return out


def _file_entry(entry: str) -> tuple[Path, str] | None:
    """``(file, function)`` for a ``<path.py>:<function>`` entry, else ``None``."""
    path, colon, name = entry.rpartition(":")
    if colon and name and path.endswith(".py"):
        return Path(path).expanduser(), name
    return None


def _file_problem(path: Path, name: str, key: str = "transform.reward") -> str | None:
    """Why ``path`` cannot supply the function ``name`` that the recipe's ``key`` names (a
    reward; a tool or environment, :mod:`actuator.adapters.trl.environments`), read without
    running it."""
    if not path.is_file():
        return (
            f"{key}: the file {str(path)!r} does not exist (it resolves to "
            f"{path.resolve()}; relative paths resolve from the directory actuator runs in). "
            f"Name a .py file and the function in it: path/to/file.py:function."
        )
    try:
        tree = ast.parse(path.read_text(encoding="utf-8"), filename=str(path))
    except (OSError, SyntaxError, ValueError) as exc:
        return f"{key}: {path} cannot be read as Python ({exc}). Fix the file."
    defined: set[str] = set()
    for node in tree.body:  # top-level bindings only: a def, or a name assigned a reward
        if isinstance(node, ast.FunctionDef | ast.AsyncFunctionDef):
            defined.add(node.name)
        elif isinstance(node, ast.Assign):
            defined.update(t.id for t in node.targets if isinstance(t, ast.Name))
        elif isinstance(node, ast.AnnAssign) and isinstance(node.target, ast.Name):
            defined.add(node.target.id)
    if name not in defined:
        return (
            f"{key}: {path} defines no {name!r} at its top level (it defines "
            f"{sorted(defined)}). Name a function the file defines: {path}:<function>."
        )
    return None


def _run_file(path: Path) -> Any:
    """The user's reward file as a module, by the ``importlib`` documentation's recipe for
    importing a source file directly; registered under a prefixed name, so a file called
    ``math.py`` does not replace the standard library's."""
    module_name = f"actuator_reward_{path.stem}"
    spec = importlib.util.spec_from_file_location(module_name, path)
    if spec is None or spec.loader is None:  # a .py path always has a source loader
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
    values = set()
    for number, row in enumerate(rows, start=1):
        if row.get(column) is None:
            return (
                f"{where} against each row's {column!r} field, and row {number} of "
                f"transform.dataset has none (its fields: {sorted(row)})"
            )
        values.add(graded(row[column]))
    try:  # the rubric's own check, once per distinct value
        for value in values:
            pack.rubric.score_one("", Probe("", "", **{column: value}))
    except ValueError as exc:
        return f"{where}, and a row's {column!r} cannot be graded: {exc}"
    return None


def _pack_reward(pack_name: str) -> Any:
    """A GRPO reward function: the pack's rubric over each row's graded field."""
    from actuator.probes import Probe, load_pack

    pack = load_pack(pack_name)
    column = graded_field(pack)

    def reward(completions: list[Any], **row: Any) -> list[float]:
        # TRL passes conversational completions as message lists, standard ones as text.
        texts = [c if isinstance(c, str) else c[-1]["content"] for c in completions]
        return [
            pack.rubric.score_one(text, Probe("", "", **{column: graded(value)}))
            for text, value in zip(texts, row[column], strict=True)
        ]

    reward.__name__ = pack_name  # TRL logs each reward under its function's name
    return reward
