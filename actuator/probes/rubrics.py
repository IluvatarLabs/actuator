"""Composable reward combinators (staged, gated, weighted) and multi-criteria ``RubricJudge``."""

from __future__ import annotations

import inspect
import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.probes import judge as _judge
from actuator.probes.envs.base import completion_text, strip_think_block
from actuator.probes.judge import first_present, unit_score, yes_or_no

RewardCallable = Callable[..., Sequence[float | None]]
_BLOCKER_PASSES = 0.5


def _call_reward_fn(
    fn: RewardCallable,
    completions: Sequence[Any],
    prompts: Sequence[Any] | None,
    columns: Mapping[str, Any],
    rows: Sequence[int] | None = None,
) -> list[float]:
    total = len(completions)
    chosen = range(total) if rows is None else rows
    if not chosen:
        return []

    def pick(vals: Any) -> Any:
        is_seq = isinstance(vals, Sequence) and not isinstance(vals, (str, bytes, bytearray))
        return [vals[i] for i in chosen] if is_seq and len(vals) == total else vals

    takes = inspect.signature(fn).parameters
    var_kw = any(p.kind is p.VAR_KEYWORD for p in takes.values())
    all_cols = {**columns, "prompts": [""] * total if prompts is None else prompts}
    given = {k: pick(v) for k, v in all_cols.items() if var_kw or k in takes}
    by_name = "completions" in takes or all(p.kind is p.VAR_KEYWORD for p in takes.values())
    asked = pick(completions)
    scores = [
        math.nan if s is None else float(s)
        for s in (fn(completions=asked, **given) if by_name else fn(asked, **given))
    ]
    if len(scores) != len(chosen):
        raise ValueError(f"reward callable returned {len(scores)} scores for {len(chosen)}")
    return scores


def _finite(val: float, name: str, *, unit: bool = False) -> float:
    val = float(val)
    if not math.isfinite(val) or (unit and not 0.0 <= val <= 1.0):
        raise ValueError(f"{name} must be {'in [0.0, 1.0]' if unit else 'finite'}")
    return val


@dataclass(frozen=True)
class RewardStage:
    func: RewardCallable
    name: str = ""
    fail_threshold: float = 0.0


class SequentialReward:
    __name__ = "sequential_reward"

    def __init__(self, stages: Sequence[RewardStage]) -> None:
        if not stages:
            raise ValueError("SequentialReward requires at least one stage")
        self.stages = tuple(stages)

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        final = [0.0] * len(completions)
        active = list(range(len(completions)))
        for stage in self.stages:
            passing = []
            for row, score in zip(
                active, _call_reward_fn(stage.func, completions, prompts, columns, active)
            ):
                ok = math.isfinite(score) and score > stage.fail_threshold
                final[row] = score if ok or math.isnan(score) else 0.0
                if ok:
                    passing.append(row)
            active = passing
        return final


class GateReward:
    __name__ = "gate_reward"

    def __init__(
        self,
        primary: RewardCallable,
        secondary: RewardCallable,
        *,
        threshold: float = 0.5,
        mode: Literal["veto", "multiply", "bonus"] = "veto",
        veto_threshold: float = 0.0,
        bonus_weight: float = 0.1,
    ) -> None:
        if mode not in ("veto", "multiply", "bonus"):
            raise ValueError(f"GateReward mode must be veto/multiply/bonus, got {mode!r}")
        self.primary = primary
        self.secondary = secondary
        self.mode = mode
        self.threshold = _finite(threshold, "threshold")
        self.veto_threshold = _finite(veto_threshold, "veto_threshold", unit=True)
        self.bonus_weight = _finite(bonus_weight, "bonus_weight")

    def _combine(self, first: float, second: float) -> float:
        capped = max(0.0, min(1.0, second))
        if self.mode == "multiply":
            return first * second
        if self.mode == "bonus":
            return first if math.isnan(second) else first + self.bonus_weight * capped
        return (
            0.0
            if (not second > 0.0 or second < self.veto_threshold)
            else min(first, first * capped)
        )

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        scores = _call_reward_fn(self.primary, completions, prompts, columns)
        passing = [i for i, s in enumerate(scores) if math.isfinite(s) and s >= self.threshold]
        second = _call_reward_fn(self.secondary, completions, prompts, columns, passing)
        combined = {row: self._combine(scores[row], s) for row, s in zip(passing, second)}
        return [
            combined.get(
                row, s if math.isnan(s) or (self.mode == "bonus" and math.isfinite(s)) else 0.0
            )
            for row, s in enumerate(scores)
        ]


class WeightedSumReward:
    __name__ = "weighted_sum_reward"

    def __init__(
        self, components: Sequence[tuple[RewardCallable, float]], *, normalize_weights: bool = False
    ) -> None:
        if not components:
            raise ValueError("WeightedSumReward requires at least one (callable, weight) component")
        self.components = [(fn, _finite(w, "component weight")) for fn, w in components]
        self.normalize_weights = normalize_weights

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        weights = [w for _, w in self.components]
        scored = [_call_reward_fn(fn, completions, prompts, columns) for fn, _ in self.components]
        out = []
        for row in zip(*scored, strict=True):
            known = [(s, w) for s, w in zip(row, weights) if not math.isnan(s)]
            total = sum(s * w for s, w in known) if known else math.nan
            used = sum(w for _, w in known)
            out.append(total / used if self.normalize_weights and used else total)
        return out


@dataclass(frozen=True)
class RubricCriterion:
    name: str
    description: str
    weight: float = 1.0
    blocker: bool = False

    def __post_init__(self) -> None:
        if not self.name.strip() or not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(f"invalid RubricCriterion ({self.name!r}, weight={self.weight!r})")


@dataclass(frozen=True)
class RubricSpec:
    criteria: tuple[RubricCriterion, ...]
    mode: Literal["veto", "score"] = "veto"
    name: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.criteria or self.mode not in ("veto", "score"):
            raise ValueError(
                f"invalid RubricSpec (criteria={len(self.criteria)}, mode={self.mode!r})"
            )
        keys = [c.name.strip().lower() for c in self.criteria]
        if len(set(keys)) != len(keys):
            raise ValueError("duplicate criterion name in RubricSpec")


def read_rubric_file(source: str | Path) -> Any:
    import yaml

    path = Path(source).expanduser()
    if not path.is_file():
        raise FileNotFoundError(f"rubric spec file not found: {path}")
    text = path.read_text(encoding="utf-8")
    try:
        return json.loads(text)
    except ValueError as exc:
        not_json = exc
    try:
        return yaml.safe_load(text)
    except yaml.YAMLError as exc:
        kind, why = ("JSON", not_json) if path.suffix.lower() == ".json" else ("YAML", exc)
        raise ActuatorRefusal(f"{path} is not valid {kind}: {why}") from exc


def load_rubric_spec(source: str | Path | Mapping[str, Any]) -> RubricSpec:
    data = source if isinstance(source, Mapping) else read_rubric_file(source)
    rows = data.get("criteria") if isinstance(data, Mapping) else None
    if not isinstance(rows, (list, tuple)) or not rows:
        raise ValueError("rubric spec must be a mapping with a non-empty 'criteria' list")
    criteria = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"rubric criterion {idx} must be a mapping")
        name = str(row.get("name") or row.get("id") or "").strip()
        if not name:
            raise ValueError(f"rubric criterion {idx} is missing 'name'")
        about = str(
            row.get("description") or row.get("criterion") or row.get("prompt") or name
        ).strip()
        criteria.append(
            RubricCriterion(
                name, about, float(row.get("weight", 1.0)), bool(row.get("blocker", False))
            )
        )
    mode = str(data.get("mode") or data.get("rubric_mode") or "veto").strip().lower()
    return RubricSpec(
        tuple(criteria), mode, str(data.get("name") or ""), str(data.get("description") or "")
    )


def _parse_first(vals: Sequence[Any], fn: Callable[[Any], Any]) -> Any:
    for raw in vals:
        if raw is None:
            continue
        parsed = fn("yes" if str(raw).strip(" .,:;!\"'").lower() == "ok" else raw)
        if parsed is not None:
            return parsed
    return None


def _criterion_grade(entry: Any) -> tuple[bool, float] | None:
    said = (
        [entry.get(k) for k in ("pass", "passed", "verdict", "ok")]
        if isinstance(entry, Mapping)
        else [entry]
    )
    given = (
        [entry.get(k) for k in ("score", "rating", "value")]
        if isinstance(entry, Mapping)
        else [entry]
    )
    passed = _parse_first(said, yes_or_no)
    score = _parse_first(given, lambda v: unit_score(v, clamp=True))
    if score is None:
        return None if passed is None else (passed, float(passed))
    return (score >= _BLOCKER_PASSES if passed is None else passed), score


class RubricJudge:
    def __init__(self, spec: RubricSpec, *, model: str) -> None:
        self.spec = spec
        self.judge = _judge.LLMJudge.from_spec(model)

    def _read(self, text: str) -> dict[str, tuple[bool, float]] | None:
        doc = _judge.extract_json_object(strip_think_block(text)) or {}
        rows = doc.get("criteria", doc)
        if isinstance(rows, list):
            rows = {first_present(r, "name", "id"): r for r in rows if isinstance(r, Mapping)}
        said = {
            str(n).strip().lower(): e
            for n, e in (rows if isinstance(rows, Mapping) else doc).items()
        }
        graded = {
            c.name: _criterion_grade(said.get(c.name.strip().lower())) for c in self.spec.criteria
        }
        return {n: g for n, g in graded.items() if g is not None} or None

    def _total(self, graded: Mapping[str, tuple[bool, float]]) -> float:
        for c in self.spec.criteria:
            passed, score = graded.get(c.name, (False, 0.0))
            if c.blocker and not (passed and score >= _BLOCKER_PASSES):
                return 0.0
        known = [c for c in self.spec.criteria if c.name in graded]
        known = [c for c in known if not c.blocker] or known
        if not known:
            return 0.0 if self.spec.mode == "veto" else math.nan
        weights = [c.weight for c in known] if any(c.weight for c in known) else [1.0] * len(known)
        return sum(graded[c.name][1] * w for c, w in zip(known, weights)) / sum(weights)

    def score(self, prompt: Any, completion: Any, reference: Any = None) -> float:
        lines = [
            f"- {c.name} [{'BLOCKER (must pass)' if c.blocker else f'weight={c.weight:g}'}]: {c.description}"
            for c in self.spec.criteria
        ]
        shape = {
            "criteria": {
                c.name: {"pass": True, "score": 1.0, "reason": "<brief justification>"}
                for c in self.spec.criteria
            }
        }
        asked = _judge.grading_prompt(
            "rubric",
            prompt,
            reference,
            None,
            criteria="\n".join(lines),
            completion=completion_text(completion),
            shape=json.dumps(shape, indent=2),
        )
        return self._total(
            self.judge.ask(
                asked, self._read, max_tokens=max(512, self.judge.config.max_tokens)
            ).value
            or {}
        )

    def as_reward_func(self) -> _judge.Reward:
        def reward(
            completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
        ) -> list[float]:
            rows = _judge.reward_columns(completions, prompts, columns)
            return self.judge.map(
                lambda row: self.score(*row), [(p, c, r) for (p, r, _), c in zip(rows, completions)]
            )

        return _judge.name_reward(
            reward, "rubric", self.spec.name or "rubric", rubric_judge=self, spec=self.spec
        )
