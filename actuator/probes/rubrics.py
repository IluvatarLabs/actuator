"""Deterministic rubrics, TRL reward combinators (incl. fail-closed veto), and multi-criteria RubricJudge."""

from __future__ import annotations

import concurrent.futures
import inspect
import json
import math
import re
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.eval.sanity import REFUSAL_MARKERS
from actuator.probes.envs.base import completion_text, extract_fenced_block, strip_think_block

__all__ = [
    "CHECKS",
    "REFUSAL_MARKERS",
    "CriterionScore",
    "GateReward",
    "RewardStage",
    "RubricCriterion",
    "RubricJudge",
    "RubricScoreResult",
    "RubricSpec",
    "SequentialReward",
    "WeightedSumReward",
    "final_number_exact_match",
    "format_adherence",
    "load_rubric_spec",
    "normalise_number",
    "refused",
]

_NUMBER = re.compile(r"-?\d[\d,]*(?:\.\d+)?")
_BEFORE_FINAL_ANSWER = re.compile(r"(?s).*#### ")
CHECKS = ("json_object", "json_array", "bare_number", "yes_no", "single_line")
RewardCallable = Callable[..., Sequence[float | None]]


def normalise_number(text: str) -> str:
    """Strip thousands separators and trailing period without float round-tripping."""
    return text.replace(",", "").rstrip(".").strip()


def final_number_exact_match(completion: str, answer: str) -> float:
    """1.0 if the last number in ``completion`` matches ``answer`` (after any ``#### ``)."""
    matches = _NUMBER.findall(completion or "")
    if not matches:
        return 0.0
    return (
        1.0
        if normalise_number(matches[-1]) == normalise_number(_BEFORE_FINAL_ANSWER.sub("", answer))
        else 0.0
    )


def _json_or_none(text: str) -> object | None:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return None


def format_adherence(completion: str, check: str) -> float:
    """1.0 if ``completion`` matches the declared format check in :data:`CHECKS`."""
    if check not in CHECKS:
        raise ValueError(f"unknown format check {check!r}; shipped checks are {list(CHECKS)}")
    text = (completion or "").strip()
    if not text:
        return 0.0
    if check == "json_object":
        return 1.0 if isinstance(_json_or_none(text), dict) else 0.0
    if check == "json_array":
        return 1.0 if isinstance(_json_or_none(text), list) else 0.0
    if check == "bare_number":
        return 1.0 if re.fullmatch(r"-?\d+(?:\.\d+)?", text) else 0.0
    if check == "yes_no":
        return 1.0 if text.lower().rstrip(".") in ("yes", "no") else 0.0
    return 1.0 if "\n" not in text else 0.0


def refused(completion: str) -> float:
    """1.0 if ``completion`` contains any marker in :data:`REFUSAL_MARKERS`, else 0.0."""
    text = (completion or "").lower().replace("\u2019", "'")
    return 1.0 if any(marker in text for marker in REFUSAL_MARKERS) else 0.0


def _clamp_unit(value: float) -> float:
    return 0.0 if value <= 0.0 else (1.0 if value >= 1.0 else float(value))


def _slice_columns(
    columns: Mapping[str, Any], indices: Sequence[int], batch_size: int
) -> dict[str, Any]:
    return {
        k: (
            [v[i] for i in indices]
            if isinstance(v, Sequence)
            and not isinstance(v, (str, bytes, bytearray))
            and len(v) == batch_size
            else v
        )
        for k, v in columns.items()
    }


def _call_reward_fn(
    fn: RewardCallable,
    completions: Sequence[Any],
    prompts: Sequence[Any] | None,
    columns: Mapping[str, Any],
) -> list[float]:
    n_items = len(completions)
    if n_items == 0:
        return []
    params = list(inspect.signature(fn).parameters.values())
    has_var_kw = any(p.kind is inspect.Parameter.VAR_KEYWORD for p in params)
    has_var_pos = any(p.kind is inspect.Parameter.VAR_POSITIONAL for p in params)
    param_names = {p.name for p in params}
    pos_params = [
        p
        for p in params
        if p.kind in (inspect.Parameter.POSITIONAL_ONLY, inspect.Parameter.POSITIONAL_OR_KEYWORD)
    ]

    kwargs: dict[str, Any] = {k: v for k, v in columns.items() if has_var_kw or k in param_names}
    if "prompts" in param_names or has_var_kw:
        kwargs["prompts"] = list(prompts) if prompts is not None else [""] * n_items
    if "completions" in param_names or not (pos_params or has_var_pos):
        raw_scores = fn(completions=list(completions), **kwargs)
    else:
        raw_scores = fn(list(completions), **kwargs)

    scores_list = list(raw_scores)
    if len(scores_list) != n_items:
        raise ValueError(
            (
                f"reward callable {getattr(fn, '__name__', type(fn).__name__)!r} returned "
                f"{len(scores_list)} scores for {n_items} completions"
            )
        )
    return [math.nan if item is None else float(item) for item in scores_list]


@dataclass(frozen=True)
class RewardStage:
    """One stage inside a :class:`SequentialReward` fail-fast pipeline."""

    func: RewardCallable
    name: str = ""
    fail_threshold: float | None = None

    def stage_name(self) -> str:
        return self.name or getattr(self.func, "__name__", type(self.func).__name__)


class SequentialReward:
    """Fail-fast sequential reward pipeline preserving ``NaN`` honesty."""

    def __init__(
        self,
        stages: Sequence[RewardStage | RewardCallable],
        *,
        fail_threshold: float = 0.0,
        name: str = "sequential_reward",
    ) -> None:
        if not stages:
            raise ValueError("SequentialReward requires at least one stage")
        if not math.isfinite(fail_threshold):
            raise ValueError("fail_threshold must be finite")
        resolved: list[RewardStage] = []
        for entry in stages:
            if isinstance(entry, RewardStage):
                resolved.append(entry)
            elif callable(entry):
                resolved.append(RewardStage(func=entry))
            else:
                raise TypeError(
                    f"stage must be a RewardStage or callable, got {type(entry).__name__}"
                )
        self.stages = tuple(resolved)
        self.fail_threshold = float(fail_threshold)
        self.__name__ = name

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        n_items = len(completions)
        if n_items == 0:
            return []
        final_scores = [0.0] * n_items
        active = list(range(n_items))
        for stage in self.stages:
            if not active:
                break
            threshold = (
                self.fail_threshold if stage.fail_threshold is None else float(stage.fail_threshold)
            )
            sub_prompts = [prompts[i] for i in active] if prompts is not None else None
            stage_scores = _call_reward_fn(
                stage.func,
                [completions[i] for i in active],
                sub_prompts,
                _slice_columns(columns, active, n_items),
            )
            next_active: list[int] = []
            for orig_idx, score in zip(active, stage_scores, strict=True):
                if math.isnan(score):
                    final_scores[orig_idx] = math.nan
                elif not math.isfinite(score) or score <= threshold:
                    final_scores[orig_idx] = 0.0
                else:
                    final_scores[orig_idx] = float(score)
                    next_active.append(orig_idx)
            active = next_active
        return final_scores


class GateReward:
    """Two-stage gated reward combinator with fail-closed deny-only ``mode="veto"``."""

    def __init__(
        self,
        primary: RewardCallable,
        secondary: RewardCallable,
        *,
        threshold: float = 0.5,
        mode: Literal["veto", "multiply", "bonus"] = "veto",
        veto_threshold: float = 0.0,
        bonus_weight: float = 0.1,
        name: str = "gate_reward",
    ) -> None:
        if mode not in ("veto", "multiply", "bonus"):
            raise ValueError(
                f"GateReward mode must be 'veto', 'multiply', or 'bonus', got {mode!r}"
            )
        if not math.isfinite(threshold):
            raise ValueError("threshold must be finite")
        if not math.isfinite(veto_threshold) or veto_threshold < 0.0 or veto_threshold > 1.0:
            raise ValueError("veto_threshold must be in [0.0, 1.0]")
        if not math.isfinite(bonus_weight):
            raise ValueError("bonus_weight must be finite")
        self.primary = primary
        self.secondary = secondary
        self.threshold = float(threshold)
        self.mode: Literal["veto", "multiply", "bonus"] = mode
        self.veto_threshold = float(veto_threshold)
        self.bonus_weight = float(bonus_weight)
        self.__name__ = name

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        n_items = len(completions)
        if n_items == 0:
            return []
        primary_scores = _call_reward_fn(self.primary, completions, prompts, columns)
        out = [0.0] * n_items
        passing = []
        for idx, p_score in enumerate(primary_scores):
            if math.isnan(p_score):
                out[idx] = math.nan
            elif not math.isfinite(p_score) or p_score < self.threshold:
                out[idx] = (
                    float(p_score) if (self.mode == "bonus" and math.isfinite(p_score)) else 0.0
                )
            else:
                passing.append(idx)
        if not passing:
            return out

        sub_prompts = [prompts[i] for i in passing] if prompts is not None else None
        secondary_scores = _call_reward_fn(
            self.secondary,
            [completions[i] for i in passing],
            sub_prompts,
            _slice_columns(columns, passing, n_items),
        )
        for orig_idx, s_score in zip(passing, secondary_scores, strict=True):
            p_score = primary_scores[orig_idx]
            if self.mode == "veto":
                if (
                    math.isnan(s_score)
                    or s_score <= 0.0
                    or (self.veto_threshold > 0.0 and s_score < self.veto_threshold)
                ):
                    out[orig_idx] = 0.0
                else:
                    out[orig_idx] = min(p_score, p_score * _clamp_unit(s_score))
            elif self.mode == "multiply":
                out[orig_idx] = math.nan if math.isnan(s_score) else float(p_score * s_score)
            else:
                out[orig_idx] = (
                    float(p_score)
                    if math.isnan(s_score)
                    else float(p_score + self.bonus_weight * _clamp_unit(s_score))
                )
        return out


class WeightedSumReward:
    """Weighted linear combination of TRL reward callables preserving ``NaN`` honesty."""

    def __init__(
        self,
        components: Sequence[tuple[RewardCallable, float]],
        *,
        normalize_weights: bool = False,
        name: str = "weighted_sum_reward",
    ) -> None:
        if not components:
            raise ValueError("WeightedSumReward requires at least one (callable, weight) component")
        parsed: list[tuple[RewardCallable, float]] = []
        for fn, weight in components:
            if not callable(fn):
                raise TypeError(f"component reward must be callable, got {type(fn).__name__}")
            w = float(weight)
            if not math.isfinite(w):
                raise ValueError(f"component weight must be finite, got {weight!r}")
            parsed.append((fn, w))
        self.components = tuple(parsed)
        self.normalize_weights = bool(normalize_weights)
        self.__name__ = name

    def __call__(
        self, completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
    ) -> list[float]:
        n_items = len(completions)
        if not n_items:
            return []
        per_component = [
            (_call_reward_fn(fn, completions, prompts, columns), w) for fn, w in self.components
        ]
        out: list[float] = []
        for idx in range(n_items):
            vals = [(scores[idx], w) for scores, w in per_component if not math.isnan(scores[idx])]
            if not vals:
                out.append(math.nan)
            else:
                total = sum(v * w for v, w in vals)
                wsum = sum(w for _, w in vals)
                out.append(total / wsum if self.normalize_weights and wsum != 0.0 else total)
        return out


@dataclass(frozen=True)
class RubricCriterion:
    """One named grading criterion in a :class:`RubricSpec`."""

    name: str
    description: str
    weight: float = 1.0
    blocker: bool = False

    def __post_init__(self) -> None:
        if not self.name or not self.name.strip():
            raise ValueError("RubricCriterion.name must be non-empty")
        if not math.isfinite(self.weight) or self.weight < 0.0:
            raise ValueError(
                f"RubricCriterion.weight must be finite and >= 0.0, got {self.weight!r}"
            )

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "weight": float(self.weight),
            "blocker": bool(self.blocker),
        }


@dataclass(frozen=True)
class RubricSpec:
    """Declarative multi-criteria rubric specification."""

    criteria: tuple[RubricCriterion, ...]
    mode: Literal["veto", "score"] = "veto"
    name: str = ""
    description: str = ""

    def __post_init__(self) -> None:
        if not self.criteria:
            raise ValueError("RubricSpec requires at least one RubricCriterion")
        if self.mode not in ("veto", "score"):
            raise ValueError(f"RubricSpec.mode must be 'veto' or 'score', got {self.mode!r}")
        seen: set[str] = set()
        for c in self.criteria:
            key = c.name.strip().lower()
            if key in seen:
                raise ValueError(f"duplicate criterion name in RubricSpec: {c.name!r}")
            seen.add(key)

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "description": self.description,
            "mode": self.mode,
            "criteria": [c.to_dict() for c in self.criteria],
        }


def load_rubric_spec(path_or_dict: str | Path | Mapping[str, Any]) -> RubricSpec:
    """Load a :class:`RubricSpec` from a mapping, JSON file, or YAML file."""
    data: Any
    if isinstance(path_or_dict, Mapping):
        data = dict(path_or_dict)
    elif isinstance(path_or_dict, (str, Path)):
        path = Path(path_or_dict).expanduser()
        if not path.is_file():
            raise FileNotFoundError(f"rubric spec file not found: {path}")
        raw_text = path.read_text(encoding="utf-8")
        if path.suffix.lower() in (".yaml", ".yml"):
            import yaml

            data = yaml.safe_load(raw_text)
        else:
            try:
                data = json.loads(raw_text)
            except ValueError:
                import yaml

                data = yaml.safe_load(raw_text)
    else:
        raise TypeError(f"expected Mapping, str, or Path; got {type(path_or_dict).__name__}")

    if not isinstance(data, Mapping):
        raise ValueError("rubric spec payload must be a JSON/YAML mapping")
    raw_criteria = data.get("criteria")
    if not isinstance(raw_criteria, Sequence) or isinstance(raw_criteria, (str, bytes)):
        raise ValueError("rubric spec must contain a non-empty 'criteria' list")

    criteria: list[RubricCriterion] = []
    for idx, entry in enumerate(raw_criteria):
        if not isinstance(entry, Mapping):
            raise ValueError(f"rubric criterion at index {idx} must be a mapping")
        crit_name = str(entry.get("name") or entry.get("id") or "").strip()
        if not crit_name:
            raise ValueError(f"rubric criterion at index {idx} is missing 'name'")
        crit_desc = str(
            entry.get("description") or entry.get("criterion") or entry.get("prompt") or crit_name
        ).strip()
        criteria.append(
            RubricCriterion(
                name=crit_name,
                description=crit_desc,
                weight=float(entry.get("weight", 1.0)),
                blocker=bool(entry.get("blocker", False)),
            )
        )

    raw_mode = str(data.get("mode") or data.get("rubric_mode") or "veto").strip().lower()
    if raw_mode not in ("veto", "score"):
        raise ValueError(f"rubric spec mode must be 'veto' or 'score', got {raw_mode!r}")
    return RubricSpec(
        criteria=tuple(criteria),
        mode="veto" if raw_mode == "veto" else "score",
        name=str(data.get("name") or ""),
        description=str(data.get("description") or ""),
    )


@dataclass(frozen=True)
class CriterionScore:
    """Parsed grading result for one :class:`RubricCriterion`."""

    name: str
    passed: bool | None
    score: float | None
    blocker: bool
    weight: float
    reason: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "name": self.name,
            "passed": self.passed,
            "score": self.score,
            "blocker": self.blocker,
            "weight": self.weight,
            "reason": self.reason,
            "error": self.error,
        }


@dataclass(frozen=True)
class RubricScoreResult:
    """Full outcome of grading one completion with :class:`RubricJudge`."""

    score: float | None
    blocked: bool
    blocked_by: tuple[str, ...]
    criteria_scores: tuple[CriterionScore, ...]
    raw_text: str = ""
    error: str | None = None
    partial_failure: bool = False

    def to_dict(self) -> dict[str, Any]:
        return {
            "score": self.score,
            "blocked": self.blocked,
            "blocked_by": list(self.blocked_by),
            "criteria_scores": [item.to_dict() for item in self.criteria_scores],
            "raw_text": self.raw_text,
            "error": self.error,
            "partial_failure": self.partial_failure,
        }


_BOOL_TRUE = frozenset({"yes", "true", "pass", "passed", "ok", "1", "1.0"})
_BOOL_FALSE = frozenset({"no", "false", "fail", "failed", "0", "0.0"})


def _extract_json_object(text: str) -> dict[str, Any] | None:
    for candidate in (text, extract_fenced_block(text, languages=("json",)) or ""):
        if candidate:
            try:
                obj = json.loads(candidate)
                if isinstance(obj, dict):
                    return obj
            except ValueError:
                pass
    decoder = json.JSONDecoder()
    last_dict = None
    idx = 0
    while idx < len(text) and (brace := text.find("{", idx)) != -1:
        try:
            obj, end = decoder.raw_decode(text, brace)
        except ValueError:
            idx = brace + 1
            continue
        if isinstance(obj, dict):
            last_dict = obj
        idx = end
    return last_dict


def _parse_bool_value(raw: Any) -> bool | None:
    if isinstance(raw, bool):
        return raw
    if isinstance(raw, (int, float)) and math.isfinite(raw):
        return True if raw == 1 else (False if raw == 0 else None)
    if isinstance(raw, str):
        tok = raw.strip().lower().strip(".,:;!\"'")
        return True if tok in _BOOL_TRUE else (False if tok in _BOOL_FALSE else None)
    return None


def _parse_unit_score(raw: Any) -> float | None:
    if isinstance(raw, bool):
        return 1.0 if raw else 0.0
    if isinstance(raw, (int, float)):
        return _clamp_unit(float(raw)) if math.isfinite(raw) else None
    if isinstance(raw, str):
        s = raw.strip()
        if s:
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*%", s)
            if m:
                return _clamp_unit(v) if math.isfinite(v := float(m.group(1)) / 100.0) else None
            m = re.fullmatch(r"(\d+(?:\.\d+)?)\s*/\s*(\d+(?:\.\d+)?)", s)
            if m:
                num = float(m.group(1))
                den = float(m.group(2))
                return (
                    _clamp_unit(num / den)
                    if den > 0.0 and math.isfinite(num) and math.isfinite(den)
                    else None
                )
            if re.fullmatch(r"-?\d+(?:\.\d+)?", s):
                return _clamp_unit(v) if math.isfinite(v := float(s)) else None
            bval = _parse_bool_value(s)
            if bval is not None:
                return 1.0 if bval else 0.0
    return None


def _format_prompt_value(prompt: Any) -> str:
    if prompt is None:
        return ""
    if isinstance(prompt, str):
        return prompt
    if isinstance(prompt, Sequence):
        return "\n".join(
            f"{item.get('role', 'user')}: {item.get('content', '')}"
            if isinstance(item, Mapping)
            else str(item)
            for item in prompt
        )
    return str(prompt)


def _extract_criteria_map(payload: Mapping[str, Any]) -> dict[str, Any]:
    raw = payload.get("criteria")
    if isinstance(raw, Mapping):
        return {str(k).strip().lower(): v for k, v in raw.items()}
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        return {
            name: item
            for item in raw
            if isinstance(item, Mapping)
            and (name := str(item.get("name") or item.get("id") or "").strip().lower())
        }
    return {str(k).strip().lower(): v for k, v in payload.items()}


class RubricJudge:
    """Single-call multi-criteria LLM rubric grader with blocker veto and partial-failure tolerance."""

    def __init__(
        self,
        spec: RubricSpec | Mapping[str, Any] | str | Path,
        *,
        llm_call: Callable[[str], str] | None = None,
        model: str | None = None,
        blocker_threshold: float = 0.5,
        fail_closed_on_missing_blocker: bool = True,
        max_concurrency: int = 16,
    ) -> None:
        self.spec: RubricSpec = spec if isinstance(spec, RubricSpec) else load_rubric_spec(spec)
        if (
            not math.isfinite(blocker_threshold)
            or blocker_threshold < 0.0
            or blocker_threshold > 1.0
        ):
            raise ValueError("blocker_threshold must be in [0.0, 1.0]")
        self.blocker_threshold = float(blocker_threshold)
        self.fail_closed_on_missing_blocker = bool(fail_closed_on_missing_blocker)
        self.max_concurrency = max(1, int(max_concurrency))
        self.model = model
        self._llm_call: Callable[[str], Any]
        if llm_call is not None:
            self._llm_call = llm_call
        elif model:
            self._llm_call = self._build_model_caller(model, on_response=self._parse_raw_text)
        else:
            raise ValueError("RubricJudge requires either llm_call or model")

    @staticmethod
    def _build_model_caller(
        model_spec: str, *, on_response: Callable[[str], Any] | None = None
    ) -> Callable[[str], str]:
        from actuator.probes.judge import LLMJudge

        judge = LLMJudge.from_spec(
            model_spec if model_spec.startswith("judge:") else f"judge:{model_spec}"
        )

        def _call(prompt_text: str) -> str:
            payload = {
                "model": judge.config.model,
                "messages": [{"role": "user", "content": prompt_text}],
                "temperature": judge.config.temperature,
                "max_tokens": max(512, judge.config.max_tokens),
            }
            response, _ = judge._call_with_retries_sync(payload, on_response=on_response)
            choices = response.get("choices") or []
            if choices and isinstance(choices[0], Mapping):
                msg = choices[0].get("message")
                if isinstance(msg, Mapping):
                    return str(msg.get("content") or "")
                if "text" in choices[0]:
                    return str(choices[0].get("text") or "")
            return ""

        return _call

    def build_prompt(self, prompt: Any, completion: Any, reference: Any = None) -> str:
        """Build one structured prompt requesting JSON grades for all criteria at once."""
        criteria_lines = [
            (
                f"- {c.name} [{'BLOCKER (must pass)' if c.blocker else f'weight={c.weight:g}'}"
                f"]: {c.description}"
            )
            for c in self.spec.criteria
        ]
        schema_entries = {
            c.name: {"pass": True, "score": 1.0, "reason": "<brief justification>"}
            for c in self.spec.criteria
        }
        ref_str = "" if reference is None else str(reference).strip()
        ref_block = f"\nReference answer:\n{ref_str}\n" if ref_str else ""
        return (
            "You are a strict, impartial multi-criteria grader.\n"
            "Evaluate the assistant's response against EVERY criterion listed below in a single JSON object.\n"
            'For each criterion return:\n- "pass": boolean (true if the criterion is satisfied, false otherwise)\n'
            '- "score": float in [0.0, 1.0]\n- "reason": concise explanation\n\nCriteria:\n'
            + "\n".join(criteria_lines)
            + f"\n\nPrompt:\n{_format_prompt_value(prompt)}\n{ref_block}"
            + f"\nAssistant response:\n{completion_text(completion)}\n\n"
            + "Respond with valid JSON ONLY matching this exact structure:\n"
            + json.dumps({"criteria": schema_entries}, indent=2)
        )

    def _parse_criterion_entry(self, criterion: RubricCriterion, entry: Any) -> CriterionScore:
        reason = ""
        parsed_pass = None
        parsed_score = None
        if isinstance(entry, Mapping):
            reason = str(
                entry.get("reason") or entry.get("reasoning") or entry.get("explanation") or ""
            )
            for key in ("pass", "passed", "verdict", "ok"):
                if entry.get(key) is not None:
                    parsed_pass = _parse_bool_value(entry[key])
                    if parsed_pass is not None:
                        break
            for key in ("score", "rating", "value"):
                if entry.get(key) is not None:
                    parsed_score = _parse_unit_score(entry[key])
                    if parsed_score is not None:
                        break
            err_msg = "unparseable criterion score/pass fields"
        else:
            parsed_pass = _parse_bool_value(entry)
            parsed_score = _parse_unit_score(entry)
            err_msg = f"unparseable criterion value: {entry!r}"

        if parsed_score is None and parsed_pass is not None:
            parsed_score = 1.0 if parsed_pass else 0.0
        if parsed_pass is None and parsed_score is not None:
            parsed_pass = parsed_score >= self.blocker_threshold
        error = err_msg if (parsed_score is None and parsed_pass is None) else None
        return CriterionScore(
            name=criterion.name,
            passed=parsed_pass,
            score=parsed_score,
            blocker=criterion.blocker,
            weight=criterion.weight,
            reason=reason,
            error=error,
        )

    def _aggregate(
        self, criteria_scores: list[CriterionScore], *, raw_text: str, error: str | None = None
    ) -> RubricScoreResult:
        blocked_by: list[str] = []
        partial_failure = False
        for item in criteria_scores:
            missing = item.score is None and item.passed is None
            if missing or item.error is not None:
                partial_failure = True
            if item.blocker and (
                item.passed is False
                or (item.score is not None and item.score < self.blocker_threshold)
                or (missing and self.fail_closed_on_missing_blocker)
            ):
                blocked_by.append(item.name)

        if blocked_by:
            return RubricScoreResult(
                0.0,
                True,
                tuple(blocked_by),
                tuple(criteria_scores),
                raw_text,
                error,
                partial_failure,
            )

        pool = [c for c in criteria_scores if not c.blocker and c.score is not None] or [
            c for c in criteria_scores if c.score is not None
        ]
        weighted_sum = sum(
            (c.weight if c.weight > 0.0 else 1.0) * _clamp_unit(c.score)
            for c in pool
            if c.score is not None
        )
        weight_total = sum(
            (c.weight if c.weight > 0.0 else 1.0) for c in pool if c.score is not None
        )
        if weight_total <= 0.0:
            fallback = (
                0.0 if (self.spec.mode == "veto" and self.fail_closed_on_missing_blocker) else None
            )
            return RubricScoreResult(
                fallback,
                fallback == 0.0,
                (),
                tuple(criteria_scores),
                raw_text,
                error or "no criteria could be parsed from judge response",
                True,
            )
        return RubricScoreResult(
            _clamp_unit(weighted_sum / weight_total),
            False,
            (),
            tuple(criteria_scores),
            raw_text,
            error,
            partial_failure,
        )

    def _missing_scores(self, error: str) -> list[CriterionScore]:
        return [
            CriterionScore(c.name, None, None, c.blocker, c.weight, error=error)
            for c in self.spec.criteria
        ]

    def _parse_raw_text(self, raw_text: str) -> tuple[RubricScoreResult | None, RubricScoreResult]:
        cleaned = strip_think_block(raw_text)
        payload = _extract_json_object(cleaned) if cleaned else None
        if payload is None:
            res = self._aggregate(
                self._missing_scores("unparseable JSON response"),
                raw_text=raw_text,
                error=f"unparseable rubric judge JSON: {raw_text[:120]!r}",
            )
            return None, res
        criteria_map = _extract_criteria_map(payload)
        parsed_scores = [
            self._parse_criterion_entry(c, criteria_map[key])
            if (key := c.name.strip().lower()) in criteria_map
            else CriterionScore(
                c.name,
                None,
                None,
                c.blocker,
                c.weight,
                error=f"missing criterion {c.name!r} in judge response",
            )
            for c in self.spec.criteria
        ]
        res = self._aggregate(parsed_scores, raw_text=raw_text)
        any_parsed = any(cs.score is not None or cs.passed is not None for cs in parsed_scores)
        return (None if (not any_parsed or res.score is None) else res), res

    def score_one(self, prompt: Any, completion: Any, reference: Any = None) -> RubricScoreResult:
        """Grade one ``(prompt, completion)`` pair across all criteria in a single LLM call."""
        from actuator.audit.spend import SpendError

        try:
            raw_response = self._llm_call(
                self.build_prompt(prompt, completion, reference=reference)
            )
        except SpendError:
            raise
        except Exception as exc:
            err = f"{type(exc).__name__}: {exc}"
            return self._aggregate(self._missing_scores(err), raw_text="", error=err)

        raw_text = (
            json.dumps(dict(raw_response))
            if isinstance(raw_response, Mapping)
            else str(raw_response or "")
        )
        return self._parse_raw_text(raw_text)[1]

    def score_batch(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        references: Sequence[Any] | None = None,
    ) -> list[RubricScoreResult]:
        """Grade a batch of completions concurrently up to ``max_concurrency``."""
        count = len(completions)
        if not count:
            return []
        prompt_list = list(prompts) if len(prompts) == count else [""] * count
        ref_list = (
            list(references)
            if references is not None and len(references) == count
            else [None] * count
        )
        if count == 1 or self.max_concurrency <= 1:
            return [
                self.score_one(prompt_list[i], completions[i], reference=ref_list[i])
                for i in range(count)
            ]
        with concurrent.futures.ThreadPoolExecutor(
            max_workers=min(self.max_concurrency, count)
        ) as pool:
            return [
                f.result()
                for f in [
                    pool.submit(self.score_one, prompt_list[i], completions[i], ref_list[i])
                    for i in range(count)
                ]
            ]

    def as_reward_func(self) -> Callable[..., list[float]]:
        """Build a TRL-compatible reward callable backed by this :class:`RubricJudge`."""
        judge = self

        def reward(
            completions: Sequence[Any], prompts: Sequence[Any] | None = None, **columns: Any
        ) -> list[float]:
            prompt_list = list(prompts) if prompts is not None else [""] * len(completions)
            refs = next(
                (
                    columns[k]
                    for k in ("reference", "answer", "solution")
                    if columns.get(k) is not None
                ),
                None,
            )
            ref_seq = (
                refs if isinstance(refs, Sequence) and not isinstance(refs, (str, bytes)) else None
            )
            return [
                math.nan if r.score is None else _clamp_unit(float(r.score))
                for r in judge.score_batch(prompt_list, completions, references=ref_seq)
            ]

        safe_name = (
            re.sub(r"[^a-zA-Z0-9_]+", "_", self.spec.name or "rubric").strip("_") or "rubric"
        )
        reward.__name__ = f"rubric_{safe_name}"
        setattr(reward, "rubric_judge", judge)
        setattr(reward, "spec", self.spec)
        return reward

    def gate(
        self, primary: RewardCallable, *, threshold: float = 0.5, veto_threshold: float = 0.0
    ) -> GateReward:
        """Wrap ``primary`` with this rubric as a :class:`GateReward` (deny-only when ``mode='veto'``)."""
        return GateReward(
            primary,
            self.as_reward_func(),
            threshold=threshold,
            mode="veto" if self.spec.mode == "veto" else "multiply",
            veto_threshold=veto_threshold,
            name=f"gate_{self.spec.name or 'rubric'}",
        )
