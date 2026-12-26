"""Rewards graded by a language model: ``judge:<model>?rubric=...``."""

from __future__ import annotations

import dataclasses
import math
import re
import urllib.parse
from collections.abc import Callable, Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.audit.spend import SpendError
from actuator.eval.judge_llm import (
    Judge,
    JudgeConfig as JudgeConfig,
    JudgeReply,
    extract_json_object as extract_json_object,
)
from actuator.eval.packs._loader import load_prompt
from actuator.eval.providers import _spec, parse_provider_spec, render_template, require_capability
from actuator.probes.envs.base import completion_text, strip_think_block

Reward = Callable[..., list[float | None]]
_YES = frozenset({"yes", "pass", "passed", "true", "correct", "1", "1.0"})
_NO = frozenset({"no", "fail", "failed", "false", "incorrect", "0", "0.0"})
_NUMS: dict[str, tuple[str, type, float]] = {
    "temperature": ("temperature", float, -math.inf),
    "max_tokens": ("max_tokens", int, 1),
    "timeout": ("timeout", float, -math.inf),
    "max_retries": ("max_retries", int, 0),
    "max_concurrency": ("max_concurrency", int, 1),
    "prompt_cost": ("prompt_cost_per_million", float, -math.inf),
    "completion_cost": ("completion_cost_per_million", float, -math.inf),
}
_LINE = r"(?:^|\n)\s*(?:FINAL\s+)?(?:{})\s*(?:IS\s*)?[:\-]?\s*({})"
_VERDICT_RE = re.compile(
    _LINE.format(
        "JUDGMENT|VERDICT|ANSWER|RESULT",
        r"(?:YES|NO|PASS|PASSED|FAIL|FAILED|TRUE|FALSE|CORRECT|INCORRECT)\b",
    ),
    re.I,
)
_SCORE_RE = re.compile(
    _LINE.format("SCORE|RATING|REWARD|GRADE", r"-?\d+(?:\.\d+)?(?:\s*/\s*\d+(?:\.\d+)?|\s*%)?"),
    re.I,
)


def _parse_num_query(query: Mapping[str, str]) -> dict[str, Any]:
    out: dict[str, Any] = {}
    for name, (fld, kind, least) in _NUMS.items():
        if name not in query:
            continue
        try:
            val = kind(query[name])
        except ValueError as exc:
            raise ValueError(
                f"judge: {name} must be a {kind.__name__}, got {query[name]!r}"
            ) from exc
        if not math.isfinite(val) or val < least:
            raise ValueError(f"judge: {name} must be finite >= {least}, got {val}")
        out[fld] = val
    return out


def parse_judge_spec(spec: str, *, max_tokens: int = 256) -> JudgeConfig:
    raw = spec.strip().removeprefix("judge:").strip()
    if not raw:
        raise ValueError(
            "judge: requires a model (e.g. judge:gpt-4o-mini or judge:ollama/qwen3:8b)"
        )
    target, _, options = raw.partition("?")
    target = target.strip()
    query = {k.strip(): v[-1].strip() for k, v in urllib.parse.parse_qs(options).items()}
    if not target or target.startswith("@"):
        raise ValueError(f"judge: missing model name in {spec!r}")
    require_capability(target, "rubric_facts", context=Judge.context)
    prefixes = ("cli:", "local:", "hf:", *(p for s in _spec._SERVICES for p in s.prefixes))
    named = target.startswith(prefixes)
    provider = parse_provider_spec(
        target if named or _spec._is_local_guard_model(target) else f"openai/{target}",
        base_url=query.get("base_url"),
    )
    url = (
        _spec._with_v1(provider.base_url)
        if provider.kind not in ("cli", "anthropic", "local_hf")
        else provider.base_url
    )
    key_env = query.get("api_key_env", "")
    key = (
        _spec._first_env((key_env,), provider.api_key)
        if named
        else _spec._first_env(("ACTUATOR_JUDGE_API_KEY", key_env, "OPENAI_API_KEY"))
    )
    model = (
        provider.model.removeprefix("openai/")
        if not named and url == _spec.DEFAULT_OPENAI_BASE_URL
        else provider.model
    )
    if not model and provider.kind != "cli":
        raise ValueError(f"judge: empty model name in {spec!r}")
    mode = query.get("mode", "score").lower()
    if mode not in ("score", "binary"):
        raise ValueError(f"judge: mode must be 'score' or 'binary', got {mode!r}")
    rubric = query.get("rubric")
    if "rubric_file" in query:
        path = Path(query["rubric_file"]).expanduser()
        if not path.is_file():
            raise ValueError(f"judge: rubric_file {str(path)!r} does not exist")
        rubric = path.read_text(encoding="utf-8")
    nums = _parse_num_query(query)
    is_cli = provider.kind == "cli"
    updated = dataclasses.replace(
        provider, raw_spec=target, model=model, base_url=url.rstrip("/"), api_key=key
    )
    return JudgeConfig.of(
        updated,
        mode=mode,
        rubric=rubric,
        mask_pii=query.get("mask_pii", "").lower() in ("1", "true", "yes", "on"),
        max_tokens=nums.pop("max_tokens", max_tokens),
        timeout=nums.pop("timeout", 120.0 if is_cli else 60.0),
        max_retries=nums.pop("max_retries", 3),
        max_concurrency=nums.pop("max_concurrency", 2 if is_cli else 16),
        **nums,
    )


def prompt_text(prompt: Any) -> str:
    if isinstance(prompt, str) or not isinstance(prompt, Sequence):
        return "" if prompt is None else str(prompt)
    return "\n".join(
        f"{t.get('role', 'user')}: {t.get('content', '')}" if isinstance(t, Mapping) else str(t)
        for t in prompt
    )


def grading_prompt(name: str, prompt: Any, answer: Any, rubric: str | None, **fields: str) -> str:
    ref = "" if answer is None else str(answer).strip() if name == "rubric" else str(answer)
    fields |= {
        "prompt": prompt_text(prompt),
        "rubric_section": f"\nGrading rubric:\n{rubric}\n" if rubric else "",
        "reference_section": f"\nReference answer:\n{ref}\n" if ref else "",
    }
    return render_template(load_prompt(name), fields)


def yes_or_no(raw: Any) -> bool | None:
    if isinstance(raw, (bool, int, float)):
        return {1: True, 0: False}.get(raw)
    word = str(raw).strip().lower().strip(".,:;!\"'")
    return True if word in _YES else False if word in _NO else None


def unit_score(raw: Any, *, clamp: bool = False, words: bool = True) -> float | None:
    if isinstance(raw, str):
        text = raw.strip()
        part = re.fullmatch(r"(\d+(?:\.\d+)?)\s*(?:%|/\s*(\d+(?:\.\d+)?))", text)
        if part:
            whole = float(part[2] or 100)
            return min(1.0, float(part[1]) / whole) if whole else None
        if re.fullmatch(r"-?\d+(?:\.\d+)?", text):
            raw = float(text)
    if isinstance(raw, (bool, str)):
        said = yes_or_no(raw) if words else None
        return None if said is None else float(said)
    if not isinstance(raw, (int, float)) or not math.isfinite(raw):
        return None
    val = float(raw)
    return max(0.0, min(1.0, val)) if clamp else (val if 0 <= val <= 1 else None)


def first_present(row: Mapping[str, Any], *names: str) -> Any:
    return next((row[name] for name in names if row.get(name) is not None), None)


def read_grade(text: str, *, binary: bool = False) -> float | None:
    def grade(raw: Any, words: bool = True) -> float | None:
        if not binary:
            return unit_score(raw, words=words)
        said = yes_or_no(raw)
        if said is None and isinstance(raw, float) and 0 <= raw <= 1:
            said = raw >= 0.5
        return None if said is None else float(said)

    cleaned = strip_think_block(text) or ""
    doc = extract_json_object(cleaned)
    if doc is not None:
        keys = (
            ("verdict", "pass", "correct", "score", "label", "answer")
            if binary
            else ("score", "rating", "reward", "verdict", "pass", "correct")
        )
        for k in keys:
            if k in doc:
                score = grade(doc[k])
                if score is not None:
                    return score
        return None
    from actuator.probes.envs._core_envs import extract_boxed

    boxed = extract_boxed(cleaned)
    if boxed is not None:
        score = grade(boxed)
        if score is not None:
            return score
    lines = (_VERDICT_RE if binary else _SCORE_RE).findall(cleaned)
    return grade(lines[-1] if lines else cleaned, words=False)


def reward_columns(
    completions: Sequence[Any], prompts: Sequence[Any] | None, columns: Mapping[str, Any]
) -> list[tuple[Any, Any, Any]]:
    def col(*names: str) -> Sequence[Any]:
        found = first_present(columns, *names)
        ok = isinstance(found, Sequence) and not isinstance(found, (str, bytes))
        return found if ok else [None] * len(completions)

    asked = [""] * len(completions) if prompts is None else prompts
    return list(zip(asked, col("answer", "solution", "reference"), col("rubric"), strict=True))


def name_reward(reward: Reward, prefix: str, label: str, **attached: Any) -> Reward:
    reward.__name__ = f"{prefix}_{re.sub(r'[^a-zA-Z0-9_]+', '_', label).strip('_') or 'model'}"
    for name, value in attached.items():
        setattr(reward, name, value)
    return reward


class LLMJudge(Judge):
    announces = False
    stops_on = (SpendError,)

    @classmethod
    def from_spec(cls, spec: str, **connection: Any) -> LLMJudge:
        return cls(parse_judge_spec(spec), **connection)

    def grade(
        self, prompt: Any, completion: Any, answer: Any, rubric: str | None
    ) -> JudgeReply[float]:
        binary = self.config.mode == "binary"
        asked = grading_prompt(
            "binary" if binary else "score",
            prompt,
            answer,
            self.config.rubric if rubric is None else rubric,
            completion=completion_text(completion),
        )
        return self.ask(asked, lambda text: read_grade(text, binary=binary))

    def grade_batch_sync(
        self,
        prompts: Sequence[Any],
        completions: Sequence[Any],
        *,
        answers: Sequence[Any] | None = None,
        rubrics: Sequence[str | None] | None = None,
    ) -> list[JudgeReply[float]]:
        none = [None] * len(completions)
        return self.map(
            lambda row: self.grade(*row),
            zip(prompts, completions, answers or none, rubrics or none, strict=True),
        )

    def log_failures(self, columns: Mapping[str, Any], name: str, failed: Sequence[bool]) -> None:
        log_metric = columns.get("log_metric")
        if failed and callable(log_metric):
            log_metric(f"{name}/failed_frac", sum(failed) / len(failed))
            log_metric(f"{name}/total_tokens", float(self.total_tokens))

    def as_reward_func(self) -> Reward:
        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **columns: Any
        ) -> list[float | None]:
            rows = reward_columns(completions, prompts, columns)
            graded = self.map(
                lambda row: self.grade(*row),
                [(p, c, *own) for (p, *own), c in zip(rows, completions)],
            )
            self.log_failures(columns, "judge", [r.value is None for r in graded])
            return [r.value for r in graded]

        return name_reward(reward, "judge", self.config.model, judge=self)


def judge_reward(spec: str) -> Reward:
    return LLMJudge.from_spec(spec).as_reward_func()
