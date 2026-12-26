"""Position-debiased group judge: ``judge:group:<model>`` compares a prompt's replies together."""

from __future__ import annotations

import hashlib
import json
import math
import random
import re
import urllib.parse
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.eval.judge_llm import JudgeConfig, JudgeReply, extract_json_object
from actuator.probes import judge as _judge
from actuator.probes.envs.base import completion_text, strip_think_block
from actuator.probes.judge import first_present

Group = tuple[Any, Sequence[Any], Any, str | None]


def _read_spec(spec: str) -> tuple[JudgeConfig, int]:
    raw = spec.strip()
    if not raw.startswith("judge:group:"):
        raise ValueError(f"Group judge spec must start with 'judge:group:<model>'; got {spec!r}")
    target, _, options = raw.removeprefix("judge:group:").strip().partition("?")
    if not target:
        raise ValueError("judge:group: requires a model (e.g. judge:group:gpt-4o-mini)")
    orders = 2
    query = []
    for key, value in urllib.parse.parse_qsl(options):
        if key.strip() not in ("permutations", "num_permutations"):
            query.append((key, value))
            continue
        try:
            orders = int(value)
        except ValueError as exc:
            raise ValueError(
                f"judge:group: {key} must be an integer >= 2, got {value.strip()!r}"
            ) from exc
        if orders < 2:
            raise ValueError(
                f"judge:group: {key} must be >= 2 for position debiasing, got {orders}"
            )
    config = _judge.parse_judge_spec(f"{target}?{urllib.parse.urlencode(query)}", max_tokens=512)
    if config.provider_kind == "cli":
        raise ValueError("judge:group: does not support local CLI providers ('cli:...').")
    return config, orders


def parse_group_judge_spec(spec: str) -> JudgeConfig:
    return _read_spec(spec)[0]


def _orders(size: int, wanted: int, seed_text: str) -> list[tuple[int, ...]]:
    given = tuple(range(size))
    wanted = min(wanted, math.factorial(size)) if size <= 8 else wanted
    seed = int.from_bytes(hashlib.sha256(seed_text.encode()).digest()[:8], "big")
    shuffler = random.Random(seed)
    found: dict[tuple[int, ...], None] = {given: None, given[::-1]: None}
    steps = max(1, size - 1)
    for turn in range(steps + 32 * wanted):
        if len(found) >= wanted:
            break
        by = (seed + turn) % steps + 1
        order = given[by:] + given[:by] if turn < steps else tuple(shuffler.sample(given, size))
        found[order] = None
        found[order[::-1]] = None
    return list(found)[:wanted]


def read_group_scores(text: str, count: int) -> list[float] | None:
    doc = extract_json_object(strip_think_block(text)) or {}
    found = first_present(doc, "scores", "ratings", "rewards", "candidates", "results", "responses")
    if isinstance(found, list) and found and all(isinstance(row, Mapping) for row in found):
        found = {
            first_present(row, "id", "candidate", "index"): first_present(
                row, "score", "rating", "reward"
            )
            for row in found
        }
    if isinstance(found, Mapping):
        numbered: dict[int, Any] = {}
        for key, value in found.items():
            hit = re.fullmatch(r"(?:candidate|response)?[ _]?(\d+)", str(key).strip().lower())
            if hit:
                numbered[int(hit[1])] = value
        first = 0 if 0 in numbered else 1
        if len(numbered) != len(found) or set(numbered) != set(range(first, first + count)):
            return None
        found = [numbered[n] for n in sorted(numbered)]
    if not isinstance(found, list) or len(found) != count:
        return None
    scores = [_judge.unit_score(value, words=False) for value in found]
    return None if None in scores else scores


@dataclass(frozen=True)
class GroupJudgeResult:
    scores: list[float | None]
    error: str | None = None

    @property
    def ok(self) -> bool:
        return self.error is None


class GroupJudge(_judge.LLMJudge):
    def __init__(self, config: JudgeConfig, *, orders: int = 2, **connection: Any) -> None:
        super().__init__(config, **connection)
        self.orders = orders

    @classmethod
    def from_spec(cls, spec: str, **connection: Any) -> GroupJudge:
        config, orders = _read_spec(spec)
        return cls(config, orders=orders, **connection)

    def _ask_in_order(self, group: Group, order: tuple[int, ...]) -> JudgeReply[list[float]]:
        prompt, completions, answer, rubric = group
        shown = "\n\n".join(
            f"### Candidate {n}\n{completion_text(completions[i])}" for n, i in enumerate(order, 1)
        )
        asked = _judge.grading_prompt(
            "group",
            prompt,
            answer,
            self.config.rubric if rubric is None else rubric,
            count=str(len(order)),
            candidates=shown,
        )
        return self.ask(
            asked, lambda text: read_group_scores(text, len(order)), reads="group judge scores"
        )

    def grade_groups(self, groups: Sequence[Group]) -> list[GroupJudgeResult]:
        orders = [
            _orders(len(g[1]), self.orders, _judge.prompt_text(g[0])) if g[1] else []
            for g in groups
        ]
        pairs = [(g, o) for g, each in zip(groups, orders) for o in each]
        replies = iter(self.map(lambda p: self._ask_in_order(*p), pairs))
        results = []
        for group, each in zip(groups, orders):
            totals = [0.0] * len(group[1])
            errors = []
            for idx, order in enumerate(each):
                reply = next(replies)
                if reply.value is None:
                    errors.append(f"perm {idx}: {reply.error}")
                    continue
                for cand, score in zip(order, reply.value, strict=True):
                    totals[cand] += score / len(each)
            res = (
                GroupJudgeResult([None] * len(totals), "; ".join(errors))
                if errors
                else GroupJudgeResult(totals)
            )
            results.append(res)
        return results

    def as_reward_func(
        self, *, group_size: int | None = None, nan_on_error: bool = False
    ) -> _judge.Reward:
        if group_size is not None and (
            isinstance(group_size, bool) or not isinstance(group_size, int) or group_size < 1
        ):
            raise ValueError(f"group_size must be >= 1 when specified, got {group_size!r}")
        fallback: float | None = math.nan if nan_on_error else None

        def reward(
            completions: list[Any], prompts: list[Any] | None = None, **columns: Any
        ) -> list[float | None]:
            rows = _judge.reward_columns(completions, prompts, columns)
            members = group_rows(
                len(rows),
                prompts,
                first_present(columns, "group_id", "group_ids"),
                group_size=group_size,
            )
            groups = [
                (rows[at[0]][0], [completions[i] for i in at], *rows[at[0]][1:]) for at in members
            ]
            graded = self.grade_groups(groups)
            scores: list[float | None] = [fallback] * len(rows)
            for at, res in zip(members, graded):
                for idx, score in zip(at, res.scores):
                    scores[idx] = fallback if score is None else float(score)
            self.log_failures(columns, "group_judge", [not r.ok for r in graded])
            return scores

        return _judge.name_reward(reward, "group_judge", self.config.model, judge=self)


def group_rows(
    count: int,
    prompts: Sequence[Any] | None,
    ids: Any,
    *,
    group_size: int | None = None,
) -> list[list[int]]:
    if count == 0:
        return []
    if isinstance(ids, Sequence) and not isinstance(ids, (str, bytes)) and len(ids) == count:
        by_id: dict[Any, list[int]] = {}
        for idx, key in enumerate(ids):
            by_id.setdefault(key, []).append(idx)
        return list(by_id.values())
    if prompts is not None and len(prompts) == count:
        by_prompt: dict[str, list[int]] = {}
        for idx, prompt in enumerate(prompts):
            key = (
                prompt
                if isinstance(prompt, str)
                else json.dumps(prompt, sort_keys=True, default=str)
            )
            by_prompt.setdefault(key, []).append(idx)
        groups: list[list[int]] = []
        for idxs in by_prompt.values():
            if group_size is not None and len(idxs) > group_size:
                groups.extend(idxs[s : s + group_size] for s in range(0, len(idxs), group_size))
            else:
                groups.append(idxs)
        return groups
    if group_size is not None:
        return [list(range(s, min(s + group_size, count))) for s in range(0, count, group_size)]
    return [list(range(count))]


def group_judge_reward(
    spec: str,
    *,
    transport: Any = None,
    group_size: int | None = None,
    nan_on_error: bool = False,
    spend_ledger: Any = None,
) -> _judge.Reward:
    return GroupJudge.from_spec(
        spec, transport=transport, spend_ledger=spend_ledger
    ).as_reward_func(group_size=group_size, nan_on_error=nan_on_error)
