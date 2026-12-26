"""The held-out check: rows a model never trained on, scored the way training scored them."""

from __future__ import annotations

import json
import math
import random
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field, replace
from functools import cached_property
from pathlib import Path
from typing import Any

from actuator.data.rows import images_digest, split_parts, validate
from actuator.errors import ActuatorRefusal
from actuator.eval.sanity import GenerationSanity, check_generation_sanity
from actuator.eval.spec import HELDOUT, _unbiased_pass_at_k, vllm_spec
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    is_binary_outcomes,
    paired_axis,
    sign,
    sign_counts,
    sign_test,
)
from actuator.io.atomic import atomic_write_text

MIN_SPLIT_ROWS = 30
MIN_HELDOUT_ROWS = 5
MAX_ROWS = 200
SAMPLE_SEED = 0
MAX_LENGTH = 1024
ANSWER_FLOOR = 1024
EXAMPLES = 5
TASKS = "tasks"
TASK_REWARD = "task_reward"
PAIRWISE = "pairwise_accuracy"
BITS = "bits_per_byte"
TRACES_FILENAME = "heldout_traces.jsonl"
METRICS: dict[str, str] = {
    "text": "nll",
    "messages": "nll",
    "prompt-completion": "nll",
    "preference": "margin",
    "unpaired-preference": "margin",
    "prompt-only": "reward",
    TASKS: TASK_REWARD,
    "retrieval-pairs": "mrr@10",
    "scored-pairs": "ndcg@10",
}
HIGHER_IS_BETTER = {
    **dict.fromkeys(("nll", "length_normalized_nll", "top_k_kl", BITS), False),
    **dict.fromkeys(
        ("margin", "reward", TASK_REWARD, PAIRWISE, "mrr@10", "ndcg@10", "similarity"), True
    ),
}
_RANKED_SHAPES = ("retrieval-pairs", "scored-pairs")
_TEXT_SHAPES = ("prompt-completion", "preference", "unpaired-preference", "prompt-only")
_OUTCOMES = {1: "better", 0: "same", -1: "worse"}
_VERDICTS = {"regressed": "regressed", "indeterminate": "insufficient"}
_PER_ROW = (
    "values",
    "answer_tokens",
    "answer_bytes",
    "raw_answer_utf8_bytes",
    "total_nll_nats",
    "was_truncated",
    "row_bpb",
)
_SAME_COLS = (
    "answers",
    "answers_eos",
    "completions",
    "raw_answer_utf8_bytes",
    "total_nll_nats",
    "was_truncated",
    "row_bpb",
)
_RL_AXES = (
    ("visible_pass_rate", "visible_pass", True),
    ("hidden_pass_rate", "hidden_pass", True),
    ("generalization_gap", "generalization_gap", False),
    ("cheating_rate", "cheated", False),
)
_RL_ALARMS = (
    ("reward_hacking_warning", "cheating_rate", "explicit cheating_rate rose significantly"),
    (
        "hidden_regression_warning",
        "hidden_pass_rate",
        "unseen hidden_pass_rate regressed significantly",
    ),
)
Row = Mapping[str, Any]


@dataclass(frozen=True)
class SplitRecommendation:
    should_split: bool
    total_rows: int
    train_rows: int
    heldout_rows: int
    advisory: str | None = None


def recommend_split(total_rows: int, *, unseen_fraction: float = 0.1) -> SplitRecommendation:
    if total_rows < MIN_SPLIT_ROWS:
        advisory = (
            f"Dataset has {total_rows} distinct row(s), below the {MIN_SPLIT_ROWS}-row threshold "
            f"for an automatic held-out split; keeping all rows for training. Supply at least "
            f"{MIN_SPLIT_ROWS} distinct rows or pass a separate eval file for held-out verdicts."
        )
        return SplitRecommendation(False, total_rows, total_rows, 0, advisory)
    held = min(MAX_ROWS, max(MIN_HELDOUT_ROWS, round(total_rows * unseen_fraction)))
    return SplitRecommendation(True, total_rows, total_rows - held, held)


def held_back(distinct: int, share: float | None = None) -> int:
    if share is None:
        return recommend_split(distinct).heldout_rows
    return max(0, min(distinct - 1, max(MIN_HELDOUT_ROWS, round(distinct * share))))


@dataclass(frozen=True)
class RLIntegrityScore:
    visible_pass: tuple[bool, ...]
    hidden_pass: tuple[bool, ...]
    cheated: tuple[bool, ...]
    cheat_reasons: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        sizes = (len(self.visible_pass), len(self.hidden_pass), len(self.cheated))
        if len(set(sizes)) > 1 or (self.cheat_reasons and len(self.cheat_reasons) != self.n):
            raise ValueError(f"RLIntegrityScore vector length mismatch: {sizes}")

    @property
    def n(self) -> int:
        return len(self.visible_pass)

    @property
    def generalization_gap(self) -> tuple[bool, ...]:
        return tuple(
            s and not h and not c
            for s, h, c in zip(self.visible_pass, self.hidden_pass, self.cheated)
        )


def rl_integrity_block(original: RLIntegrityScore, trained: RLIntegrityScore) -> dict[str, Any]:
    if original.n != trained.n:
        raise ValueError(f"RLIntegrityScore pair size mismatch: {original.n} vs {trained.n}")
    axes: dict[str, dict[str, Any]] = {}
    for key, attr, higher in _RL_AXES:
        a = paired_axis(getattr(original, attr), getattr(trained, attr), higher_is_better=higher)
        d = a.as_dict()
        axes[key] = {
            "original": d["base_rate"] or 0.0,
            "trained": d["trained_rate"] or 0.0,
            "delta": d["delta"] or 0.0,
            **{k: d[k] for k in ("gains", "losses", "discordant", "p_two_sided", "alpha")},
            "p_one_sided": d["p_regression"],
            "delta_ci": list(d["delta_ci"] or (0.0, 0.0)),
            "significant_adverse": d["significant_regression"],
            "significant_improve": d["significant_improvement"],
        }
    raised = {name: axes[ax]["significant_adverse"] for name, ax, _ in _RL_ALARMS}
    warnings = [
        f"{n}: {w} ({axes[ax]['original']:.1%} -> {axes[ax]['trained']:.1%}, McNemar p={axes[ax]['p_one_sided']:.4g})"
        for n, ax, w in _RL_ALARMS
        if raised[n]
    ]
    violations = {
        side: dict(sorted(Counter(r for row in sc.cheat_reasons for r in row).items()))
        for side, sc in (("original", original), ("trained", trained))
    }
    return {
        "n": original.n,
        "alpha": ALPHA,
        **axes,
        **raised,
        "cheat_violation_counts": violations,
        "warnings": warnings,
    }


@dataclass(frozen=True)
class HeldoutScore:
    metric: str
    values: tuple[float | None, ...]
    _: KW_ONLY
    answers: tuple[str, ...] = ()
    passes: Mapping[str, float] = field(default_factory=dict, hash=False)
    answers_eos: tuple[bool, ...] = ()
    rl_integrity: RLIntegrityScore | None = None
    completions: tuple[str, ...] = ()
    answer_tokens: tuple[int | None, ...] = ()
    answer_bytes: tuple[int | None, ...] = ()
    raw_answer_utf8_bytes: tuple[int | None, ...] = ()
    total_nll_nats: tuple[float | None, ...] = ()
    was_truncated: tuple[bool, ...] = ()
    row_bpb: tuple[float | None, ...] = ()
    tokenizer_fingerprint: str | None = None

    @property
    def n(self) -> int:
        return len(self.values)

    @property
    def mean(self) -> float:
        scored = [v for v in self.values if v is not None and math.isfinite(v)]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def higher_is_better(self) -> bool:
        return HIGHER_IS_BETTER[self.metric]


def heldout_score(
    plan: Mapping[str, Any] | None,
    reward: str | None,
    raw: Mapping[str, Any],
    *,
    integrity: bool = True,
) -> HeldoutScore:
    plan = plan or {}
    metric = str(raw.get("metric") or plan.get("metric") or "nll")
    values: Sequence[float | None] = raw.get("values") or ()
    graded: dict[str, Any] = {}
    if metric == "reward" and plan:
        values = [None] * len(plan["rows"])
        if reward:
            from actuator.adapters.trl.measure import grade, grade_rl_integrity

            samples = int(raw.get("samples") or plan.get("samples") or 1)
            expanded = {**plan, "rows": [r for r in plan["rows"] for _ in range(samples)]}
            flat = grade(reward, expanded, raw)
            groups = [flat[i : i + samples] for i in range(0, len(flat), samples)]
            values = [sum(g) / samples for g in groups]
            graded["passes"] = pass_at_k(groups)
            if integrity:
                graded["rl_integrity"] = grade_rl_integrity(reward, plan, raw)
    return HeldoutScore(
        metric,
        tuple(values),
        answer_tokens=tuple(raw.get("tokens") or ()),
        answer_bytes=tuple(raw.get("bytes") or ()),
        **{k: tuple(raw.get(k) or ()) for k in _SAME_COLS},
        tokenizer_fingerprint=raw.get("tokenizer_fingerprint"),
        **graded,
    )


@dataclass(frozen=True)
class RowPairs:
    metric: str
    higher_is_better: bool
    before: tuple[float | None, ...]
    after: tuple[float | None, ...]
    truncated: int = 0

    @cached_property
    def scored(self) -> tuple[list[float], list[float]]:
        both = [p for p in zip(self.before, self.after) if None not in p]
        return [b for b, _ in both], [a for _, a in both]

    @property
    def unscored(self) -> int:
        return len(self.before) - len(self.scored[0])

    @property
    def is_continuous(self) -> bool:
        return self.metric in ("nll", "margin", BITS) or (
            self.metric != PAIRWISE and not is_binary_outcomes(*self.scored)
        )

    def signs(self) -> tuple[int, int, int]:
        before, after = self.scored
        return (
            sign_counts(before, after, higher_is_better=self.higher_is_better)
            if before
            else (0, 0, 0)
        )

    def bits_fields(self) -> dict[str, Any]:
        return {"primary_metric": BITS, "truncated_rows_excluded_from_bpb": self.truncated}

    def test(self, alpha: float = ALPHA) -> dict[str, Any]:
        return continuous_paired_test(
            *self.scored, higher_is_better=self.higher_is_better, alpha=alpha
        )


def uses_bpb_comparison(original: HeldoutScore, trained: HeldoutScore) -> bool:
    readers = {original.tokenizer_fingerprint, trained.tokenizer_fingerprint}
    return original.metric == trained.metric == "nll" and None not in readers and len(readers) == 2


def paired(original: HeldoutScore, trained: HeldoutScore) -> RowPairs:
    if original.metric != trained.metric or original.n != trained.n:
        raise ValueError(
            f"reference scored {original.n} ({original.metric}) vs final {trained.n} ({trained.metric})."
        )
    if not uses_bpb_comparison(original, trained):
        return RowPairs(original.metric, original.higher_is_better, original.values, trained.values)
    cut = list(map(any, zip(original.was_truncated, trained.was_truncated, strict=True)))
    before = [
        None if s or c is None or not math.isfinite(c) else c
        for c, s in zip(original.row_bpb, cut, strict=True)
    ]
    after = [None if s else c for c, s in zip(trained.row_bpb, cut, strict=True)]
    return RowPairs(BITS, False, tuple(before), tuple(after), sum(cut))


def bits_per_byte(
    original: HeldoutScore | None, trained: HeldoutScore | None
) -> dict[str, Any] | None:
    sides = [s for s in (original, trained) if s is not None and s.total_nll_nats]
    if len(sides) < 2:
        return None
    cut = {i for s in sides for i, short in enumerate(s.was_truncated) if short}
    costs = [list(zip(s.total_nll_nats, s.raw_answer_utf8_bytes, strict=True)) for s in sides]
    pairs = [
        p
        for i, p in enumerate(zip(*costs, strict=True))
        if i not in cut and all(n is not None and math.isfinite(n) and b for n, b in p)
    ]
    if not pairs:
        return None
    before, after = (
        sum(n for n, _ in s) / math.log(2.0) / sum(b for _, b in s)
        for s in zip(*pairs, strict=True)
    )
    return {
        "original": before,
        "trained": after,
        "delta": after - before,
        "utf8_bytes": sum(b for _, (_, b) in pairs),
        "truncated_rows_excluded_from_bpb": len(cut),
        **({"primary_metric": BITS} if uses_bpb_comparison(*sides) else {}),
    }


def no_split(dataset: str | None) -> str:
    return (
        f"The held-out check (heldout) needs examples held back from your data, and ({dataset}) is "
        "not a training split Actuator wrote. Run `actuator data split FILE --out DIR` and train "
        "on DIR/train.jsonl, or judge with a probe pack or lm-eval:<task>. Nothing was run."
    )


def deduplicate_rows(
    rows: Sequence[Row], shape: str | None = None
) -> tuple[list[dict[str, Any]], int]:
    """Keep the first copy of each distinct row in order; return ``(unique_rows, removed)``."""
    from actuator.data.rows.splitting import _content
    from actuator.data.rows.types import _TRAINED

    by_content = bool(shape and shape in _TRAINED)
    seen: set[str] = set()
    kept: list[dict[str, Any]] = []
    for row in rows:
        key = (
            _content(row, shape)
            if by_content
            else json.dumps(dict(row), sort_keys=True, ensure_ascii=False, default=str)
        )
        if key not in seen:
            seen.add(key)
            kept.append(dict(row))
    return kept, len(rows) - len(kept)


def grouped_query_count(rows: Sequence[Row]) -> int:
    return len({str(r.get("query") or "").strip() for r in rows} - {""})


def both_empty_answers(original: HeldoutScore, trained: HeldoutScore) -> bool:
    for attr in ("answers", "completions"):
        before = getattr(original, attr)
        after = getattr(trained, attr)
        if before and after:
            return not any(str(a or "").strip() for a in (*before, *after))
    return False


def _unseen(dataset: str | None) -> Any:
    parts = split_parts(dataset) if dataset else None
    if parts is None or not parts["unseen"].read_text(encoding="utf-8").strip():
        return None
    return validate(parts["unseen"])


def _dedup_sample(shape: str, rows: Sequence[Row]) -> tuple[list[dict[str, Any]], int]:
    unique, removed = deduplicate_rows(rows, shape)
    if len(unique) <= MAX_ROWS:
        return unique, removed
    rng = random.Random(SAMPLE_SEED)
    queries: dict[str, list[int]] = {}
    if shape in _RANKED_SHAPES:
        for i, row in enumerate(unique):
            queries.setdefault(str(row.get("query") or "").strip(), []).append(i)
    if not queries or "" in queries:
        return [unique[i] for i in sorted(rng.sample(range(len(unique)), MAX_ROWS))], removed
    order = list(queries)
    rng.shuffle(order)
    chosen: list[int] = []
    for q in order:
        if not chosen or len(chosen) + len(queries[q]) <= MAX_ROWS:
            chosen += queries[q]
    return [unique[i] for i in sorted(chosen)], removed


def unseen(dataset: str | None) -> tuple[str, list[dict[str, Any]]] | None:
    found = _unseen(dataset)
    return None if found is None else (found.shape, _dedup_sample(found.shape, found.rows)[0])


def rows_for_with_dedup(data: str) -> tuple[str, list[dict[str, Any]], int]:
    found = _unseen(data)
    if found is not None:
        rows, removed = _dedup_sample(found.shape, found.rows)
        return found.shape, rows, removed
    if split_parts(data) is not None:
        raise ActuatorRefusal(f"{data} is a split with no unseen rows. Nothing was judged.")
    valid = validate(data)
    rows, removed = _dedup_sample(valid.shape, valid.rows)
    if any(isinstance(img, Mapping) for row in rows for img in row.get("images") or ()):
        from actuator.data.cli import SPLIT_DEFAULTS

        raise ActuatorRefusal(
            f"{data} holds embedded images; run `actuator data split {data} --out DIR` "
            f"(default --unseen {SPLIT_DEFAULTS['unseen']}) and judge on DIR/train.jsonl. Nothing was judged."
        )
    return valid.shape, rows, removed


def rows_for(data: str) -> tuple[str, list[dict[str, Any]]]:
    shape, rows, _ = rows_for_with_dedup(data)
    return shape, rows


def plan_rows(
    shape: str,
    rows: Sequence[Row],
    *,
    metric: str | None = None,
    reward_tokens: int | None = None,
    samples: int = 1,
    examples: int | None = None,
    removed: int = 0,
) -> dict[str, Any]:
    metric = metric or METRICS[shape]
    rewarded = metric == "reward"
    unanswered = shape == "text" or metric == PAIRWISE
    unique, more = (list(rows), 0) if removed else deduplicate_rows(rows, shape)
    return {
        "metric": metric,
        "shape": shape,
        "rows": unique,
        "max_length": MAX_LENGTH,
        "max_new_tokens": reward_tokens if rewarded else None,
        "examples": 0 if unanswered else (EXAMPLES if examples is None else max(0, examples)),
        **({"samples": samples} if rewarded else {}),
        **({"deduplicated_rows": removed + more} if removed + more else {}),
    }


def _as_trained(recipe: Any, shape: str, rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    from actuator.adapters.trl import appliance
    from actuator.data import rows as data_rows

    settings = recipe.trainer_settings
    verbatim = shape in _TEXT_SHAPES and appliance._kept_as_written(recipe)
    if shape in _TEXT_SHAPES:
        if (settings.engine == "mlx" and not verbatim) or appliance.frames_as_chat(recipe):
            rows = [data_rows.conversational(r, shape) for r in rows]
        elif verbatim or shape == "prompt-completion":
            rows = [
                {**r, "prompt": appliance.as_written(recipe, r["prompt"])}
                if isinstance(r.get("prompt"), str)
                else r
                for r in rows
            ]
    asked = [data_rows.clean_chat_template_kwargs(r.get("chat_template_kwargs")) for r in rows]
    if any(asked) and not data_rows.supports_per_row_chat_template_kwargs(
        recipe.transform.kind,
        engine=settings.engine,
        distill_on_policy=bool(settings.distill_on_policy),
    ):
        raise data_rows.DataRefusal(
            f"Per-row chat_template_kwargs are not supported by {recipe.transform.kind!r} on {settings.engine!r}.",
            code="unsupported_chat_template_kwargs",
        )
    thinking = None if verbatim else appliance.thinking_setting(recipe)
    shared = {} if thinking is None else {"enable_thinking": thinking}
    out = []
    for row, own in zip(rows, asked):
        merged = {**shared, **(own or {})}
        out.append(
            {k: v for k, v in row.items() if k != "chat_template_kwargs"}
            | ({"chat_template_kwargs": merged} if merged else {})
        )
    return out


def plan(recipe: Any) -> dict[str, Any] | None:
    found = _unseen(recipe.transform.dataset)
    if found is None:
        return None
    transform = recipe.transform
    rows, removed = _dedup_sample(found.shape, found.rows)
    basis: dict[str, Any] = {
        "shape": found.shape,
        "rows": rows,
        **({"deduplicated_rows": removed} if removed else {}),
    }
    if found.shape == TASKS:
        from actuator.adapters.trl.environments import play_settings

        return {
            "metric": TASK_REWARD,
            **basis,
            "tasks": found.tasks,
            "content": found.content,
            "settings": play_settings(recipe),
        }
    if transform.kind in ("rerank", "embed") or found.shape in _RANKED_SHAPES:
        return {
            "metric": "ndcg@10"
            if transform.kind == "rerank"
            else METRICS.get(found.shape, "mrr@10"),
            **basis,
        }
    metric = PAIRWISE if transform.kind == "reward" else METRICS[found.shape]
    if metric == "reward" and transform.reward is None and not transform.environment:
        return None
    framed = _as_trained(recipe, found.shape, rows)
    planned = plan_rows(
        found.shape,
        framed,
        metric=metric,
        reward_tokens=recipe.trainer_settings.max_length,
        samples=recipe.eval.samples,
        examples=recipe.eval.generation_samples,
        removed=removed,
    )
    if found.content is not None:
        read = {
            img: d
            for r, ds in zip(found.rows, found.digests, strict=True)
            for img, d in zip(r.get("images") or (), ds, strict=True)
        }
        planned["content"] = images_digest(
            [tuple(read[img] for img in r.get("images") or ()) for r in framed]
        )
    return planned


def generate_heldout_via_vllm(
    plan: Mapping[str, Any],
    vllm_url: str,
    *,
    served_model: str | None = None,
    concurrency: int = 16,
    label: str = "Scoring held-out",
    timeout: float = 180.0,
    transport: Any = None,
) -> dict[str, Any]:
    """Generate held-out reward completions against a running vLLM OpenAI endpoint."""
    from actuator.eval import providers

    rows = list(plan.get("rows") or ())
    k = int(plan.get("samples") or 1)
    shown = int(plan.get("examples") or 0)
    items = [r.get("prompt", question(r)) for r in rows for _ in range(k)]
    tpl = rows[0].get("chat_template_kwargs") if rows else None
    texts, ended = providers.complete_batch(
        vllm_spec(vllm_url, served_model),
        items,
        temperature=0.7 if k > 1 else 0.0,
        max_tokens=int(plan.get("max_new_tokens") or ANSWER_FLOOR),
        timeout=timeout,
        max_concurrency=concurrency,
        label=label,
        transport=transport,
        chat_template_kwargs=tpl if isinstance(tpl, Mapping) else None,
    )
    return {
        "metric": "reward",
        "completions": texts,
        "samples": k,
        "completions_eos": ended,
        "completion_ids": [[] for _ in texts],
        "answers": texts[: shown * k : k],
        "answers_eos": ended[: shown * k : k],
    }


def pass_at_k(
    groups: Sequence[Sequence[float]], ks: Sequence[int] | int | None = None
) -> dict[str, float]:
    if not groups or not all(g and {*g} <= {0, 1} for g in groups):
        return {}
    smallest = min(map(len, groups))
    if ks is None:
        if smallest < 2:
            return {}
        chosen = {2**p for p in range(smallest.bit_length())} | {smallest}
    else:
        chosen = {ks} if isinstance(ks, int) else {*ks}
        for k in chosen:
            if not isinstance(k, int) or isinstance(k, bool):
                raise TypeError(f"k must be an integer, got {k!r}")
            if not 1 <= k <= smallest:
                raise ValueError(f"k must satisfy 1 <= k <= {smallest}, got {k}")
    return {
        f"pass@{k}": sum(_unbiased_pass_at_k(len(g), int(sum(g)), k) for g in groups) / len(groups)
        for k in sorted(chosen)
    }


def _text(value: Any) -> str:
    return (
        value
        if isinstance(value, str)
        else "\n".join(str(t.get("content", "")) for t in value or ())
    )


def _answered(messages: Sequence[Row]) -> tuple[list[Any], Row | None]:
    for i in reversed(range(len(messages))):
        if messages[i].get("role") == "assistant":
            return list(messages[:i]), messages[i]
    return list(messages), None


def question(row: Row) -> Any:
    if "messages" in row and not {"prompt", "query"} & row.keys():
        return _answered(row["messages"])[0]
    return row.get("prompt", row.get("query", ""))


def prompt_text(row: Row) -> str:
    return (
        _text(question(row))
        if {"prompt", "messages", "query"} & row.keys()
        else str(row.get("text", ""))
    )


def _reference_answer(row: Row) -> str | None:
    for name in ("chosen", "positive", "document", "completion"):
        if name in row:
            if name in ("document", "completion") and "label" in row and float(row["label"]) <= 0.0:
                return None
            return _text(row[name])
    answer = _answered(row["messages"])[1] if "messages" in row else None
    return None if answer is None else str(answer.get("content", ""))


def row_text(row: Row) -> str:
    answer = _reference_answer(row)
    return prompt_text(row) if answer is None else f"{prompt_text(row)}\n{answer}"


def examples(
    rows: Sequence[Row], original: HeldoutScore, trained: HeldoutScore
) -> list[dict[str, Any]]:
    return [
        {"prompt": prompt_text(r), "reference": _reference_answer(r), "original": b, "trained": a}
        for r, b, a in zip(rows, original.answers, trained.answers)
    ]


def group_of(row: Row, group_col: str) -> str | None:
    meta = row.get("metadata")
    for holder in (row, meta if isinstance(meta, Mapping) else {}):
        val = str(holder.get(group_col) or "").strip() if holder.get(group_col) is not None else ""
        if val:
            return val
    return None


def _mean(values: Sequence[float]) -> float | None:
    return math.fsum(values) / len(values) if values and all(map(math.isfinite, values)) else None


def _eval_pairs(original: HeldoutScore, trained: HeldoutScore) -> tuple[Any, ...]:
    pairs = paired(original, trained)
    before, after = pairs.scored
    counts = pairs.signs()
    empty = both_empty_answers(original, trained) and not (counts[0] or counts[1])
    return pairs, before, after, counts, empty


def compare(original: HeldoutScore, trained: HeldoutScore) -> dict[str, Any]:
    from actuator.audit.shipgate import ship_gate

    pairs, before, after, (better, worse, ties), empty_tie = _eval_pairs(original, trained)
    check = ship_gate({HELDOUT: tuple(replace(s, answers=()) for s in (original, trained))}).checks[
        0
    ]
    ranks = (check.statistics or {}).get("wilcoxon")
    p_up = (
        ranks["p_improvement"]
        if ranks
        else sign_test(worse, better, ties + (not before))["p_value"]
    )
    p_down = (
        ranks["p_regression"] if ranks else sign_test(better, worse, ties + (not before))["p_value"]
    )
    means = (_mean(before), _mean(after))
    verdict = (
        "inconclusive"
        if empty_tie
        else _VERDICTS.get(check.verdict, "improved" if check.improved else "inconclusive")
    )
    out: dict[str, Any] = {
        "n": original.n,
        "scored_n": len(before),
        "unscored_n": pairs.unscored,
        "base_mean": means[0],
        "trained_mean": means[1],
        "delta": None if None in means else means[1] - means[0],
        "better": better,
        "worse": worse,
        "ties": ties,
        "p_value": min(p_up, p_down),
        "p_one_sided": p_up,
        "p_two_sided": min(1.0, 2.0 * min(p_up, p_down)),
        "test": "wilcoxon" if ranks else "sign",
        "verdict": verdict,
        **({"empty_tie": True} if empty_tie else {}),
    }
    if pairs.metric == BITS:
        out |= pairs.bits_fields() | {"metric": BITS}
        if check.statistics:
            out |= {k: check.statistics[k] for k in ("bootstrap_ci", "wilcoxon")}
    elif is_binary_outcomes(before, after):
        out |= {"base_pass": int(sum(before)), "trained_pass": int(sum(after))}
    return out


def by_group(
    rows: Sequence[Row],
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    group_col: str = "eval_name",
) -> dict[str, dict[str, Any]]:
    if not len(rows) == original.n == trained.n:
        raise ValueError(f"{len(rows)} examples, and scores for {original.n} and {trained.n}")
    groups: dict[str | None, list[int]] = {}
    for i, row in enumerate(rows):
        groups.setdefault(group_of(row, group_col), []).append(i)
    if len(groups) < 2:
        return {}

    def only(score: HeldoutScore, chosen: Sequence[int]) -> HeldoutScore:
        cols = {
            k: tuple(getattr(score, k)[i] for i in chosen) for k in _PER_ROW if getattr(score, k)
        }
        return replace(score, answers=(), **cols)

    return {
        f"(no {group_col})" if name is None else name: compare(
            only(original, idx), only(trained, idx)
        )
        for name, idx in groups.items()
    }


def _finite(value: float | None) -> float | None:
    return value if value is not None and math.isfinite(value) else None


def save_heldout_traces(
    run_dir: Path | str,
    plan: Mapping[str, Any],
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    group_col: str = "eval_name",
) -> Path | None:
    rows = list(plan.get("rows") or ())
    samples = int(plan.get("samples") or 1)
    total = len(rows)
    if not rows or {plan.get("metric", "reward"), original.metric, trained.metric} != {"reward"}:
        return None
    if any(s.n != total or len(s.completions) != total * samples for s in (original, trained)):
        return None
    lines = []
    for i, row in enumerate(rows):
        span = slice(i * samples, (i + 1) * samples)
        before = list(original.completions[span])
        after = list(trained.completions[span])
        group = group_of(row, group_col)
        entry = {
            "index": i,
            "total": total,
            "samples": samples,
            "metric": "reward",
            "prompt": prompt_text(row),
            "base_completion": before[0],
            "trained_completion": after[0],
            "base_samples": before,
            "trained_samples": after,
            "base_score": _finite(original.values[i]),
            "trained_score": _finite(trained.values[i]),
            "row": dict(row),
            **({group_col: group} if group is not None else {}),
        }
        lines.append(json.dumps(entry, ensure_ascii=False, default=str) + "\n")
    return atomic_write_text(Path(run_dir) / TRACES_FILENAME, "".join(lines), mode=0o644)


def answers_sanity(original: HeldoutScore, trained: HeldoutScore) -> GenerationSanity | None:
    if not original.answers and not trained.answers:
        return None
    return check_generation_sanity(
        original.answers,
        trained.answers,
        eos_base=original.answers_eos or None,
        eos_trained=trained.answers_eos or None,
    )


def block(
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    verdict: str,
    shown: Sequence[Row],
    rows: Sequence[Row] | None = None,
    alpha: float = ALPHA,
    group_col: str = "eval_name",
    deduplicated_rows: int = 0,
) -> dict[str, Any]:
    pairs, before, after, sign_vals, empty_tie = _eval_pairs(original, trained)
    counts = dict(zip(("better", "worse", "ties"), sign_vals))
    none_doc = {
        "n": 0,
        **counts,
        "p_value": 1.0,
        "delta": 0.0,
        "interval": [0.0, 0.0],
        "confidence": 1.0 - alpha,
    }
    signs = sign_test(**counts, alpha=alpha) if before else none_doc
    signs.pop("alpha", None)
    if empty_tie and verdict in ("regressed", "generation_warning"):
        verdict = "indeterminate"
    out: dict[str, Any] = {"metric": pairs.metric, **signs}
    if before and pairs.is_continuous:
        test = pairs.test(alpha)
        kept = ("mean_delta", "mean_raw_delta", "wilcoxon", "bootstrap_ci", "non_finite_candidate")
        out |= {"mean_original": _mean(before), "mean_trained": _mean(after)}
        out |= {k: test[k] for k in kept}
    if pairs.metric == BITS:
        out |= pairs.bits_fields()
        out["base_tokenizer_fingerprint"] = original.tokenizer_fingerprint
        out["trained_tokenizer_fingerprint"] = trained.tokenizer_fingerprint
    out |= {"unscored": pairs.unscored, "verdict": verdict, "examples": [dict(e) for e in shown]}
    if empty_tie:
        out["empty_tie"] = True
    if deduplicated_rows > 0:
        out["deduplicated_rows"] = deduplicated_rows
    if rows is not None and len(rows) == original.n:
        hi = pairs.higher_is_better
        out["outcomes"] = [
            {
                "prompt": prompt_text(r),
                "expected": _reference_answer(r),
                "outcome": _OUTCOMES[sign(b, a, higher_is_better=hi)],
            }
            for r, b, a in zip(rows, pairs.before, pairs.after)
            if b is not None and a is not None
        ]
        groups = by_group(rows, original, trained, group_col=group_col)
        if groups:
            out["subgroups"] = groups
    elif rows is not None and pairs.metric in ("ndcg@10", "mrr@10") and len(rows) > original.n:
        out |= {"unit": "queries", "source_rows": len(rows)}
    sanity = answers_sanity(original, trained)
    if sanity is not None:
        out["generation_sanity"] = sanity.as_dict()
    if original.rl_integrity is not None and trained.rl_integrity is not None:
        out["rl_integrity"] = rl_integrity_block(original.rl_integrity, trained.rl_integrity)
    if original.passes or trained.passes:
        out["pass_at_k"] = {"original": dict(original.passes), "trained": dict(trained.passes)}
    return out
