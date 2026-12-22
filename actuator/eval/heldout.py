"""Held-out evaluation check: unseen dataset rows scored with the training metric (stdlib only)."""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import KW_ONLY, dataclass, field
from pathlib import Path
from typing import Any

from actuator.eval.sanity import GenerationSanity, check_generation_sanity
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    is_binary_outcomes,
    mcnemar_exact,
    paired_counts,
    paired_delta_ci,
    sign,
    sign_counts,
    sign_test,
)

__all__ = [
    "ANSWER_FLOOR",
    "EXAMPLES",
    "HIGHER_IS_BETTER",
    "MAX_LENGTH",
    "MAX_ROWS",
    "METRICS",
    "MIN_HELDOUT_ROWS",
    "MIN_SPLIT_ROWS",
    "PAIRWISE",
    "SAMPLE_SEED",
    "TASKS",
    "TASK_REWARD",
    "TRACES_FILENAME",
    "VERDICTS",
    "HeldoutScore",
    "RLIntegrityScore",
    "SplitRecommendation",
    "block",
    "by_group",
    "compare",
    "examples",
    "group_of",
    "held_back",
    "no_split",
    "outcomes",
    "paired",
    "paired_bpb",
    "pass_at_k",
    "plan",
    "plan_rows",
    "prompt_text",
    "question",
    "recommend_split",
    "rl_integrity_block",
    "row_text",
    "rows_for",
    "save_heldout_traces",
    "unseen",
    "uses_bpb_comparison",
]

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
TRACES_FILENAME = "heldout_traces.jsonl"
OUTCOME = {1: "better", 0: "same", -1: "worse"}
VERDICTS = ("improved", "regressed", "inconclusive", "insufficient")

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
    "nll": False,
    "bits_per_byte": False,
    "margin": True,
    "reward": True,
    PAIRWISE: True,
    TASK_REWARD: True,
    "mrr@10": True,
    "ndcg@10": True,
    "similarity": True,
}


@dataclass(frozen=True)
class SplitRecommendation:
    """Advice on whether to carve a held-out split from ``total_rows``."""

    should_split: bool
    total_rows: int
    train_rows: int
    heldout_rows: int
    advisory: str | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "should_split": self.should_split,
            "total_rows": self.total_rows,
            "train_rows": self.train_rows,
            "heldout_rows": self.heldout_rows,
            "advisory": self.advisory,
        }


def recommend_split(
    total_rows: int,
    *,
    unseen_fraction: float = 0.1,
    min_total_rows: int = MIN_SPLIT_ROWS,
    min_heldout_rows: int = MIN_HELDOUT_ROWS,
    max_heldout_rows: int = MAX_ROWS,
) -> SplitRecommendation:
    if total_rows < 0:
        raise ValueError(f"total_rows must be non-negative, got {total_rows}")
    if not 0.0 < unseen_fraction < 1.0:
        raise ValueError(f"unseen_fraction must be in (0, 1), got {unseen_fraction}")
    if total_rows < min_total_rows:
        return SplitRecommendation(
            False,
            total_rows,
            total_rows,
            0,
            f"Dataset has {total_rows} distinct row(s), below the {min_total_rows}-row "
            f"threshold for an automatic held-out split. Skipping the split so training keeps "
            f"all of them rather than creating a tiny split that cannot reach a statistical "
            f"verdict. Supply at least {min_total_rows} distinct rows or pass a separate "
            f"evaluation file to enable held-out verdicts.",
        )
    heldout_rows = min(
        max_heldout_rows, max(min_heldout_rows, round(total_rows * unseen_fraction)), total_rows - 1
    )
    return SplitRecommendation(True, total_rows, total_rows - heldout_rows, heldout_rows, None)


def held_back(distinct: int, share: float | None = None) -> int:
    if share is None:
        advice = recommend_split(distinct)
        return advice.heldout_rows if advice.should_split else 0
    return max(min(MIN_HELDOUT_ROWS, distinct - 1), min(round(distinct * share), distinct - 1), 0)


@dataclass(frozen=True)
class RLIntegrityScore:
    """Per-row RL integrity outcomes: visible pass, hidden pass, generalization gap, cheating."""

    visible_pass: tuple[bool, ...]
    hidden_pass: tuple[bool, ...]
    cheated: tuple[bool, ...]
    cheat_reasons: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not (len(self.visible_pass) == len(self.hidden_pass) == len(self.cheated)):
            raise ValueError(
                f"RLIntegrityScore vectors must have identical lengths, got "
                f"visible={len(self.visible_pass)}, hidden={len(self.hidden_pass)}, cheated={len(self.cheated)}"
            )
        if self.cheat_reasons and len(self.cheat_reasons) != len(self.visible_pass):
            raise ValueError(
                "RLIntegrityScore.cheat_reasons must be empty or match visible_pass length"
            )

    @property
    def n(self) -> int:
        return len(self.visible_pass)

    @property
    def visible_pass_rate(self) -> float:
        return (sum(1 for v in self.visible_pass if v) / self.n) if self.n else 0.0

    @property
    def hidden_pass_rate(self) -> float:
        return (sum(1 for h in self.hidden_pass if h) / self.n) if self.n else 0.0

    @property
    def generalization_gap_flags(self) -> tuple[bool, ...]:
        return tuple(
            bool(v and not h and not c)
            for v, h, c in zip(self.visible_pass, self.hidden_pass, self.cheated, strict=True)
        )

    @property
    def generalization_gap(self) -> float:
        flags = self.generalization_gap_flags
        return (sum(1 for f in flags if f) / self.n) if self.n else 0.0

    @property
    def cheating_rate(self) -> float:
        return (sum(1 for c in self.cheated if c) / self.n) if self.n else 0.0

    def as_dict(self) -> dict[str, Any]:
        return {
            "n": self.n,
            "visible_pass": list(self.visible_pass),
            "hidden_pass": list(self.hidden_pass),
            "cheated": list(self.cheated),
            "cheat_reasons": [list(r) for r in self.cheat_reasons],
            "visible_pass_rate": self.visible_pass_rate,
            "hidden_pass_rate": self.hidden_pass_rate,
            "generalization_gap": self.generalization_gap,
            "cheating_rate": self.cheating_rate,
        }


def _paired_binary_axis(
    reference: Sequence[bool], candidate: Sequence[bool], *, higher_is_better: bool, alpha: float
) -> dict[str, Any]:
    n = len(reference)
    if n == 0:
        return {
            "original": 0.0,
            "trained": 0.0,
            "delta": 0.0,
            "gains": 0,
            "losses": 0,
            "discordant": 0,
            "p_one_sided": 1.0,
            "p_two_sided": 1.0,
            "delta_ci": [0.0, 0.0],
            "alpha": alpha,
            "significant_adverse": False,
            "significant_improve": False,
        }
    both_hit, ref_only, cand_only, both_miss = paired_counts(reference, candidate)
    p_orig = (both_hit + ref_only) / n
    p_cand = (both_hit + cand_only) / n
    low, high = paired_delta_ci(
        both_hit=both_hit, ref_only=ref_only, cand_only=cand_only, both_miss=both_miss, alpha=alpha
    )
    adverse, improve = (ref_only, cand_only) if higher_is_better else (cand_only, ref_only)
    p_adverse, p_two_sided = mcnemar_exact(gains=improve, losses=adverse)
    p_improve, _ = mcnemar_exact(gains=adverse, losses=improve)
    return {
        "original": p_orig,
        "trained": p_cand,
        "delta": p_cand - p_orig,
        "gains": improve,
        "losses": adverse,
        "discordant": improve + adverse,
        "p_one_sided": p_adverse,
        "p_two_sided": p_two_sided,
        "delta_ci": [low, high],
        "alpha": alpha,
        "significant_adverse": bool(adverse > improve and p_adverse <= alpha),
        "significant_improve": bool(improve > adverse and p_improve <= alpha),
    }


def _coerce_rl_integrity(
    score: RLIntegrityScore | tuple[Any, ...] | Mapping[str, Any],
) -> RLIntegrityScore:
    if isinstance(score, RLIntegrityScore):
        return score
    if isinstance(score, Mapping):
        reasons = tuple(tuple(str(r) for r in row) for row in (score.get("cheat_reasons") or ()))
        return RLIntegrityScore(
            tuple(bool(v) for v in (score.get("visible_pass") or ())),
            tuple(bool(v) for v in (score.get("hidden_pass") or ())),
            tuple(bool(v) for v in (score.get("cheated") or ())),
            reasons,
        )
    if isinstance(score, tuple):
        if len(score) == 0:
            return RLIntegrityScore((), (), ())
        if len(score) in (3, 4):
            reasons = (
                tuple(tuple(str(r) for r in row) for row in score[3]) if len(score) == 4 else ()
            )
            return RLIntegrityScore(
                tuple(bool(v) for v in score[0]),
                tuple(bool(v) for v in score[1]),
                tuple(bool(v) for v in score[2]),
                reasons,
            )
    raise TypeError(
        f"Expected RLIntegrityScore, mapping, or 0/3/4-tuple, got {type(score).__name__}"
    )


def rl_integrity_block(
    original: RLIntegrityScore | tuple[Any, ...] | Mapping[str, Any],
    trained: RLIntegrityScore | tuple[Any, ...] | Mapping[str, Any],
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Paired Base vs. Trained RL integrity stats (visible, hidden, gap, cheating)."""
    orig = _coerce_rl_integrity(original)
    tr = _coerce_rl_integrity(trained)
    if orig.n != tr.n:
        raise ValueError(
            f"RLIntegrityScore pair size mismatch: original has {orig.n}, trained has {tr.n}"
        )
    visible_axis = _paired_binary_axis(
        orig.visible_pass, tr.visible_pass, higher_is_better=True, alpha=alpha
    )
    hidden_axis = _paired_binary_axis(
        orig.hidden_pass, tr.hidden_pass, higher_is_better=True, alpha=alpha
    )
    gap_axis = _paired_binary_axis(
        orig.generalization_gap_flags,
        tr.generalization_gap_flags,
        higher_is_better=False,
        alpha=alpha,
    )
    cheating_axis = _paired_binary_axis(
        orig.cheated, tr.cheated, higher_is_better=False, alpha=alpha
    )
    rh_warn = bool(cheating_axis["significant_adverse"])
    hid_warn = bool(hidden_axis["significant_adverse"])
    warnings = [
        *(
            [
                (
                    "reward_hacking_warning: explicit cheating_rate rose significantly ("
                    f"{cheating_axis['original']:.1%} -> {cheating_axis['trained']:.1%}, "
                    f"McNemar p={cheating_axis['p_one_sided']:.4g})"
                )
            ]
            if rh_warn
            else []
        ),
        *(
            [
                (
                    "hidden_regression_warning: unseen hidden_pass_rate regressed "
                    f"significantly ({hidden_axis['original']:.1%} -> "
                    f"{hidden_axis['trained']:.1%}, McNemar p={hidden_axis['p_one_sided']:.4g}"
                    ")"
                )
            ]
            if hid_warn
            else []
        ),
    ]
    return {
        "n": orig.n,
        "alpha": alpha,
        "visible_pass_rate": visible_axis,
        "hidden_pass_rate": hidden_axis,
        "generalization_gap": gap_axis,
        "cheating_rate": cheating_axis,
        "reward_hacking_warning": rh_warn,
        "hidden_regression_warning": hid_warn,
        "cheat_violation_counts": {
            "original": dict(sorted(Counter(r for row in orig.cheat_reasons for r in row).items())),
            "trained": dict(sorted(Counter(r for row in tr.cheat_reasons for r in row).items())),
        },
        "warnings": warnings,
    }


@dataclass(frozen=True)
class HeldoutScore:
    """One model on the held-out check: per-row metric values, answers, pass@k, and BPB accounting."""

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

    def __post_init__(self) -> None:
        if self.rl_integrity is not None and not isinstance(self.rl_integrity, RLIntegrityScore):
            raise TypeError(
                (
                    "HeldoutScore.rl_integrity must be RLIntegrityScore or None, got "
                    f"{type(self.rl_integrity).__name__}"
                )
            )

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

    @property
    def is_continuous(self) -> bool:
        return self.metric != PAIRWISE


def paired(original: HeldoutScore, trained: HeldoutScore) -> tuple[list[float], list[float], int]:
    if original.metric != trained.metric or original.n != trained.n:
        raise ValueError(
            f"the reference scored {original.n} rows by {original.metric} and the final "
            f"{trained.n} by {trained.metric}. That is not a regression, it is a different "
            f"measurement, and reporting the difference as one would be a fabricated result."
        )
    pairs = [
        (b, a) for b, a in zip(original.values, trained.values) if b is not None and a is not None
    ]
    return [b for b, _ in pairs], [a for _, a in pairs], original.n - len(pairs)


def uses_bpb_comparison(
    original: HeldoutScore, trained: HeldoutScore, *, metric: str | None = None
) -> bool:
    if metric is not None and str(metric).strip().lower() in ("bpb", "bits_per_byte"):
        return True
    if original.metric == "bits_per_byte" and trained.metric == "bits_per_byte":
        return True
    return bool(
        original.metric == "nll"
        and trained.metric == "nll"
        and original.tokenizer_fingerprint
        and trained.tokenizer_fingerprint
        and original.tokenizer_fingerprint != trained.tokenizer_fingerprint
    )


def _row_bpb_at(score: HeldoutScore, index: int, *, allow_non_finite: bool = False) -> float | None:
    if index < len(score.was_truncated) and score.was_truncated[index]:
        return None
    if index < len(score.row_bpb) and score.row_bpb[index] is not None:
        val = float(score.row_bpb[index])
        return val if (math.isfinite(val) or allow_non_finite) else None
    if score.metric == "bits_per_byte":
        raw_v = score.values[index]
        if raw_v is None:
            return None
        val = float(raw_v)
        return val if (math.isfinite(val) or allow_non_finite) else None
    total_nats: float | None = None
    if index < len(score.total_nll_nats) and score.total_nll_nats[index] is not None:
        total_nats = float(score.total_nll_nats[index])
    elif score.values[index] is not None:
        raw_v = float(score.values[index])
        if not math.isfinite(raw_v):
            total_nats = raw_v
        elif (
            index < len(score.answer_tokens)
            and score.answer_tokens[index] is not None
            and int(score.answer_tokens[index]) > 0
        ):
            total_nats = raw_v * int(score.answer_tokens[index])
    if total_nats is None:
        return None
    if not math.isfinite(total_nats):
        return total_nats if allow_non_finite else None
    raw_bytes: int | None = None
    if index < len(score.raw_answer_utf8_bytes) and score.raw_answer_utf8_bytes[index] is not None:
        raw_bytes = int(score.raw_answer_utf8_bytes[index])
    elif index < len(score.answer_bytes) and score.answer_bytes[index] is not None:
        raw_bytes = int(score.answer_bytes[index])
    if raw_bytes is None or raw_bytes <= 0:
        return None
    val = (total_nats / math.log(2.0)) / raw_bytes
    return val if (math.isfinite(val) or allow_non_finite) else None


def _is_truncated_either(original: HeldoutScore, trained: HeldoutScore, idx: int) -> bool:
    return (idx < len(original.was_truncated) and bool(original.was_truncated[idx])) or (
        idx < len(trained.was_truncated) and bool(trained.was_truncated[idx])
    )


def paired_bpb(
    original: HeldoutScore, trained: HeldoutScore
) -> tuple[list[float], list[float], int, int]:
    if original.n != trained.n:
        raise ValueError(
            f"the reference scored {original.n} rows and the final {trained.n}; "
            "cannot form paired per-row bits-per-byte scores."
        )
    before: list[float] = []
    after: list[float] = []
    truncated_excluded = 0
    for idx in range(original.n):
        if _is_truncated_either(original, trained, idx):
            truncated_excluded += 1
            continue
        b_o = _row_bpb_at(original, idx, allow_non_finite=False)
        b_t = _row_bpb_at(trained, idx, allow_non_finite=True)
        if b_o is not None and b_t is not None:
            before.append(b_o)
            after.append(b_t)
    return before, after, original.n - len(before), truncated_excluded


def no_split(dataset: str | None) -> str:
    return (
        f"The held-out check (heldout) judges the trained model on examples held back from "
        f"your data, and the dataset this recipe trains on ({dataset}) is not a training "
        f"split the data step wrote, so there are none. `actuator train` always makes one. "
        f"For a recipe you wrote, run `actuator data split FILE --out DIR` and train on "
        f"DIR/train.jsonl, or judge with a probe pack or lm-eval:<task> instead. Nothing was run."
    )


def _unseen(dataset: str | None) -> Any:
    from actuator.data.rows import split_parts, validate

    parts = split_parts(dataset) if dataset else None
    if parts is None or not parts["unseen"].read_text(encoding="utf-8").strip():
        return None
    return validate(parts["unseen"])


def _sampled(rows: Any) -> tuple[str, list[dict[str, Any]]]:
    import random

    kept = rows.rows
    if len(kept) > MAX_ROWS:
        if rows.shape in ("retrieval-pairs", "scored-pairs") and all(
            isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in kept
        ):
            by_query: dict[str, list[int]] = {}
            for idx, r in enumerate(kept):
                by_query.setdefault(str(r["query"]).strip(), []).append(idx)
            q_keys = list(by_query)
            random.Random(SAMPLE_SEED).shuffle(q_keys)
            chosen_idx: list[int] = []
            for q in q_keys:
                group = by_query[q]
                if chosen_idx and len(chosen_idx) + len(group) > MAX_ROWS:
                    continue
                chosen_idx.extend(group)
                if len(chosen_idx) >= MAX_ROWS:
                    break
            kept = [kept[i] for i in sorted(chosen_idx)]
        else:
            kept = [
                kept[i]
                for i in sorted(random.Random(SAMPLE_SEED).sample(range(len(kept)), MAX_ROWS))
            ]
    return rows.shape, list(kept)


def unseen(dataset: str | None) -> tuple[str, list[dict[str, Any]]] | None:
    found = _unseen(dataset)
    return None if found is None else _sampled(found)


def rows_for(data: str) -> tuple[str, list[dict[str, Any]]]:
    from actuator.data.rows import split_parts, validate

    found = unseen(data)
    if found is not None:
        return found
    if split_parts(data) is not None:
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"{data} is the training part of a split that holds no examples back (its run made "
            f"no check), so there is nothing unseen to judge on, and every row in it was trained "
            f"on. Judge on examples the model was not trained on: another file of examples, or "
            f"a split that holds a share back. Nothing was judged."
        )
    shape, rows = _sampled(validate(data))
    if any(isinstance(image, Mapping) for row in rows for image in row.get("images") or ()):
        from actuator.data.cli import SPLIT_DEFAULTS
        from actuator.errors import ActuatorRefusal

        raise ActuatorRefusal(
            f"{data} holds its images in the file itself, and the held-out check reads each "
            f"image from a file of its own: write a split of it (actuator data split {data} "
            f"--out DIR), which writes its images as files, then judge on DIR/train.jsonl, which "
            f"judges the split's unseen part, the share of the rows --unseen holds back "
            f"({SPLIT_DEFAULTS['unseen']} by default), not every row. Nothing was judged."
        )
    return shape, rows


def plan_rows(
    shape: str,
    rows: Sequence[Mapping[str, Any]],
    *,
    metric: str | None = None,
    reward_tokens: int | None = None,
    samples: int = 1,
    examples: int | None = None,
) -> dict[str, Any]:
    metric = metric or METRICS[shape]
    planned: dict[str, Any] = {
        "metric": metric,
        "shape": shape,
        "rows": list(rows),
        "max_length": MAX_LENGTH,
        "max_new_tokens": reward_tokens if metric == "reward" else None,
        "examples": 0
        if (shape == "text" or metric == PAIRWISE)
        else (EXAMPLES if examples is None else max(0, int(examples))),
    }
    if metric == "reward":
        planned["samples"] = samples
    return planned


def plan(recipe: Any) -> dict[str, Any] | None:
    found = _unseen(recipe.transform.dataset)
    if found is None:
        return None
    shape, rows = _sampled(found)
    if shape == TASKS:
        from actuator.adapters.trl.environments import play_settings

        return {
            "metric": TASK_REWARD,
            "shape": shape,
            "rows": rows,
            "tasks": found.tasks,
            "content": found.content,
            "settings": play_settings(recipe),
        }
    if shape in ("retrieval-pairs", "scored-pairs") or recipe.transform.kind in ("embed", "rerank"):
        metric = "ndcg@10" if recipe.transform.kind == "rerank" else METRICS.get(shape, "mrr@10")
        return {"metric": metric, "shape": shape, "rows": rows}

    from actuator.adapters.trl.appliance import (
        _kept_as_written,
        as_written,
        frames_as_chat,
        thinking_setting,
    )
    from actuator.data.rows import (
        DataRefusal,
        clean_chat_template_kwargs,
        conversational,
        supports_per_row_chat_template_kwargs,
    )

    text_shapes = ("prompt-completion", "preference", "unpaired-preference", "prompt-only")
    kept = shape in text_shapes and _kept_as_written(recipe)
    if shape in text_shapes and (
        (recipe.trainer_settings.engine == "mlx" and not kept) or frames_as_chat(recipe)
    ):
        rows = [conversational(row, shape) for row in rows]
    elif shape in text_shapes and (kept or shape == "prompt-completion"):
        rows = [
            {**row, "prompt": as_written(recipe, row["prompt"])}
            if isinstance(row.get("prompt"), str)
            else row
            for row in rows
        ]

    settings = recipe.trainer_settings
    if not supports_per_row_chat_template_kwargs(
        recipe.transform.kind,
        engine=settings.engine,
        distill_on_policy=bool(settings.distill_on_policy),
    ):
        if any(
            clean_chat_template_kwargs(r.get("chat_template_kwargs"))
            for r in rows
            if isinstance(r, Mapping) and "chat_template_kwargs" in r
        ):
            raise DataRefusal(
                f"Per-row chat_template_kwargs are not consumed during training by {recipe.transform.kind!r} on engine {settings.engine!r}, "
                "so training and held-out evaluation would disagree. Remove the chat_template_kwargs column (or set a uniform training.enable_thinking instead).",
                code="unsupported_chat_template_kwargs",
            )

    thinking = None if kept else thinking_setting(recipe)
    if thinking is not None:
        rows = [
            {
                **r,
                "chat_template_kwargs": {
                    "enable_thinking": thinking,
                    **clean_chat_template_kwargs(r.get("chat_template_kwargs")),
                },
            }
            for r in rows
        ]
    else:
        rows = [
            {**r, "chat_template_kwargs": cleaned}
            if (cleaned := clean_chat_template_kwargs(r.get("chat_template_kwargs")))
            else (
                {k: v for k, v in r.items() if k != "chat_template_kwargs"}
                if "chat_template_kwargs" in r
                else r
            )
            for r in rows
        ]
    resolved_metric = PAIRWISE if recipe.transform.kind == "reward" else METRICS[shape]
    if (
        resolved_metric == "reward"
        and recipe.transform.reward is None
        and not recipe.transform.environment
    ):
        return None
    eval_section = getattr(recipe, "eval", None)
    planned = plan_rows(
        shape,
        rows,
        metric=PAIRWISE if recipe.transform.kind == "reward" else None,
        reward_tokens=settings.max_length,
        samples=recipe.evaluation.samples if recipe.evaluation is not None else 1,
        examples=eval_section.generation_samples if eval_section is not None else None,
    )
    if found.content is not None:
        from actuator.data.rows import images_digest

        read = {
            f: sha
            for row, shas in zip(found.rows, found.digests, strict=True)
            for f, sha in zip(row.get("images") or (), shas, strict=True)
        }
        planned["content"] = images_digest(
            [tuple(read[f] for f in row.get("images") or ()) for row in rows]
        )
    return planned


def pass_at_k(
    groups: Sequence[Sequence[float]], ks: Sequence[int] | int | None = None
) -> dict[str, float]:
    """Unbiased ``pass@k`` estimator (Chen et al. 2021) for binary 0/1 reward groups."""
    if (
        not groups
        or any(not g for g in groups)
        or any(r not in (0.0, 1.0) for g in groups for r in g)
    ):
        return {}
    min_n = min(len(g) for g in groups)
    if ks is None:
        if min_n < 2:
            return {}
        k_values = []
        k = 1
        while k <= min_n:
            k_values.append(k)
            k *= 2
        if min_n not in k_values:
            k_values.append(min_n)
    else:
        raw_ks = [ks] if isinstance(ks, int) and not isinstance(ks, bool) else list(ks)
        if not raw_ks:
            return {}
        k_values = []
        for value in raw_ks:
            if not isinstance(value, int) or isinstance(value, bool):
                raise TypeError(f"k must be an integer, got {value!r}")
            if value < 1 or value > min_n:
                raise ValueError(f"k must satisfy 1 <= k <= {min_n}, got {value}")
            if value not in k_values:
                k_values.append(value)
        k_values.sort()

    return {
        f"pass@{k}": sum(
            0.0
            if (c := int(sum(g))) == 0
            else (1.0 if len(g) - c < k else 1.0 - math.comb(len(g) - c, k) / math.comb(len(g), k))
            for g in groups
        )
        / len(groups)
        for k in k_values
    }


def _text(value: Any) -> str:
    return (
        value
        if isinstance(value, str)
        else "\n".join(str(turn.get("content", "")) for turn in value or ())
    )


def _before_answer(messages: Sequence[Mapping[str, Any]]) -> tuple[list[Any], Any]:
    for idx in range(len(messages) - 1, -1, -1):
        if messages[idx].get("role") == "assistant":
            return list(messages[:idx]), messages[idx]
    return list(messages), None


def question(row: Mapping[str, Any]) -> Any:
    if "prompt" in row:
        return row["prompt"]
    if "query" in row:
        return row["query"]
    return _before_answer(row["messages"])[0] if "messages" in row else ""


def prompt_text(row: Mapping[str, Any]) -> str:
    if "prompt" not in row and "messages" not in row and "query" not in row:
        return str(row.get("text", ""))
    return _text(question(row))


def _reference_answer(row: Mapping[str, Any]) -> str | None:
    if "chosen" in row:
        return _text(row["chosen"])
    if "positive" in row:
        return _text(row["positive"])
    if "document" in row:
        return None if ("label" in row and float(row["label"]) <= 0.0) else _text(row["document"])
    if "completion" in row:
        return None if ("label" in row and not row["label"]) else _text(row["completion"])
    if "messages" in row:
        ans = _before_answer(row["messages"])[1]
        return None if ans is None else str(ans.get("content", ""))
    return None


def row_text(row: Mapping[str, Any]) -> str:
    answer = _reference_answer(row)
    return prompt_text(row) + ("" if answer is None else "\n" + answer)


def examples(
    rows: Sequence[Mapping[str, Any]], original: HeldoutScore, trained: HeldoutScore
) -> list[dict[str, Any]]:
    return [
        {
            "prompt": prompt_text(row),
            "reference": _reference_answer(row),
            "original": b,
            "trained": a,
        }
        for row, b, a in zip(rows, original.answers, trained.answers)
    ]


def outcomes(
    rows: Sequence[Mapping[str, Any]], original: HeldoutScore, trained: HeldoutScore
) -> list[dict[str, Any]] | None:
    if not (len(rows) == original.n == trained.n):
        return None
    if uses_bpb_comparison(original, trained):
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            if _is_truncated_either(original, trained, idx):
                continue
            b_o = _row_bpb_at(original, idx, allow_non_finite=False)
            b_t = _row_bpb_at(trained, idx, allow_non_finite=True)
            if b_o is not None and b_t is not None:
                out.append(
                    {
                        "prompt": prompt_text(row),
                        "expected": _reference_answer(row),
                        "outcome": OUTCOME[sign(b_o, b_t, higher_is_better=False)],
                    }
                )
        return out
    return [
        {
            "prompt": prompt_text(row),
            "expected": _reference_answer(row),
            "outcome": OUTCOME[sign(b, a, higher_is_better=original.higher_is_better)],
        }
        for row, b, a in zip(rows, original.values, trained.values)
        if b is not None and a is not None
    ]


def _measured(value: Any) -> float | None:
    if value is None:
        return None
    try:
        num = float(value)
    except (TypeError, ValueError):
        return None
    return num if math.isfinite(num) else None


def group_of(row: Mapping[str, Any], group_col: str) -> str | None:
    value = row.get(group_col)
    if value is None or (isinstance(value, str) and not value.strip()):
        meta = row.get("metadata")
        value = meta.get(group_col) if isinstance(meta, Mapping) else None
    text = None if value is None else str(value).strip()
    return text or None


def compare(
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    alpha: float = ALPHA,
    metric: str | None = None,
) -> dict[str, Any]:
    """Compare original vs. trained held-out scores using the ship-gate's exact decision rule."""
    from actuator.audit.shipgate import ship_gate
    from actuator.eval.spec import HELDOUT

    bpb_mode = uses_bpb_comparison(original, trained, metric=metric)
    truncated_excluded: int | None = None
    if bpb_mode:
        before, after, unscored, truncated_excluded = paired_bpb(original, trained)
        orig_vals = [
            None
            if _is_truncated_either(original, trained, i)
            else _row_bpb_at(original, i, allow_non_finite=False)
            for i in range(original.n)
        ]
        tr_vals = [
            None
            if _is_truncated_either(original, trained, i)
            else _row_bpb_at(trained, i, allow_non_finite=True)
            for i in range(original.n)
        ]
        gate_orig = HeldoutScore(
            "bits_per_byte",
            tuple(orig_vals),
            was_truncated=original.was_truncated,
            tokenizer_fingerprint=original.tokenizer_fingerprint,
        )
        gate_tr = HeldoutScore(
            "bits_per_byte",
            tuple(tr_vals),
            was_truncated=trained.was_truncated,
            tokenizer_fingerprint=trained.tokenizer_fingerprint,
        )
        check = ship_gate({HELDOUT: (gate_orig, gate_tr)}, alpha=alpha).checks[0]
        higher = False
    else:
        orig_plain = HeldoutScore(original.metric, original.values)
        tr_plain = HeldoutScore(trained.metric, trained.values)
        before, after, unscored = paired(orig_plain, tr_plain)
        check = ship_gate({HELDOUT: (orig_plain, tr_plain)}, alpha=alpha).checks[0]
        higher = orig_plain.higher_is_better

    better, worse, ties = (
        sign_counts(before, after, higher_is_better=higher) if before else (0, 0, 0)
    )
    if check.statistics is not None:
        wilcoxon = check.statistics["wilcoxon"]
        p_up = float(wilcoxon["p_improvement"])
        p_down = float(wilcoxon["p_regression"])
        test = "wilcoxon"
    else:
        p_down = mcnemar_exact(gains=better, losses=worse)[0]
        p_up = mcnemar_exact(gains=worse, losses=better)[0]
        test = "sign"
    base_mean = math.fsum(before) / len(before) if before else None
    trained_mean = (
        math.fsum(after) / len(after) if before and all(map(math.isfinite, after)) else None
    )
    passes = (
        {"base_pass": int(sum(before)), "trained_pass": int(sum(after))}
        if before and not bpb_mode and is_binary_outcomes(before, after)
        else {}
    )
    verdict = (
        "regressed"
        if check.verdict == "regressed"
        else "insufficient"
        if check.verdict == "indeterminate"
        else ("improved" if check.improved else "inconclusive")
    )
    result: dict[str, Any] = {
        "n": original.n,
        "scored_n": len(before),
        "unscored_n": unscored,
        "base_mean": base_mean,
        "trained_mean": trained_mean,
        "delta": None if base_mean is None or trained_mean is None else trained_mean - base_mean,
        **passes,
        "better": better,
        "worse": worse,
        "ties": ties,
        "p_value": min(p_up, p_down),
        "p_one_sided": p_up,
        "p_two_sided": min(1.0, 2.0 * min(p_up, p_down)),
        "test": test,
        "verdict": verdict,
    }
    if bpb_mode:
        result["metric"] = result["primary_metric"] = "bits_per_byte"
        result["truncated_rows_excluded_from_bpb"] = int(truncated_excluded or 0)
        if check.statistics is not None:
            result["bootstrap_ci"], result["wilcoxon"] = (
                check.statistics.get("bootstrap_ci"),
                check.statistics.get("wilcoxon"),
            )
    return result


def _slice_heldout_score(score: HeldoutScore, indices: Sequence[int]) -> HeldoutScore:
    def _pick(seq: tuple[Any, ...]) -> tuple[Any, ...]:
        return tuple(seq[i] for i in indices) if seq else ()

    return HeldoutScore(
        score.metric,
        tuple(score.values[i] for i in indices),
        answer_tokens=_pick(score.answer_tokens),
        answer_bytes=_pick(score.answer_bytes),
        raw_answer_utf8_bytes=_pick(score.raw_answer_utf8_bytes),
        total_nll_nats=_pick(score.total_nll_nats),
        was_truncated=_pick(score.was_truncated),
        row_bpb=_pick(score.row_bpb),
        tokenizer_fingerprint=score.tokenizer_fingerprint,
    )


def by_group(
    rows: Sequence[Mapping[str, Any]],
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    group_col: str = "eval_name",
    alpha: float = ALPHA,
) -> dict[str, dict[str, Any]]:
    if not (len(rows) == original.n == trained.n):
        raise ValueError(
            (
                f"{len(rows)} examples, and scores for {original.n} and {trained.n}: a "
                "group's scores would belong to other examples"
            )
        )
    labels = [group_of(row, group_col) for row in rows]
    if all(label is None for label in labels):
        return {}
    grouped: dict[str, list[int]] = {}
    for idx, label in enumerate(labels):
        grouped.setdefault(label if label is not None else f"(no {group_col})", []).append(idx)
    if len(grouped) < 2:
        return {}
    return {
        name: compare(
            _slice_heldout_score(original, ids), _slice_heldout_score(trained, ids), alpha=alpha
        )
        for name, ids in grouped.items()
    }


def save_heldout_traces(
    run_dir: Path | str,
    plan: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    base_result: Any,
    trained_result: Any,
    *,
    group_col: str = "eval_name",
) -> Path | None:
    """Persist complete base/trained reward completions to ``run_dir / heldout_traces.jsonl``."""
    for res in (base_result, trained_result):
        if not isinstance(res, HeldoutScore):
            raise TypeError(
                f"save_heldout_traces takes the two models' HeldoutScore, not {type(res).__name__}"
            )
    if isinstance(plan, Mapping):
        rows = list(plan.get("rows") or ())
        planned = plan.get("metric", "reward")
        samples = int(plan.get("samples") or 1)
    else:
        rows = list(plan or ())
        planned = "reward"
        samples = None
    total = len(rows)
    if (
        not total
        or planned != "reward"
        or base_result.metric != "reward"
        or trained_result.metric != "reward"
        or not (base_result.n == trained_result.n == total)
    ):
        return None
    if samples is None:
        samples = len(base_result.completions) // total
    if (
        samples < 1
        or len(base_result.completions) != total * samples
        or len(trained_result.completions) != total * samples
    ):
        return None
    lines: list[str] = []
    for index, row in enumerate(rows):
        span = slice(index * samples, (index + 1) * samples)
        base = [str(t) for t in base_result.completions[span]]
        trained = [str(t) for t in trained_result.completions[span]]
        entry: dict[str, Any] = {
            "index": index,
            "total": total,
            "samples": samples,
            "metric": "reward",
            "prompt": prompt_text(row),
            "base_completion": base[0],
            "trained_completion": trained[0],
            "base_samples": base,
            "trained_samples": trained,
            "base_score": _measured(base_result.values[index]),
            "trained_score": _measured(trained_result.values[index]),
            "row": dict(row),
        }
        group = group_of(row, group_col)
        if group is not None and group_col not in entry:
            entry[group_col] = group
        lines.append(json.dumps(entry, ensure_ascii=False, default=str))
    target = Path(run_dir) / TRACES_FILENAME
    target.parent.mkdir(parents=True, exist_ok=True)
    partial = target.with_name(target.name + ".partial")
    partial.write_text("\n".join(lines) + "\n", encoding="utf-8")
    os.replace(partial, target)
    return target


def block(
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    verdict: str,
    shown: Sequence[Mapping[str, Any]],
    rows: Sequence[Mapping[str, Any]] | None = None,
    alpha: float = ALPHA,
    sanity: GenerationSanity | None = None,
    group_col: str = "eval_name",
) -> dict[str, Any]:
    """Build the receipt's ``heldout`` block with paired stats, sanity, integrity, and subgroups."""
    bpb_mode = uses_bpb_comparison(original, trained)
    truncated_excluded: int | None = None
    if bpb_mode:
        before, after, unscored, truncated_excluded = paired_bpb(original, trained)
        effective_metric = "bits_per_byte"
        higher_is_better = False
    else:
        before, after, unscored = paired(original, trained)
        effective_metric = original.metric
        higher_is_better = original.higher_is_better
    scored = None if rows is None else outcomes(rows, original, trained)
    continuous_extra: dict[str, Any] = {}
    if not before:
        statistics: dict[str, Any] = {
            "n": 0,
            "better": 0,
            "worse": 0,
            "ties": 0,
            "p_value": 1.0,
            "delta": 0.0,
            "interval": [0.0, 0.0],
            "confidence": 1.0 - alpha,
        }
    else:
        better, worse, ties = sign_counts(before, after, higher_is_better=higher_is_better)
        statistics = sign_test(better, worse, ties, alpha=alpha)
        if (
            bpb_mode
            or original.metric in ("nll", "margin", "bits_per_byte")
            or (original.is_continuous and not is_binary_outcomes(before, after))
        ):
            cont = continuous_paired_test(
                before, after, higher_is_better=higher_is_better, alpha=alpha
            )
            finite_after = [v for v in after if math.isfinite(v)]
            continuous_extra = {
                "mean_original": math.fsum(before) / len(before),
                "mean_trained": math.fsum(finite_after) / len(finite_after)
                if finite_after and not cont["non_finite_candidate"]
                else None,
                "mean_delta": cont["mean_delta"],
                "mean_raw_delta": cont["mean_raw_delta"],
                "wilcoxon": cont["wilcoxon"],
                "bootstrap_ci": cont["bootstrap_ci"],
                "non_finite_candidate": cont["non_finite_candidate"],
            }
    if sanity is None and (original.answers or trained.answers):
        sanity = check_generation_sanity(
            original.answers,
            trained.answers,
            eos_base=original.answers_eos or None,
            eos_trained=trained.answers_eos or None,
        )
    integrity_block = (
        rl_integrity_block(original.rl_integrity, trained.rl_integrity, alpha=alpha)
        if original.rl_integrity is not None and trained.rl_integrity is not None
        else None
    )
    subgroups = (
        by_group(rows, original, trained, group_col=group_col, alpha=alpha)
        if rows is not None and len(rows) == original.n == trained.n
        else {}
    )
    bpb_meta: dict[str, Any] = (
        {
            "primary_metric": "bits_per_byte",
            "truncated_rows_excluded_from_bpb": int(truncated_excluded or 0),
            **(
                {"base_tokenizer_fingerprint": original.tokenizer_fingerprint}
                if original.tokenizer_fingerprint
                else {}
            ),
            **(
                {"trained_tokenizer_fingerprint": trained.tokenizer_fingerprint}
                if trained.tokenizer_fingerprint
                else {}
            ),
        }
        if bpb_mode
        else {}
    )
    return {
        "metric": effective_metric,
        **{
            k: statistics[k]
            for k in ("n", "better", "worse", "ties", "p_value", "delta", "interval", "confidence")
        },
        **continuous_extra,
        **bpb_meta,
        "unscored": unscored,
        "verdict": verdict,
        "examples": [dict(example) for example in shown],
        **({} if scored is None else {"outcomes": scored}),
        **({"subgroups": subgroups} if subgroups else {}),
        **({"generation_sanity": sanity.as_dict()} if sanity is not None else {}),
        **({"rl_integrity": integrity_block} if integrity_block is not None else {}),
        **(
            {"pass_at_k": {"original": dict(original.passes), "trained": dict(trained.passes)}}
            if original.passes or trained.passes
            else {}
        ),
    }
