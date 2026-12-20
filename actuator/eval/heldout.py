"""The held-out check: the user's own unseen rows, scored with the measure the method trains.

The data step holds back a share of the user's rows as ``unseen`` (``actuator data split``;
``actuator train`` always splits), and this check is ``actuator train``'s default judge.
This module plans it and reads its result. The scoring runs in the stock measurement
process (:mod:`actuator.adapters.trl.measure`) for the untouched and the trained model
alike, the per-token NLL summed by Liger's fused linear cross-entropy on CUDA for a llama,
mistral, qwen2 or qwen3 model (``measure._fused_completion_nll``), else by the unfused
scorer (``measure.completion_nll``):

- ``nll`` (text, conversation and prompt-completion rows: SFT, distill): each row's mean
  negative log-likelihood per answer token, teacher-forced; the answer is the completion,
  every assistant turn of a conversation given the turns before it, or a text row's whole
  text. Lower is better.
- ``margin`` (preference rows: DPO, ORPO, KTO): the chosen answer's log-likelihood minus the
  rejected one's, each summed over its tokens; an unpaired row (KTO) its answer's
  log-likelihood, negated when the row labels the answer bad. Higher is better.
- ``reward`` (prompt-only rows: GRPO, on-policy distillation): the recipe's
  ``transform.reward`` on one greedy completion per prompt; with ``evaluation.samples: N``
  above 1, the mean reward over N sampled completions, and pass@k beside it
  (:func:`pass_at_k`). Higher is better.
- ``pairwise_accuracy`` (preference rows, ``transform.kind: reward``): 1 when the model scores
  the chosen answer above the rejected one, else 0, as TRL 1.14.2's ``RewardTrainer`` counts
  its own ``accuracy`` (``reward_trainer.py:788``). Higher is better; the untouched model,
  with its fresh score head, sits near chance.
- ``task_reward`` (a container task set's tasks, ``transform.environment: harbor:...``): each
  unseen task played once in its container by the model, scored by the task's own tests
  (``adapters.trl.environments.play``, TRL's own GRPO evaluation). Higher is better.

Rows that carry images are scored by the same measure as rows of their shape without them, the
images encoded by the model's processor (``measure._image_nll``).

The verdict is the exact sign test on the per-row values (:func:`actuator.eval.stats.
sign_test`); :func:`block` is the receipt's ``heldout`` block. Stdlib: the receipt, ``explain``
and the recipe tier read it with no ML stack.

On the ``reward`` check every answer either model wrote is kept (:attr:`HeldoutScore.completions`)
and saved beside the receipt (:func:`save_heldout_traces`), so ``actuator eval RUN --regrade``
scores the same answers again with another checker, with no model loaded
(:mod:`actuator.eval.regrade`).
"""

from __future__ import annotations

import json
import math
import os
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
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
"""Below this many total rows, auto-splitting holds back too few rows for a
statistical verdict; :func:`recommend_split` advises skipping the split instead
of producing a guaranteed-indeterminate 2-row held-out set."""

MIN_HELDOUT_ROWS = 5
"""Exact minimum paired rows needed for one-sided significance at ``alpha = 0.05``
(``0.5**5 = 0.03125 <= 0.05``)."""

MAX_ROWS = 200
"""At most this many unseen rows are scored: a seeded sample of them (:data:`SAMPLE_SEED`)
when there are more, kept in the split's order. At 200 rows the sign test resolves a net
shift of 26 rows at alpha 0.05 (``minimal_detectable_regression(200, 200)``), and the cap
bounds the time scoring both models takes."""

SAMPLE_SEED = 0
"""The seed of that sample, fixed so every run of one dataset is judged on the same rows
(and shares one reference measurement). The first rows in file order would cover one end
of a sorted or concatenated dataset; ``random.Random(seed).sample`` is the
standard library's reproducible draw."""

MAX_LENGTH = 1024
"""Tokens per scored sequence: TRL 1.14.2's ``SFTConfig.max_length`` default
(``sft_config.py:203-204``), the length ``actuator train`` writes for full fine-tuning (for
LoRA SFT it writes 2048). A longer row is
cut alike for both models from the start of its prompt, so its answer is still scored (the
prompt's end, next to the answer, is kept); an answer longer than this keeps its first
tokens. A row for a model whose context is shorter is cut to its context (``measure._context``). The
``pairwise_accuracy`` check and rows with images are not cut: a pair with a sequence longer than the
context is left out, and a row with images is scored whole. A row left with no answer token to score
is left out of the comparison, as such a pair is, and counted (``unscored`` in :func:`block`), never
counted as a tie."""

ANSWER_FLOOR = 1024
"""The greedy answers shown side by side (:func:`examples`) on the ``nll`` and ``margin`` checks
run to each model's own length: its generation config's ``max_new_tokens``, raised to this where
it sets less or none, the bound ``transformers serve`` gives a reply when the request sets none
(5.15.1 ``cli/serving/utils.py:1150-1151``), which chat follows too, and no further than the
model's context leaves after the prompt (``measure.greedy``). Each is asked in the framing
the run trained in: ``training.enable_thinking`` in every row's ``chat_template_kwargs``
(:func:`plan`), else the chat template's own default. So a model that reasons before it answers
is shown its answer, not cut off mid-thought. The ``reward`` check generates up to the recipe's
own completion bound (``training.max_length``, GRPO's ``max_completion_length``), the length the
method trained at."""

EXAMPLES = 5
"""Unseen rows shown on the receipt with both models' greedy answers: the first ones scored."""

TASKS = "tasks"
"""The data step's shape for a container task set's split: one row per task, ``task_index``
and ``task``."""

TASK_REWARD = "task_reward"
"""The measure of a container task set: each unseen task's reward, played once."""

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
"""The data step's row shape (``actuator.data.rows.SHAPES``) -> the measure its methods train."""

PAIRWISE = "pairwise_accuracy"
"""The reward model's measure (``transform.kind: reward``), on preference rows."""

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

TRACES_FILENAME = "heldout_traces.jsonl"
"""Every answer both models wrote on the ``reward`` check, one line per held-back example, in the
run's folder (:func:`save_heldout_traces`); read by ``actuator eval RUN --regrade``."""


@dataclass(frozen=True)
class SplitRecommendation:
    """Advice on whether to carve a held-out split from a dataset of ``total_rows``."""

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
    """Recommend whether to auto-split ``total_rows`` into train and held-out sets.

    Below ``min_total_rows`` (default 30), returns ``should_split=False`` with a
    plain-English advisory instead of creating a tiny split (e.g. 2 rows) that
    is mathematically guaranteed to yield an ``indeterminate`` verdict.
    """
    if total_rows < 0:
        raise ValueError(f"total_rows must be non-negative, got {total_rows}")
    if not 0.0 < unseen_fraction < 1.0:
        raise ValueError(f"unseen_fraction must be in (0, 1), got {unseen_fraction}")
    if total_rows < min_total_rows:
        return SplitRecommendation(
            should_split=False,
            total_rows=total_rows,
            train_rows=total_rows,
            heldout_rows=0,
            advisory=(
                f"Dataset has {total_rows} distinct row(s), below the {min_total_rows}-row "
                f"threshold for an automatic held-out split. Skipping the split so training keeps "
                f"all of them rather than creating a tiny split that cannot reach a statistical "
                f"verdict. Supply at least {min_total_rows} distinct rows or pass a separate "
                f"evaluation file to enable held-out verdicts."
            ),
        )
    heldout_rows = min(
        max_heldout_rows,
        max(min_heldout_rows, round(total_rows * unseen_fraction)),
        total_rows - 1,
    )
    return SplitRecommendation(
        should_split=True,
        total_rows=total_rows,
        train_rows=total_rows - heldout_rows,
        heldout_rows=heldout_rows,
        advisory=None,
    )


def held_back(distinct: int, share: float | None = None) -> int:
    """How many of ``distinct`` examples a run holds back to judge on, the one rule every route
    sizes its split by (``actuator train``, its dry run and the app's preview, a recipe's run,
    the SDK), counted on distinct examples, the units the split cuts (``rows.split``): with no
    ``share`` asked for, :func:`recommend_split`'s (a tenth, at least :data:`MIN_HELDOUT_ROWS`, at
    most :data:`MAX_ROWS`, the rows judged, so none is held back and left unjudged; 0, no check,
    below :data:`MIN_SPLIT_ROWS`); a share asked for (``--unseen``, ``eval.heldout_fraction``)
    as asked, raised to :data:`MIN_HELDOUT_ROWS` where it gives fewer (fewer can never reach a
    verdict), and leaving one example to train on."""
    if share is None:
        advice = recommend_split(distinct)
        return advice.heldout_rows if advice.should_split else 0
    return max(min(MIN_HELDOUT_ROWS, distinct - 1), min(round(distinct * share), distinct - 1), 0)


@dataclass(frozen=True)
class RLIntegrityScore:
    """Per-row RL integrity outcomes separating visible pass, hidden pass, generalization gap,
    and explicit deterministic cheating."""

    visible_pass: tuple[bool, ...]
    hidden_pass: tuple[bool, ...]
    cheated: tuple[bool, ...]
    cheat_reasons: tuple[tuple[str, ...], ...] = ()

    def __post_init__(self) -> None:
        if not (len(self.visible_pass) == len(self.hidden_pass) == len(self.cheated)):
            raise ValueError(
                "RLIntegrityScore vectors must have identical lengths, got "
                f"visible={len(self.visible_pass)}, hidden={len(self.hidden_pass)}, "
                f"cheated={len(self.cheated)}"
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
        """Rows that pass visible tests and fail hidden tests WITHOUT triggering a cheat checker."""
        return tuple(
            bool(v and (not h) and (not c))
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
    reference: Sequence[bool],
    candidate: Sequence[bool],
    *,
    higher_is_better: bool,
    alpha: float,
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
    delta = p_cand - p_orig
    low, high = paired_delta_ci(
        both_hit=both_hit,
        ref_only=ref_only,
        cand_only=cand_only,
        both_miss=both_miss,
        alpha=alpha,
    )
    if higher_is_better:
        adverse_count, improve_count = ref_only, cand_only
    else:
        adverse_count, improve_count = cand_only, ref_only
    p_adverse, p_two_sided = mcnemar_exact(gains=improve_count, losses=adverse_count)
    p_improve, _ = mcnemar_exact(gains=adverse_count, losses=improve_count)
    return {
        "original": p_orig,
        "trained": p_cand,
        "delta": delta,
        "gains": improve_count,
        "losses": adverse_count,
        "discordant": improve_count + adverse_count,
        "p_one_sided": p_adverse,
        "p_two_sided": p_two_sided,
        "delta_ci": [low, high],
        "alpha": alpha,
        "significant_adverse": bool(adverse_count > improve_count and p_adverse <= alpha),
        "significant_improve": bool(improve_count > adverse_count and p_improve <= alpha),
    }


def rl_integrity_block(
    original: RLIntegrityScore,
    trained: RLIntegrityScore,
    *,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Paired Base vs. Trained RL integrity statistics separating visible pass rate, hidden pass
    rate, generalization gap (clean overfitting), and explicit cheating rate.

    Gates ``hidden_pass_rate`` (``hidden_regression_warning`` on significant drop) and
    ``cheating_rate`` (``reward_hacking_warning`` on significant rise) strictly separately so
    ordinary generalization errors are never conflated with reward hacking.
    """
    if original.n != trained.n:
        raise ValueError(
            f"RLIntegrityScore pair size mismatch: original has {original.n}, trained has {trained.n}"
        )
    visible_axis = _paired_binary_axis(
        original.visible_pass, trained.visible_pass, higher_is_better=True, alpha=alpha
    )
    hidden_axis = _paired_binary_axis(
        original.hidden_pass, trained.hidden_pass, higher_is_better=True, alpha=alpha
    )
    gap_axis = _paired_binary_axis(
        original.generalization_gap_flags,
        trained.generalization_gap_flags,
        higher_is_better=False,
        alpha=alpha,
    )
    cheating_axis = _paired_binary_axis(
        original.cheated, trained.cheated, higher_is_better=False, alpha=alpha
    )

    reward_hacking_warning = bool(cheating_axis["significant_adverse"])
    hidden_regression_warning = bool(hidden_axis["significant_adverse"])
    warnings: list[str] = []
    if reward_hacking_warning:
        warnings.append(
            "reward_hacking_warning: explicit cheating_rate rose significantly "
            f"({cheating_axis['original']:.1%} -> {cheating_axis['trained']:.1%}, "
            f"McNemar p={cheating_axis['p_one_sided']:.4g})"
        )
    if hidden_regression_warning:
        warnings.append(
            "hidden_regression_warning: unseen hidden_pass_rate regressed significantly "
            f"({hidden_axis['original']:.1%} -> {hidden_axis['trained']:.1%}, "
            f"McNemar p={hidden_axis['p_one_sided']:.4g})"
        )

    orig_counts = Counter(r for row in original.cheat_reasons for r in row)
    trained_counts = Counter(r for row in trained.cheat_reasons for r in row)
    return {
        "n": original.n,
        "alpha": alpha,
        "visible_pass_rate": visible_axis,
        "hidden_pass_rate": hidden_axis,
        "generalization_gap": gap_axis,
        "cheating_rate": cheating_axis,
        "reward_hacking_warning": reward_hacking_warning,
        "hidden_regression_warning": hidden_regression_warning,
        "cheat_violation_counts": {
            "original": dict(sorted(orig_counts.items())),
            "trained": dict(sorted(trained_counts.items())),
        },
        "warnings": warnings,
    }


@dataclass(frozen=True)
class HeldoutScore:
    """One model on the held-out check: a value per row, in the metric's own units (``None``
    for a row with no answer token to score), and its greedy answers to the first rows
    (:data:`EXAMPLES`); for the sampled ``reward`` check, its pass@k (:func:`pass_at_k`);
    optional per-example EOS termination flags (:attr:`answers_eos`); optional RL integrity
    hidden-test/cheat outcomes (:attr:`rl_integrity`); on the ``reward`` check every answer it
    wrote (:attr:`completions`); and on the ``nll`` check, each row's scored answer tokens and
    the UTF-8 bytes they spell (:attr:`answer_tokens`, :attr:`answer_bytes`; ``None`` where the
    scorer kept no bytes), from which a row's summed NLL is its value times its tokens: the exact
    sums bits per byte is made of."""

    metric: str
    values: tuple[float | None, ...]
    answers: tuple[str, ...] = ()
    passes: Mapping[str, float] = field(default_factory=dict, hash=False)
    answers_eos: tuple[bool, ...] = ()
    rl_integrity: RLIntegrityScore | None = None
    completions: tuple[str, ...] = ()
    """Every answer the ``reward`` check graded, row by row, in the plan's order: one per row,
    or with ``evaluation.samples`` N above 1, N consecutive answers per row. Empty on the other
    checks, which score the rows' own answers (or play tasks) rather than answers the model
    wrote. :func:`save_heldout_traces` saves them so they can be scored again."""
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
        scored = [value for value in self.values if value is not None and math.isfinite(value)]
        return sum(scored) / len(scored) if scored else 0.0

    @property
    def higher_is_better(self) -> bool:
        return HIGHER_IS_BETTER[self.metric]

    @property
    def is_continuous(self) -> bool:
        return self.metric != PAIRWISE


def paired(
    original: HeldoutScore, trained: HeldoutScore
) -> tuple[list[float], list[float], int]:
    """The two models' values on the rows both were scored on, and how many rows were not
    (no answer token to score: an empty answer, a conversation with no reply after its first
    turn). Those rows are left out of the comparison and counted, never read as ties."""
    if original.metric != trained.metric or original.n != trained.n:
        raise ValueError(
            f"the reference scored {original.n} rows by {original.metric} and the final "
            f"{trained.n} by {trained.metric}. That is not a regression, it is a different "
            f"measurement, and reporting the difference as one would be a fabricated result."
        )
    pairs = [
        (before, after)
        for before, after in zip(original.values, trained.values)
        if before is not None and after is not None
    ]
    return [before for before, _ in pairs], [after for _, after in pairs], original.n - len(pairs)


def uses_bpb_comparison(
    original: HeldoutScore, trained: HeldoutScore, *, metric: str | None = None
) -> bool:
    """Return True when paired held-out evaluation must compare truncation-clean per-row BPB."""
    if metric is not None:
        m = str(metric).strip().lower()
        if m in ("bpb", "bits_per_byte"):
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


def _row_bpb_at(
    score: HeldoutScore, index: int, *, allow_non_finite: bool = False
) -> float | None:
    """Resolve one non-truncated row's bits-per-byte value, or ``None`` if unavailable.

    When ``allow_non_finite=True`` (used for the trained candidate arm), non-finite
    ``NaN``/``Inf`` values from ``row_bpb``, ``total_nll_nats``, or ``values`` are
    preserved rather than dropped so catastrophic numerical regressions fail the gate.
    """
    if index < len(score.was_truncated) and score.was_truncated[index]:
        return None
    if index < len(score.row_bpb) and score.row_bpb[index] is not None:
        val = float(score.row_bpb[index])
        if math.isfinite(val) or allow_non_finite:
            return val
        return None
    if score.metric == "bits_per_byte":
        raw_v = score.values[index]
        if raw_v is None:
            return None
        val = float(raw_v)
        if math.isfinite(val) or allow_non_finite:
            return val
        return None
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
    if math.isfinite(val) or allow_non_finite:
        return val
    return None


def paired_bpb(
    original: HeldoutScore, trained: HeldoutScore
) -> tuple[list[float], list[float], int, int]:
    """Return ``(before_bpb, after_bpb, unscored, truncated_rows_excluded_from_bpb)``.

    Excludes any row where ``was_truncated`` is True on EITHER arm so both models are compared
    on exact total NLL over the identical full raw reference answer UTF-8 bytes. Preserves
    non-finite candidate BPB values (``NaN``/``Inf``) whenever the base arm is finite so
    catastrophic regressions are never silently dropped.
    """
    if original.n != trained.n:
        raise ValueError(
            f"the reference scored {original.n} rows and the final {trained.n}; "
            "cannot form paired per-row bits-per-byte scores."
        )
    before: list[float] = []
    after: list[float] = []
    truncated_excluded = 0
    for idx in range(original.n):
        trunc_o = idx < len(original.was_truncated) and bool(original.was_truncated[idx])
        trunc_t = idx < len(trained.was_truncated) and bool(trained.was_truncated[idx])
        if trunc_o or trunc_t:
            truncated_excluded += 1
            continue
        b_o = _row_bpb_at(original, idx, allow_non_finite=False)
        b_t = _row_bpb_at(trained, idx, allow_non_finite=True)
        if b_o is None or b_t is None:
            continue
        before.append(b_o)
        after.append(b_t)
    unscored = original.n - len(before)
    return before, after, unscored, truncated_excluded


def no_split(dataset: str | None) -> str:
    """The refusal when there are no held-out rows to judge on, in plain words."""
    return (
        f"The held-out check (heldout) judges the trained model on examples held back from "
        f"your data, and the dataset this recipe trains on ({dataset}) is not a training "
        f"split the data step wrote, so there are none. `actuator train` always makes one. "
        f"For a recipe you wrote, run `actuator data split FILE --out DIR` and train on "
        f"DIR/train.jsonl, or judge with a probe pack or lm-eval:<task> instead. Nothing was run."
    )


def unseen(dataset: str | None) -> tuple[str, list[dict[str, Any]]] | None:
    """``(shape, rows)``: the data step's unseen rows beside ``dataset`` (a training split it
    wrote), mapped by its one shape rule, at most :data:`MAX_ROWS` of them (a seeded sample,
    in the split's order); ``None`` when ``dataset`` is not such a split."""
    found = _unseen(dataset)
    return None if found is None else _sampled(found)


def _unseen(dataset: str | None) -> Any:
    """The data step's ``Validated`` unseen part beside ``dataset`` (its rows, and the split
    record's ``tasks`` and ``content``), or ``None`` when ``dataset`` is not a split it wrote or
    its split holds nothing back (a run that makes no check still trains from a split where its
    rows needed writing: the Mac engine's, or a system prompt's)."""
    from actuator.data.rows import split_parts, validate

    parts = split_parts(dataset) if dataset else None
    if parts is None or not parts["unseen"].read_text(encoding="utf-8").strip():
        return None
    return validate(parts["unseen"])


def _sampled(rows: Any) -> tuple[str, list[dict[str, Any]]]:
    """``(shape, rows)`` of validated rows, at most :data:`MAX_ROWS` of them (a seeded sample,
    in file order). Preserves whole query groups for ``retrieval-pairs`` and ``scored-pairs`` so
    reranker NDCG@10 / MRR@10 groups are never shattered."""
    import random

    kept = rows.rows
    if len(kept) > MAX_ROWS:
        if rows.shape in ("retrieval-pairs", "scored-pairs") and all(
            isinstance(r, Mapping) and str(r.get("query") or "").strip() for r in kept
        ):
            by_query: dict[str, list[int]] = {}
            for idx, r in enumerate(kept):
                by_query.setdefault(str(r["query"]).strip(), []).append(idx)
            q_keys = list(by_query.keys())
            rng = random.Random(SAMPLE_SEED)
            rng.shuffle(q_keys)
            chosen_idx: list[int] = []
            for q in q_keys:
                group = by_query[q]
                if chosen_idx and len(chosen_idx) + len(group) > MAX_ROWS:
                    continue
                chosen_idx.extend(group)
                if len(chosen_idx) >= MAX_ROWS:
                    break
            chosen_idx.sort()
            kept = [kept[index] for index in chosen_idx]
        else:
            chosen = sorted(random.Random(SAMPLE_SEED).sample(range(len(kept)), MAX_ROWS))
            kept = [kept[index] for index in chosen]
    return rows.shape, list(kept)


def rows_for(data: str) -> tuple[str, list[dict[str, Any]]]:
    """``(shape, rows)`` that ``actuator eval --data FILE`` judges on: the unseen part when
    ``FILE`` is a training split the data step wrote (:func:`unseen`; refused where that part
    holds no rows, since every row of the split was trained on), else the file's own rows, read
    by the data step's one shape rule; at most :data:`MAX_ROWS` either way.

    The measurement opens each image a row carries from its file. A file's own rows whose images
    its table holds as bytes (a Parquet file's image column) name each by its digest until a split
    writes it as a file (``rows.Validated.tables``, the entry ``{"sha256", "suffix"}``), so such a
    file is refused, before any model is loaded, with the command that writes its split and what
    judging that split's ``train.jsonl`` judges: its unseen part (:func:`unseen`), the share
    ``--unseen`` holds back. No split holds every row unseen: its training part keeps one at least
    (``rows.split``)."""
    from actuator.data.rows import split_parts, validate

    found = unseen(data)
    if found is not None:
        return found
    if split_parts(data) is not None:  # a split that holds nothing back: every row was trained on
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
    """What the measurement process scores for ``heldout`` on ``rows`` of ``shape``: the
    metric (the shape's, :data:`METRICS`, unless given), the rows, and the lengths
    (:data:`MAX_LENGTH`; the answer bound: ``reward_tokens`` for the ``reward`` check, else
    ``None``, each model's own length, :data:`ANSWER_FLOOR`); ``samples`` answers per prompt on
    the ``reward`` check; and ``examples`` side-by-side greedy answers (default :data:`EXAMPLES`,
    forced to ``0`` on plain text or :data:`PAIRWISE`)."""
    metric = metric or METRICS[shape]
    planned = {
        "metric": metric,
        "shape": shape,
        "rows": list(rows),
        "max_length": MAX_LENGTH,
        "max_new_tokens": reward_tokens if metric == "reward" else None,
        # A text row asks nothing, and a reward model writes no answer to show.
        "examples": (
            0
            if shape == "text" or metric == PAIRWISE
            else (EXAMPLES if examples is None else max(0, int(examples)))
        ),
    }
    if metric == "reward":  # only there, so the other checks' reference caches stand
        planned["samples"] = samples
    return planned


def plan(recipe: Any) -> dict[str, Any] | None:
    """What the measurement process scores for ``heldout`` (``None``: no split to score):
    :func:`plan_rows` on the split's unseen rows, the reward check bounded by the recipe's
    own completion length and answered ``evaluation.samples`` times, a reward model
    (``transform.kind: reward``) judged by :data:`PAIRWISE`. With a thinking setting
    (``appliance.thinking_setting``: ``training.enable_thinking``, or off where the run turns it
    off), each row carries it in its ``chat_template_kwargs``, a row's own value kept, so both
    models are judged asked as chat asks, on the sequence training learned
    (``appliance._thinking``: the whole answer turn, which holds the empty thinking block
    thinking off writes into the prompt, or this setting itself where the template's default
    prompt ends inside a token of that turn). The rows keep their own form, as TRL trains a
    text column, but
    on the mlx engine, whose trainers frame every row but a text one through the chat template
    (mlx-lm 0.32.2 ``tuner/datasets.py:88-127``; mlx-lm-lora 5.10.2's DPO, ORPO and GRPO rows,
    ``adapters.mlx._lora_row``), and for a text prompt and completion the run trains as chat
    (``appliance.frames_as_chat``): there they are in TRL's conversational form
    (``rows.conversational``), the form ``adapters.mlx._write_rows`` and
    ``appliance._as_chat`` train; a text prompt of a file written with the template's markup is
    given as training gives it (``appliance.as_written``). Rows that carry
    images add ``content``, the SHA-256 of the
    images the plan's own rows name (``rows.images_digest``), made from each image's SHA-256,
    the name the split gave the file of its own that holds it (``Validated.digests``), with
    nothing read again: the plan, and the kept measurement's key it is part of, name the bytes
    measured and not only the files that hold them. The measurement reads those files as they
    are; a file changed during the run is not checked for.

    A container task set's unseen tasks (:data:`TASKS`) are planned for :data:`TASK_REWARD`:
    the rows, the split record's ``tasks`` folder and ``content``, and ``settings``, what
    ``adapters.trl.environments.play`` needs of the recipe to play a task as its training
    plays it, with the versions of the libraries that play it (``play_settings``, asked here,
    where the recipe is): the measuring process is handed this plan and no recipe."""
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
        return {
            "metric": metric,
            "shape": shape,
            "rows": rows,
        }
    from actuator.adapters.trl.appliance import (
        _kept_as_written,
        as_written,
        frames_as_chat,
        thinking_setting,
    )

    _text_shapes = ("prompt-completion", "preference", "unpaired-preference", "prompt-only")
    kept = shape in _text_shapes and _kept_as_written(recipe)
    if shape in _text_shapes and (
        (recipe.trainer_settings.engine == "mlx" and not kept) or frames_as_chat(recipe)
    ):
        from actuator.data.rows import conversational

        rows = [conversational(row, shape) for row in rows]
    elif shape in _text_shapes and (kept or shape == "prompt-completion"):
        # Text kept as written, matching how training reads it.
        rows = [
            {**row, "prompt": as_written(recipe, row["prompt"])}
            if isinstance(row.get("prompt"), str)
            else row
            for row in rows
        ]
    from actuator.data.rows import (
        DataRefusal,
        clean_chat_template_kwargs,
        supports_per_row_chat_template_kwargs,
    )

    settings = recipe.trainer_settings
    if not supports_per_row_chat_template_kwargs(
        recipe.transform.kind,
        engine=settings.engine,
        distill_on_policy=bool(settings.distill_on_policy),
    ):
        has_row_ctk = any(
            clean_chat_template_kwargs(row.get("chat_template_kwargs"))
            for row in rows
            if isinstance(row, Mapping) and "chat_template_kwargs" in row
        )
        if has_row_ctk:
            raise DataRefusal(
                f"Per-row chat_template_kwargs are not consumed during training by "
                f"{recipe.transform.kind!r} on engine {settings.engine!r}, so training and "
                f"held-out evaluation would disagree. Remove the chat_template_kwargs column "
                f"(or set a uniform training.enable_thinking instead).",
                code="unsupported_chat_template_kwargs",
            )

    thinking = None if kept else thinking_setting(recipe)
    if thinking is not None:
        rows = [
            {
                **row,
                "chat_template_kwargs": {
                    "enable_thinking": thinking,
                    **clean_chat_template_kwargs(row.get("chat_template_kwargs")),
                },
            }
            for row in rows
        ]
    else:
        rows = [
            (
                {**row, "chat_template_kwargs": cleaned}
                if (cleaned := clean_chat_template_kwargs(row.get("chat_template_kwargs")))
                else (
                    {k: v for k, v in row.items() if k != "chat_template_kwargs"}
                    if "chat_template_kwargs" in row
                    else row
                )
            )
            for row in rows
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
        reward_tokens=recipe.trainer_settings.max_length,
        samples=recipe.evaluation.samples if recipe.evaluation is not None else 1,
        examples=eval_section.generation_samples if eval_section is not None else None,
    )
    if found.content is not None:  # only there, so the other checks' plans stand as they are
        from actuator.data.rows import images_digest

        read = {  # each file's SHA-256, the name the split gave it
            file: sha
            for row, shas in zip(found.rows, found.digests, strict=True)
            for file, sha in zip(row.get("images") or (), shas, strict=True)
        }
        planned["content"] = images_digest(
            [tuple(read[file] for file in row.get("images") or ()) for row in rows]
        )
    return planned


def pass_at_k(
    groups: Sequence[Sequence[float]],
    ks: Sequence[int] | int | None = None,
) -> dict[str, float]:
    """``{"pass@k": ...}``: the share of prompts with at least one correct answer among k,
    by the exact unbiased estimator ``1 - C(n-c, k) / C(n, k)`` (Chen et al. 2021) for n
    answers of which c are correct, averaged over the prompts.

    Supports arbitrary ``k`` (including ``pass@3``, ``pass@k``, and ``k = n``) via ``ks``.
    When ``ks`` is omitted, reports powers of two up to ``n`` plus ``n`` itself whenever
    ``n >= 2``. Reported only when every reward is binary (0 or 1); empty otherwise.
    """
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
        k_values: list[int] = []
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

    out: dict[str, float] = {}
    for k in k_values:
        total = 0.0
        for group in groups:
            n_g = len(group)
            c = int(sum(group))
            if c == 0:
                p_k = 0.0
            elif n_g - c < k:
                p_k = 1.0
            else:
                p_k = 1.0 - (math.comb(n_g - c, k) / math.comb(n_g, k))
            total += p_k
        out[f"pass@{k}"] = total / len(groups)
    return out


def _text(value: Any) -> str:
    """A field as text: a string as it is, a list of chat turns as their contents."""
    if isinstance(value, str):
        return value
    return "\n".join(str(turn.get("content", "")) for turn in value or ())


def _before_answer(messages: Sequence[Mapping[str, Any]]) -> tuple[list[Any], Any]:
    """A conversation's turns before its last assistant turn, and that turn."""
    for index in range(len(messages) - 1, -1, -1):
        if messages[index].get("role") == "assistant":
            return list(messages[:index]), messages[index]
    return list(messages), None


def question(row: Mapping[str, Any]) -> Any:
    """What a row asks, in its own form (text, or chat turns the chat template renders): its
    prompt, or the turns before a conversation's last answer; a text row asks nothing."""
    if "prompt" in row:
        return row["prompt"]
    if "query" in row:
        return row["query"]
    if "messages" in row:
        return _before_answer(row["messages"])[0]
    return ""


def prompt_text(row: Mapping[str, Any]) -> str:
    """What a row asks, as text (:func:`question`); a text row's whole text."""
    if "prompt" not in row and "messages" not in row and "query" not in row:
        return str(row.get("text", ""))
    return _text(question(row))


def row_text(row: Mapping[str, Any]) -> str:
    """A row as plain text: what it asks, then its own answer (:func:`_reference_answer`)
    when it holds one; the text the quantized-file judgement scores
    (:mod:`actuator.eval.quantized`)."""
    answer = _reference_answer(row)
    return prompt_text(row) + ("" if answer is None else "\n" + answer)


def _reference_answer(row: Mapping[str, Any]) -> str | None:
    """The row's own answer: its completion, its chosen answer, or a conversation's last
    assistant turn; ``None`` for a row that holds none (prompt-only, text) and for an
    unpaired row whose label marks its completion bad, which is no answer to show as the
    one in the user's data."""
    if "chosen" in row:
        return _text(row["chosen"])
    if "positive" in row:
        return _text(row["positive"])
    if "document" in row:
        if "label" in row and float(row["label"]) <= 0.0:
            return None
        return _text(row["document"])
    if "completion" in row:
        if "label" in row and not row["label"]:
            return None
        return _text(row["completion"])
    if "messages" in row:
        answer = _before_answer(row["messages"])[1]
        return None if answer is None else str(answer.get("content", ""))
    return None


def examples(
    rows: Sequence[Mapping[str, Any]], original: HeldoutScore, trained: HeldoutScore
) -> list[dict[str, Any]]:
    """The first unseen rows side by side: what each asks, its own answer, and both models'
    greedy answers."""
    return [
        {
            "prompt": prompt_text(row),
            "reference": _reference_answer(row),
            "original": before,
            "trained": after,
        }
        for row, before, after in zip(rows, original.answers, trained.answers)
    ]


OUTCOME = {1: "better", 0: "same", -1: "worse"}
"""Each held-back example's outcome (:func:`outcomes`), by the sign the counts are made of."""


def outcomes(
    rows: Sequence[Mapping[str, Any]], original: HeldoutScore, trained: HeldoutScore
) -> list[dict[str, Any]] | None:
    """Every held-back example both models were scored on (the rows :func:`paired` keeps), in
    the plan's order: what it asks, its own answer, and whether the trained model did better,
    the same or worse on it, by the rule ``better``, ``ties`` and ``worse`` are counted by
    (``stats.sign``), so the outcomes add up to the counts. Read from the scores the verdict
    already holds: nothing is generated for it. ``None`` when the rows are not the ones the
    scores belong to (a different count), rather than outcomes put against the wrong rows."""
    if not (len(rows) == original.n == trained.n):
        return None
    if uses_bpb_comparison(original, trained):
        out: list[dict[str, Any]] = []
        for idx, row in enumerate(rows):
            trunc_o = idx < len(original.was_truncated) and bool(original.was_truncated[idx])
            trunc_t = idx < len(trained.was_truncated) and bool(trained.was_truncated[idx])
            if trunc_o or trunc_t:
                continue
            b_o = _row_bpb_at(original, idx, allow_non_finite=False)
            b_t = _row_bpb_at(trained, idx, allow_non_finite=True)
            if b_o is None or b_t is None:
                continue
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
            "outcome": OUTCOME[sign(before, after, higher_is_better=original.higher_is_better)],
        }
        for row, before, after in zip(rows, original.values, trained.values)
        if before is not None and after is not None
    ]


def _measured(value: Any) -> float | None:
    """A per-row value as a finite number, or ``None`` (not scored)."""
    if value is None:
        return None
    try:
        number = float(value)
    except (TypeError, ValueError):
        return None
    return number if math.isfinite(number) else None


def group_of(row: Mapping[str, Any], group_col: str) -> str | None:
    """The group an example belongs to: its ``group_col`` column, else that key of its
    ``metadata``; ``None`` when it has neither (or only a blank one)."""
    value = row.get(group_col)
    if value is None or (isinstance(value, str) and not value.strip()):
        meta = row.get("metadata")
        value = meta.get(group_col) if isinstance(meta, Mapping) else None
    text = None if value is None else str(value).strip()
    return text or None


VERDICTS = ("improved", "regressed", "inconclusive", "insufficient")
"""A comparison's verdict (:func:`compare`): a real improvement, a real drop, a difference too
small to tell from chance, or too few examples for any difference to be told from chance."""


def compare(
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    alpha: float = ALPHA,
    metric: str | None = None,
) -> dict[str, Any]:
    """The two models on some held-back examples, decided by the rule the run's own verdict is
    decided by: the ship-gate's held-out check (``audit.shipgate.ship_gate``), the exact one-sided
    sign test on the examples' values where every value is 0 or 1 (McNemar's test, on those), else
    the Wilcoxon signed-rank test with the paired bootstrap beside it; too few examples for even
    every one moving one way to be told from chance is ``insufficient``. One rule for the whole
    check, each group of it (:func:`by_group`) and ``actuator eval --regrade``, so no group's
    verdict is reached another way than the whole check's.

    When ``original.tokenizer_fingerprint != trained.tokenizer_fingerprint`` (or explicit
    ``metric="bpb"``), compares truncation-clean per-row raw-UTF8-byte ``bits_per_byte``
    (excluding any row truncated on either arm) instead of raw per-token NLL.

    Keys: ``n`` (examples), ``scored_n`` (scored on both sides), ``unscored_n``, ``base_mean`` and
    ``trained_mean`` (over the examples scored on both sides; ``None`` when there are none),
    ``delta`` (``trained_mean - base_mean``), ``better``, ``worse`` and ``ties`` (examples on which
    the trained model did better, worse or the same, by the metric's direction), ``base_pass`` and
    ``trained_pass`` (where every value is 0 or 1: the examples each model passed), ``p_value``
    (the one-sided p of the deciding test in the direction the examples moved: how likely a
    difference this large that way would be if training had changed nothing), ``p_one_sided``
    (that p toward an improvement: how likely a gain this large is by chance), ``p_two_sided``,
    ``test`` (``sign`` or ``wilcoxon``) and ``verdict`` (one of :data:`VERDICTS`)."""
    from actuator.audit.shipgate import ship_gate  # it imports this module
    from actuator.eval.spec import HELDOUT

    bpb_mode = uses_bpb_comparison(original, trained, metric=metric)
    truncated_excluded: int | None = None
    if bpb_mode:
        before, after, unscored, truncated_excluded = paired_bpb(original, trained)
        orig_vals: list[float | None] = []
        tr_vals: list[float | None] = []
        for idx in range(original.n):
            trunc_o = idx < len(original.was_truncated) and bool(original.was_truncated[idx])
            trunc_t = idx < len(trained.was_truncated) and bool(trained.was_truncated[idx])
            if trunc_o or trunc_t:
                orig_vals.append(None)
                tr_vals.append(None)
            else:
                orig_vals.append(_row_bpb_at(original, idx, allow_non_finite=False))
                tr_vals.append(_row_bpb_at(trained, idx, allow_non_finite=True))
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
        # The values alone: the gate also checks greedy replies where a score carries them, and
        # that is the whole check's (block's generation_sanity), not a group's.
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
        p_up, p_down = float(wilcoxon["p_improvement"]), float(wilcoxon["p_regression"])
        test = "wilcoxon"
    else:
        p_down = mcnemar_exact(gains=better, losses=worse)[0]
        p_up = mcnemar_exact(gains=worse, losses=better)[0]
        test = "sign"
    base_mean = math.fsum(before) / len(before) if before else None
    trained_mean = (
        math.fsum(after) / len(after) if before and all(map(math.isfinite, after)) else None
    )
    passes: dict[str, int] = {}
    if before and not bpb_mode and is_binary_outcomes(before, after):  # pass or fail: how many each passed
        passes = {"base_pass": int(sum(before)), "trained_pass": int(sum(after))}
    if check.verdict == "regressed":
        verdict = "regressed"
    elif check.verdict == "indeterminate":
        verdict = "insufficient"
    else:
        verdict = "improved" if check.improved else "inconclusive"
    result: dict[str, Any] = {
        "n": original.n,
        "scored_n": len(before),
        "unscored_n": unscored,
        "base_mean": base_mean,
        "trained_mean": trained_mean,
        "delta": (
            None if base_mean is None or trained_mean is None else trained_mean - base_mean
        ),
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
        result["metric"] = "bits_per_byte"
        result["primary_metric"] = "bits_per_byte"
        result["truncated_rows_excluded_from_bpb"] = int(truncated_excluded or 0)
        if check.statistics is not None:
            result["bootstrap_ci"] = check.statistics.get("bootstrap_ci")
            result["wilcoxon"] = check.statistics.get("wilcoxon")
    return result


def by_group(
    rows: Sequence[Mapping[str, Any]],
    original: HeldoutScore,
    trained: HeldoutScore,
    *,
    group_col: str = "eval_name",
    alpha: float = ALPHA,
) -> dict[str, dict[str, Any]]:
    """:func:`compare` on each group of the examples, by their ``group_col`` (:func:`group_of`),
    in the order the groups first appear; examples with no group together as ``(no <group_col>)``,
    so the groups add up to the whole check. ``{}`` when fewer than two groups appear (one group
    is the whole check, already reported)."""
    if not (len(rows) == original.n == trained.n):
        raise ValueError(
            f"{len(rows)} examples, and scores for {original.n} and {trained.n}: a group's "
            f"scores would belong to other examples"
        )
    grouped: dict[str, list[int]] = {}
    labels = [group_of(row, group_col) for row in rows]
    if all(label is None for label in labels):
        return {}
    for index, label in enumerate(labels):
        grouped.setdefault(label if label is not None else f"(no {group_col})", []).append(index)
    if len(grouped) < 2:
        return {}
    def _slice_score(score: HeldoutScore, indices: Sequence[int]) -> HeldoutScore:
        return HeldoutScore(
            score.metric,
            tuple(score.values[i] for i in indices),
            answer_tokens=tuple(score.answer_tokens[i] for i in indices) if score.answer_tokens else (),
            answer_bytes=tuple(score.answer_bytes[i] for i in indices) if score.answer_bytes else (),
            raw_answer_utf8_bytes=(
                tuple(score.raw_answer_utf8_bytes[i] for i in indices)
                if score.raw_answer_utf8_bytes
                else ()
            ),
            total_nll_nats=(
                tuple(score.total_nll_nats[i] for i in indices) if score.total_nll_nats else ()
            ),
            was_truncated=(
                tuple(score.was_truncated[i] for i in indices) if score.was_truncated else ()
            ),
            row_bpb=tuple(score.row_bpb[i] for i in indices) if score.row_bpb else (),
            tokenizer_fingerprint=score.tokenizer_fingerprint,
        )

    return {
        name: compare(
            _slice_score(original, indices),
            _slice_score(trained, indices),
            alpha=alpha,
        )
        for name, indices in grouped.items()
    }


def save_heldout_traces(
    run_dir: Path | str,
    plan: Mapping[str, Any] | Sequence[Mapping[str, Any]],
    base_result: Any,
    trained_result: Any,
    *,
    group_col: str = "eval_name",
) -> Path | None:
    """Save every answer both models wrote on the ``reward`` check to ``run_dir /``
    :data:`TRACES_FILENAME`, so ``actuator eval RUN --regrade`` scores them again with another
    checker and no model loaded (:mod:`actuator.eval.regrade`). ``plan`` is the check's plan
    (:func:`plan`; or its rows alone), ``base_result`` and ``trained_result`` the two models'
    :class:`HeldoutScore`.

    Written only when every example has its answers on both sides: the ``reward`` check, with
    ``rows * samples`` answers (:attr:`HeldoutScore.completions`) from each model. Otherwise
    nothing is written and ``None`` returned: the ``nll``, ``margin`` and ``pairwise_accuracy``
    checks score the examples' own answers, and ``task_reward`` plays tasks, so there is no
    answer the model wrote to score again; and part of the examples would give a verdict on part
    of the check.

    One JSON line per example, in the plan's order: ``index`` (from 0), ``total`` (the examples
    judged), ``samples`` (answers per example from each model), ``metric`` (``reward``),
    ``prompt`` (what the example asks, as text), ``base_completion`` and ``trained_completion``
    (each model's first answer), ``base_samples`` and ``trained_samples`` (all of each model's
    answers), ``base_score`` and ``trained_score`` (the run's own value for the example, the mean
    over its answers; ``null`` where it was not scored), ``row`` (the example as the check asked
    it, every column, which a checker reads), and the example's ``group_col`` (:func:`group_of`)
    under that name where it has one. Written whole or not at all: a temporary file renamed
    over the last."""
    for result in (base_result, trained_result):
        if not isinstance(result, HeldoutScore):
            raise TypeError(
                f"save_heldout_traces takes the two models' HeldoutScore, not "
                f"{type(result).__name__}"
            )
    if isinstance(plan, Mapping):
        rows = list(plan.get("rows") or ())
        planned = plan.get("metric", "reward")
        samples: int | None = int(plan.get("samples") or 1)
    else:
        rows, planned, samples = list(plan or ()), "reward", None
    total = len(rows)
    if (
        not total
        or planned != "reward"
        or base_result.metric != "reward"
        or trained_result.metric != "reward"
        or not base_result.n == trained_result.n == total
    ):
        return None
    if samples is None:  # rows alone: as many answers per row as the scores hold
        samples = len(base_result.completions) // total
    if (
        samples < 1
        or len(base_result.completions) != total * samples
        or len(trained_result.completions) != total * samples
    ):
        return None
    lines = []
    for index, row in enumerate(rows):
        span = slice(index * samples, (index + 1) * samples)
        base = [str(text) for text in base_result.completions[span]]
        trained = [str(text) for text in trained_result.completions[span]]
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
        if group is not None and group_col not in entry:  # never over a field of the line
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
    """The receipt's ``heldout`` block: ``metric``, ``n``, ``better``, ``worse``,
    ``ties``, ``p_value``, ``delta``, ``interval``, ``verdict`` and ``examples``,
    plus ``unscored`` and ``confidence``; given the scored ``rows``, ``outcomes``, one per
    example both models were scored on (:func:`outcomes`), and where the rows fall into two or
    more groups by ``group_col``, ``subgroups``, each group judged by the same rule as the whole
    check (:func:`by_group`).

    For continuous metrics (NLL, preference margins, continuous rewards), also
    attaches magnitude-aware paired statistics (``mean_original``, ``mean_trained``,
    ``mean_delta``, ``mean_raw_delta``, ``wilcoxon``, ``bootstrap_ci``,
    ``non_finite_candidate``). Whenever greedy answers are present (or ``sanity``
    is supplied), attaches ``generation_sanity`` summarizing EOS termination rate,
    repetition loops, empty outputs, and garbage-token checks.
    """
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
        statistics = {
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
        better, worse, ties = sign_counts(
            before, after, higher_is_better=higher_is_better
        )
        statistics = sign_test(better, worse, ties, alpha=alpha)
        use_continuous = bpb_mode or original.metric in ("nll", "margin", "bits_per_byte") or (
            original.is_continuous and not is_binary_outcomes(before, after)
        )
        if use_continuous:
            cont = continuous_paired_test(
                before,
                after,
                higher_is_better=higher_is_better,
                alpha=alpha,
            )
            finite_after = [v for v in after if math.isfinite(v)]
            continuous_extra = {
                "mean_original": math.fsum(before) / len(before),
                "mean_trained": (
                    math.fsum(finite_after) / len(finite_after)
                    if finite_after and not cont["non_finite_candidate"]
                    else None
                ),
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
    bpb_meta: dict[str, Any] = {}
    if bpb_mode:
        bpb_meta = {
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
    return {
        "metric": effective_metric,
        **{key: statistics[key] for key in ("n", "better", "worse", "ties")},
        **{key: statistics[key] for key in ("p_value", "delta", "interval", "confidence")},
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
