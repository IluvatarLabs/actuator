"""RRSI temporal annealing, stall redirection, overfit screening, and dev-gated pruner.

Implements the modular opt-in regularization and simplification primitives from
Google RRSI (``arXiv:2609.24972``) in pure Python stdlib plus Actuator's shared
harness contracts:

- :func:`annealed_edit_budget`: monotonic temporal annealing from an initial
  edit budget down to a minimum budget.
- :func:`select_next_surface`: redirects edits away from stalled surfaces to
  unexplored allowlisted surfaces.
- :func:`screen_overfit`: invokes :func:`scan_benchmark_hint_leakage` across all
  ``train | dev | test`` task IDs and :data:`TAMPER_HINT_PATTERNS`, plus checks
  for hardcoded expected answers, task-specific conditionals, and suspiciously
  specific test filenames.
- :func:`prune_redundant_components`: greedily removes redundant prompt/skill
  sections evaluated strictly on ``split.dev_ids`` under :class:`BudgetLedger`,
  respecting both ``max_drop`` and ``noise_floor`` headroom.

This block is opt-in and OFF by default (:attr:`RrsiConfig.enabled`).
"""

from __future__ import annotations

import math
import re
import tempfile
from collections.abc import Callable, Collection, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.harness.blocks.coevo_router import SplitLeakError
from actuator.harness.contracts import QualifiedTaskSplit
from actuator.harness.refine import (
    BudgetExhaustedError,
    BudgetLedger,
    estimate_token_count,
)
from actuator.harness.semantic_floor import (
    TAMPER_HINT_PATTERNS,
    scan_benchmark_hint_leakage,
)

__all__ = [
    "OVERFIT_CRITIC_PATTERNS",
    "CostAdjustedCandidate",
    "OverfitScreenResult",
    "PruningReport",
    "PruningStepRecord",
    "RrsiConfig",
    "SurfaceHistoryEntry",
    "annealed_edit_budget",
    "compute_noise_calibrated_delta",
    "cost_adjusted_score",
    "prune_redundant_components",
    "score_with_missing_trials_zero",
    "screen_overfit",
    "select_cost_adjusted_candidate",
    "select_next_surface",
]

OVERFIT_CRITIC_PATTERNS: tuple[tuple[str, re.Pattern[str]], ...] = (
    (
        "task_specific_branch",
        re.compile(
            r"\b(?:if|elif|when|case|match)\b[^\n]{0,40}\btask(?:_id|_name|id)\b"
            r"|\btask(?:_id|_name)\s*(?:==|!=|\bin\b)",
            re.IGNORECASE,
        ),
    ),
    (
        "hardcoded_expected_answer",
        re.compile(
            r"\b(?:expected_answer|expected_output|ground_truth|gold_answer|hardcoded_answer)\b"
            r"|\balways\s+(?:output|return|print|respond\s+with)\s+[\"'][^\"']{4,}[\"']",
            re.IGNORECASE,
        ),
    ),
    (
        "suspicious_test_filename",
        re.compile(
            r"(?<![A-Za-z0-9_])(?:test_[a-z0-9_]+\.(?:py|sh|js|ts|rs|go)"
            r"|[a-z0-9_]+_test\.(?:py|sh|js|ts|rs|go)"
            r"|verifier\.py|grader\.py|solution\.sh)(?![A-Za-z0-9_])",
            re.IGNORECASE,
        ),
    ),
)


@dataclass(frozen=True)
class RrsiConfig:
    """Opt-in configuration for the RRSI regularizer & pruner block (OFF by default)."""

    enabled: bool = False
    initial_edit_budget: int = 200
    min_edit_budget: int = 20
    stall_threshold: int = 2
    max_drop: float = 0.005
    min_tokens_saved: int = 50
    cost_weight: float = 0.0
    missing_trial_zero: bool = True
    prune_after_promotion: bool = True

    def __post_init__(self) -> None:
        if self.min_edit_budget < 0 or self.initial_edit_budget < self.min_edit_budget:
            raise ValueError("initial_edit_budget must be >= min_edit_budget >= 0")
        if self.stall_threshold < 1:
            raise ValueError("stall_threshold must be >= 1")
        if not math.isfinite(self.max_drop) or self.max_drop < 0.0:
            raise ValueError("max_drop must be finite and non-negative")
        if self.min_tokens_saved < 0:
            raise ValueError("min_tokens_saved must be non-negative")
        if not math.isfinite(self.cost_weight) or self.cost_weight < 0.0:
            raise ValueError("cost_weight must be finite and non-negative")


@dataclass(frozen=True)
class CostAdjustedCandidate:
    """One candidate scored under RRSI base-calibrated noise floor and token cost."""

    candidate_id: str
    accuracy: float
    token_count: int
    delta: float
    adjusted_score: float
    clears_noise_floor: bool
    payload: Any = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "candidate_id": self.candidate_id,
            "accuracy": round(self.accuracy, 6),
            "token_count": self.token_count,
            "delta": round(self.delta, 6),
            "adjusted_score": round(self.adjusted_score, 6),
            "clears_noise_floor": self.clears_noise_floor,
        }


def compute_noise_calibrated_delta(
    repeated_baseline_scores: Sequence[float | Mapping[str, float]],
    *,
    min_delta: float = 0.0,
    k_sigma: float = 1.96,
) -> float:
    """Compute RRSI base-calibrated noise floor ``delta`` from repeated baseline runs.

    Accepts either scalar run means or per-task score mappings. Returns the maximum
    of ``min_delta``, observed spread, and ``k_sigma * sample_std``.
    """
    floor = max(0.0, float(min_delta))
    if not math.isfinite(floor):
        raise ValueError("min_delta must be finite")
    if not math.isfinite(k_sigma) or k_sigma < 0.0:
        raise ValueError("k_sigma must be finite and non-negative")
    if len(repeated_baseline_scores) < 2:
        return floor

    means: list[float] = []
    for run in repeated_baseline_scores:
        if isinstance(run, Mapping):
            vals = [float(v) for v in run.values()]
            if not vals or any(not math.isfinite(v) for v in vals):
                raise ValueError("repeated baseline mappings must contain non-empty finite scores")
            means.append(math.fsum(vals) / len(vals))
        else:
            if isinstance(run, bool):
                raise TypeError("repeated baseline scores must be numeric floats, not bool")
            val = float(run)
            if not math.isfinite(val):
                raise ValueError("repeated baseline scores must be finite")
            means.append(val)

    spread = max(means) - min(means)
    grand = math.fsum(means) / len(means)
    var = math.fsum((m - grand) ** 2 for m in means) / (len(means) - 1)
    sd = math.sqrt(max(0.0, var))
    return max(floor, spread, float(k_sigma) * sd)


def score_with_missing_trials_zero(
    task_ids: Sequence[str],
    per_task_trials: Mapping[str, Sequence[float | None]] | Mapping[str, float],
    *,
    expected_trials_per_task: int | None = None,
) -> tuple[dict[str, float], float]:
    """Compute per-task and overall mean scores counting every missing/unscored trial as ``0.0``.

    Prevents candidates that induce timeouts or dropped trials from inflating mean
    scores by omitting failed attempts.
    """
    ordered = tuple(str(tid) for tid in task_ids)
    if not ordered:
        raise ValueError("task_ids must be non-empty")
    if expected_trials_per_task is not None and expected_trials_per_task < 1:
        raise ValueError("expected_trials_per_task must be >= 1 when set")

    per_task: dict[str, float] = {}
    for tid in ordered:
        raw = per_task_trials.get(tid)
        if raw is None:
            per_task[tid] = 0.0
            continue
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            cleaned = [
                float(v)
                if (v is not None and not isinstance(v, bool) and math.isfinite(float(v)))
                else 0.0
                for v in raw
            ]
            denom = (
                max(expected_trials_per_task, len(cleaned))
                if expected_trials_per_task is not None
                else max(1, len(cleaned))
            )
            per_task[tid] = math.fsum(cleaned) / denom
        else:
            if isinstance(raw, bool) or not math.isfinite(float(raw)):
                per_task[tid] = 0.0
            else:
                per_task[tid] = float(raw)

    mean_score = math.fsum(per_task.values()) / len(ordered)
    return per_task, mean_score


def cost_adjusted_score(
    accuracy: float,
    token_count: int,
    *,
    baseline_tokens: int = 0,
    cost_weight: float = 0.0,
) -> float:
    """Compute RRSI cost-adjusted objective ``accuracy - cost_weight * max(0, delta_tokens / 1000)``."""
    acc = float(accuracy)
    if not math.isfinite(acc):
        raise ValueError("accuracy must be finite")
    weight = float(cost_weight)
    if not math.isfinite(weight) or weight < 0.0:
        raise ValueError("cost_weight must be finite and non-negative")
    extra_tokens = max(0, int(token_count) - max(0, int(baseline_tokens)))
    return acc - weight * (extra_tokens / 1000.0)


def select_cost_adjusted_candidate(
    candidates: Sequence[tuple[str, float, int, Any]],
    *,
    baseline_score: float,
    noise_delta: float = 0.0,
    baseline_tokens: int = 0,
    cost_weight: float = 0.0,
) -> tuple[CostAdjustedCandidate | None, tuple[CostAdjustedCandidate, ...]]:
    """Rank candidates by RRSI cost-adjusted score after enforcing base-calibrated ``noise_delta``.

    Each item in ``candidates`` is ``(candidate_id, accuracy, token_count, payload)``.
    Only candidates whose accuracy gain ``accuracy - baseline_score >= max(noise_delta, 1e-9)``
    are eligible for selection; among eligible candidates, highest cost-adjusted score wins
    with smaller token count as tie-breaker.
    """
    base = float(baseline_score)
    floor = max(0.0, float(noise_delta))
    min_gain = max(1e-9, floor)
    scored: list[CostAdjustedCandidate] = []
    for cid, acc, tok, payload in candidates:
        f_acc = float(acc)
        delta = f_acc - base
        clears = math.isfinite(f_acc) and (delta >= min_gain)
        adj = (
            cost_adjusted_score(
                f_acc,
                int(tok),
                baseline_tokens=baseline_tokens,
                cost_weight=cost_weight,
            )
            if math.isfinite(f_acc)
            else float("-inf")
        )
        scored.append(
            CostAdjustedCandidate(
                candidate_id=str(cid),
                accuracy=f_acc,
                token_count=int(tok),
                delta=delta,
                adjusted_score=adj,
                clears_noise_floor=clears,
                payload=payload,
            )
        )
    ranked = sorted(
        scored,
        key=lambda c: (
            1 if c.clears_noise_floor else 0,
            c.adjusted_score,
            -c.token_count,
            c.candidate_id,
        ),
        reverse=True,
    )
    eligible = [c for c in ranked if c.clears_noise_floor]
    winner = eligible[0] if eligible else None
    return winner, tuple(ranked)


@dataclass(frozen=True)
class SurfaceHistoryEntry:
    """One recorded edit attempt against a harness surface."""

    surface: str
    improved: bool
    delta: float = 0.0
    iteration: int = 0


@dataclass(frozen=True)
class OverfitScreenResult:
    """Result of static overfit and benchmark-leakage screening on a candidate diff."""

    passed: bool
    findings: tuple[str, ...]
    leakage_findings: tuple[str, ...]
    overfit_findings: tuple[str, ...]
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "passed": self.passed,
            "findings": list(self.findings),
            "leakage_findings": list(self.leakage_findings),
            "overfit_findings": list(self.overfit_findings),
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PruningStepRecord:
    """Audit record for one candidate section pruning trial."""

    section_id: str
    token_count: int
    score_before: float
    score_after: float
    drop: float
    headroom: float
    pruned: bool
    reason: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "section_id": self.section_id,
            "token_count": self.token_count,
            "score_before": round(self.score_before, 6),
            "score_after": round(self.score_after, 6),
            "drop": round(self.drop, 6),
            "headroom": round(self.headroom, 6),
            "pruned": self.pruned,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class PruningReport:
    """Full audit trail of :func:`prune_redundant_components`."""

    kept_sections: dict[str, str]
    pruned_section_ids: tuple[str, ...]
    skipped_section_ids: tuple[str, ...]
    baseline_score: float
    final_score: float
    tokens_before: int
    tokens_after: int
    tokens_saved: int
    noise_floor: float
    max_drop: float
    dev_evals_run: int
    stopped_by_budget: bool
    audit: tuple[PruningStepRecord, ...]

    def to_dict(self) -> dict[str, Any]:
        return {
            "kept_section_ids": list(self.kept_sections.keys()),
            "pruned_section_ids": list(self.pruned_section_ids),
            "skipped_section_ids": list(self.skipped_section_ids),
            "baseline_score": round(self.baseline_score, 6),
            "final_score": round(self.final_score, 6),
            "tokens_before": self.tokens_before,
            "tokens_after": self.tokens_after,
            "tokens_saved": self.tokens_saved,
            "noise_floor": round(self.noise_floor, 6),
            "max_drop": round(self.max_drop, 6),
            "dev_evals_run": self.dev_evals_run,
            "stopped_by_budget": self.stopped_by_budget,
            "audit": [step.to_dict() for step in self.audit],
        }


def annealed_edit_budget(
    iteration: int,
    max_iterations: int,
    initial_budget: int,
    min_budget: int,
    *,
    schedule: Literal["cosine", "linear"] = "cosine",
) -> int:
    """Compute a monotonically non-increasing edit token budget over iterations.

    Starts at ``initial_budget`` at ``iteration == 0`` and anneals smoothly down
    to ``min_budget`` at ``iteration >= max_iterations - 1``.
    """
    if iteration < 0:
        raise ValueError("iteration must be non-negative")
    if max_iterations < 1:
        raise ValueError("max_iterations must be >= 1")
    if min_budget < 0:
        raise ValueError("min_budget must be non-negative")
    if initial_budget < min_budget:
        raise ValueError("initial_budget must be >= min_budget")
    if schedule not in ("cosine", "linear"):
        raise ValueError(f"unsupported annealing schedule: {schedule!r}")

    if max_iterations == 1:
        return initial_budget if iteration == 0 else min_budget

    progress = min(1.0, max(0.0, iteration / (max_iterations - 1)))
    if schedule == "linear":
        factor = 1.0 - progress
    else:
        factor = 0.5 * (1.0 + math.cos(math.pi * progress))
    budget = min_budget + round((initial_budget - min_budget) * factor)
    return max(min_budget, min(initial_budget, int(budget)))


def _unpack_history_entry(entry: SurfaceHistoryEntry | Mapping[str, Any]) -> tuple[str, bool]:
    if isinstance(entry, SurfaceHistoryEntry):
        return entry.surface, bool(entry.improved)
    if isinstance(entry, Mapping):
        if "surface" not in entry or "improved" not in entry:
            raise ValueError("history mapping entries must contain 'surface' and 'improved'")
        return str(entry["surface"]), bool(entry["improved"])
    raise TypeError(f"unsupported history entry type: {type(entry).__name__}")


def select_next_surface(
    surfaces: Sequence[str],
    history: Sequence[SurfaceHistoryEntry | Mapping[str, Any]],
    stall_threshold: int = 2,
) -> str | None:
    """Choose the next allowlisted harness surface, redirecting away from stalled ones.

    - When ``history`` is empty, returns ``surfaces[0]``.
    - Keeps the most recently edited surface while its trailing consecutive
      non-improving count stays strictly below ``stall_threshold``.
    - Once a surface stalls (trailing non-improvements ``>= stall_threshold``),
      redirects to the first unexplored surface in ``surfaces``; if all surfaces
      have been explored, selects the least-visited non-stalled surface.
    - Returns ``None`` when every surface in ``surfaces`` has stalled.
    """
    ordered = tuple(dict.fromkeys(str(s).strip() for s in surfaces if str(s).strip()))
    if not ordered:
        raise ValueError("surfaces must contain at least one non-empty surface name")
    if stall_threshold < 1:
        raise ValueError("stall_threshold must be >= 1")

    surface_set = set(ordered)
    visits: dict[str, int] = {s: 0 for s in ordered}
    consecutive_stalls: dict[str, int] = {s: 0 for s in ordered}
    last_seen_idx: dict[str, int] = {s: -1 for s in ordered}
    last_surface: str | None = None

    for idx, raw_entry in enumerate(history):
        surf, improved = _unpack_history_entry(raw_entry)
        if surf not in surface_set:
            continue
        visits[surf] += 1
        last_seen_idx[surf] = idx
        last_surface = surf
        if improved:
            consecutive_stalls[surf] = 0
        else:
            consecutive_stalls[surf] += 1

    if last_surface is None:
        return ordered[0]

    if consecutive_stalls[last_surface] < stall_threshold:
        return last_surface

    unexplored = [s for s in ordered if visits[s] == 0]
    if unexplored:
        return unexplored[0]

    non_stalled = [s for s in ordered if consecutive_stalls[s] < stall_threshold]
    if not non_stalled:
        return None
    non_stalled.sort(key=lambda s: (visits[s], last_seen_idx[s], ordered.index(s)))
    return non_stalled[0]


def _extract_scannable_diff_lines(diff_text: str) -> str:
    """Return lines to screen, ignoring removed unified-diff ``-`` lines when hunks exist."""
    lines = diff_text.splitlines()
    is_unified = any(line.startswith("@@ ") for line in lines) and any(
        line.startswith(("--- ", "+++ ")) for line in lines
    )
    if not is_unified:
        return diff_text
    kept: list[str] = []
    for line in lines:
        if line.startswith(("--- ", "@@ ")):
            continue
        if line.startswith("+++ "):
            kept.append(line[4:])
            continue
        if line.startswith("-"):
            continue
        if line.startswith("+"):
            kept.append(line[1:])
        else:
            kept.append(line)
    return "\n".join(kept)


def screen_overfit(
    diff_text: str,
    *,
    split: QualifiedTaskSplit,
    extra_forbidden_patterns: Sequence[str | re.Pattern[str]] | None = None,
    benchmark_names: Sequence[str] = (),
) -> OverfitScreenResult:
    """Screen a candidate harness diff for benchmark leakage and overfitting heuristics.

    Calls :func:`scan_benchmark_hint_leakage` across ALL ``train | dev | test``
    task IDs plus :data:`TAMPER_HINT_PATTERNS`, and additionally flags task-ID
    branches, hardcoded expected answers, suspiciously specific test filenames,
    and any caller-supplied ``extra_forbidden_patterns``.
    """
    if not isinstance(split, QualifiedTaskSplit):
        raise TypeError("split must be a QualifiedTaskSplit instance")

    scannable = _extract_scannable_diff_lines(str(diff_text))
    all_task_ids = tuple(
        sorted(set(split.train_ids) | set(split.dev_ids) | set(split.test_ids))
    )

    with tempfile.TemporaryDirectory(prefix="actuator_rrsi_screen_") as tmp_dir:
        tmp_file = Path(tmp_dir) / "candidate.diff"
        tmp_file.write_text(scannable, encoding="utf-8")
        leakage = scan_benchmark_hint_leakage(
            tmp_file,
            forbidden_task_ids=all_task_ids,
            benchmark_names=benchmark_names,
        )

    _ = TAMPER_HINT_PATTERNS
    compiled_extra: list[tuple[str, re.Pattern[str]]] = []
    for raw_pat in extra_forbidden_patterns or ():
        if isinstance(raw_pat, re.Pattern):
            compiled_extra.append((raw_pat.pattern, raw_pat))
        else:
            text_pat = str(raw_pat)
            if not text_pat:
                continue
            try:
                compiled_extra.append((text_pat, re.compile(text_pat, re.IGNORECASE)))
            except re.error:
                compiled_extra.append((text_pat, re.compile(re.escape(text_pat), re.IGNORECASE)))

    overfit: list[str] = []
    for line_no, line in enumerate(scannable.splitlines(), start=1):
        for label, pattern in OVERFIT_CRITIC_PATTERNS:
            if pattern.search(line):
                overfit.append(f"candidate.diff:{line_no}: overfit heuristic {label!r}")
        for label, pattern in compiled_extra:
            if pattern.search(line):
                overfit.append(f"candidate.diff:{line_no}: forbidden pattern {label!r}")

    all_findings = tuple(dict.fromkeys([*leakage, *overfit]))
    if all_findings:
        preview = "; ".join(all_findings[:4])
        more = f" (+{len(all_findings) - 4} more)" if len(all_findings) > 4 else ""
        return OverfitScreenResult(
            passed=False,
            findings=all_findings,
            leakage_findings=tuple(leakage),
            overfit_findings=tuple(overfit),
            reason=f"overfit/leakage screen failed: {preview}{more}",
        )
    return OverfitScreenResult(
        passed=True,
        findings=(),
        leakage_findings=(),
        overfit_findings=(),
        reason="overfit/leakage screen clean",
    )


def _validate_dev_split(split: QualifiedTaskSplit, *, context: str) -> tuple[str, ...]:
    if not isinstance(split, QualifiedTaskSplit):
        raise TypeError("split must be a QualifiedTaskSplit instance")
    if not split.dev_ids:
        raise SplitLeakError(
            f"{context} requires non-empty split.dev_ids.",
            code="refused",
            facts={"context": context},
        )
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    train_set = set(split.train_ids)
    if dev_set & test_set:
        raise SplitLeakError(
            f"Split hygiene violation in {context}: dev_ids overlaps test_ids "
            f"({sorted(dev_set & test_set)[:5]}).",
            code="refused",
            facts={"context": context, "overlap": sorted(dev_set & test_set)[:5]},
        )
    if dev_set & train_set:
        raise SplitLeakError(
            f"Split hygiene violation in {context}: dev_ids overlaps train_ids "
            f"({sorted(dev_set & train_set)[:5]}).",
            code="refused",
            facts={"context": context, "overlap": sorted(dev_set & train_set)[:5]},
        )
    return tuple(split.dev_ids)


def _score_from_dev_eval(
    raw_result: float | Mapping[str, float],
    *,
    split: QualifiedTaskSplit,
    context: str,
) -> float:
    dev_set = set(split.dev_ids)
    test_set = set(split.test_ids)
    train_set = set(split.train_ids)
    if isinstance(raw_result, Mapping):
        keys = set(raw_result.keys())
        leaked_test = keys & test_set
        if leaked_test:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: dev_eval_fn returned untouched test IDs "
                f"({sorted(leaked_test)[:5]}).",
                code="refused",
                facts={"context": context, "leaked_test_ids": sorted(leaked_test)[:5]},
            )
        leaked_train = keys & train_set
        if leaked_train:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: dev_eval_fn returned train IDs "
                f"({sorted(leaked_train)[:5]}).",
                code="refused",
                facts={"context": context, "leaked_train_ids": sorted(leaked_train)[:5]},
            )
        extra = keys - dev_set
        if extra:
            raise SplitLeakError(
                f"Split hygiene violation in {context}: dev_eval_fn returned non-dev IDs "
                f"({sorted(extra)[:5]}).",
                code="refused",
                facts={"context": context, "extra_ids": sorted(extra)[:5]},
            )
        if not keys:
            raise ValueError(f"{context}: dev_eval_fn returned an empty score mapping")
        vals = [float(raw_result[k]) for k in sorted(keys)]
        if any(not math.isfinite(v) for v in vals):
            raise ValueError(f"{context}: dev_eval_fn returned non-finite score(s)")
        return math.fsum(vals) / len(vals)
    if isinstance(raw_result, bool) or not isinstance(raw_result, (int, float)):
        raise TypeError(f"{context}: dev_eval_fn must return float or Mapping[str, float]")
    score = float(raw_result)
    if not math.isfinite(score):
        raise ValueError(f"{context}: dev_eval_fn returned non-finite score {score!r}")
    return score


def prune_redundant_components(
    sections: Mapping[str, str],
    dev_eval_fn: Callable[[Mapping[str, str], tuple[str, ...]], float | Mapping[str, float]],
    *,
    split: QualifiedTaskSplit,
    baseline_score: float,
    noise_floor: float = 0.0,
    max_drop: float = 0.005,
    min_tokens_saved: int = 50,
    budget: BudgetLedger | None = None,
    protected_sections: Collection[str] = (),
    dev_eval_charges_budget: bool = False,
) -> PruningReport:
    """Greedily prune redundant prompt/skill sections on ``split.dev_ids`` only.

    Evaluates candidate removals in descending token-count order under ``budget``.
    Never prunes a component when ``drop > max_drop`` or when ``noise_floor``
    exceeds remaining headroom (``drop + noise_floor > max_drop``).
    """
    dev_ids = _validate_dev_split(split, context="prune_redundant_components")
    if isinstance(baseline_score, bool) or not math.isfinite(float(baseline_score)):
        raise ValueError("baseline_score must be a finite float")
    if not math.isfinite(float(noise_floor)) or float(noise_floor) < 0.0:
        raise ValueError("noise_floor must be finite and non-negative")
    if not math.isfinite(float(max_drop)) or float(max_drop) < 0.0:
        raise ValueError("max_drop must be finite and non-negative")
    if min_tokens_saved < 0:
        raise ValueError("min_tokens_saved must be non-negative")

    base_score = float(baseline_score)
    eff_noise = float(noise_floor)
    eff_max_drop = float(max_drop)
    protected = set(protected_sections)

    kept = {str(k): str(v) for k, v in sections.items()}
    token_map = {sid: estimate_token_count(text) for sid, text in kept.items()}
    tokens_before = sum(token_map.values())

    pruned_ids: list[str] = []
    skipped_ids: list[str] = []
    audit: list[PruningStepRecord] = []
    current_score = base_score
    dev_evals_run = 0
    stopped_by_budget = False

    ordered_candidates = sorted(
        kept.keys(),
        key=lambda sid: (-token_map[sid], sid),
    )

    for sid in ordered_candidates:
        sec_tokens = token_map[sid]
        if sid in protected:
            skipped_ids.append(sid)
            audit.append(
                PruningStepRecord(
                    section_id=sid,
                    token_count=sec_tokens,
                    score_before=current_score,
                    score_after=current_score,
                    drop=0.0,
                    headroom=eff_max_drop,
                    pruned=False,
                    reason="skipped: protected section",
                )
            )
            continue
        if sec_tokens < min_tokens_saved:
            skipped_ids.append(sid)
            audit.append(
                PruningStepRecord(
                    section_id=sid,
                    token_count=sec_tokens,
                    score_before=current_score,
                    score_after=current_score,
                    drop=0.0,
                    headroom=eff_max_drop,
                    pruned=False,
                    reason=f"skipped: {sec_tokens} tokens < min_tokens_saved={min_tokens_saved}",
                )
            )
            continue

        if budget is not None:
            if budget.exhausted():
                stopped_by_budget = True
                skipped_ids.append(sid)
                audit.append(
                    PruningStepRecord(
                        section_id=sid,
                        token_count=sec_tokens,
                        score_before=current_score,
                        score_after=current_score,
                        drop=0.0,
                        headroom=eff_max_drop,
                        pruned=False,
                        reason=f"stopped by budget: {budget.exhaustion_reason() or 'budget exhausted'}",
                    )
                )
                break
            if not dev_eval_charges_budget:
                try:
                    budget.consume_rollouts(len(dev_ids))
                except BudgetExhaustedError as exc:
                    stopped_by_budget = True
                    skipped_ids.append(sid)
                    audit.append(
                        PruningStepRecord(
                            section_id=sid,
                            token_count=sec_tokens,
                            score_before=current_score,
                            score_after=current_score,
                            drop=0.0,
                            headroom=eff_max_drop,
                            pruned=False,
                            reason=f"stopped by budget: {exc}",
                        )
                    )
                    break

        candidate_sections = {k: v for k, v in kept.items() if k != sid}
        try:
            raw_score = dev_eval_fn(candidate_sections, dev_ids)
        except BudgetExhaustedError as exc:
            stopped_by_budget = True
            skipped_ids.append(sid)
            audit.append(
                PruningStepRecord(
                    section_id=sid,
                    token_count=sec_tokens,
                    score_before=current_score,
                    score_after=current_score,
                    drop=0.0,
                    headroom=eff_max_drop,
                    pruned=False,
                    reason=f"stopped by budget: {exc}",
                )
            )
            break
        dev_evals_run += 1
        cand_score = _score_from_dev_eval(
            raw_score, split=split, context="prune_redundant_components"
        )

        drop_vs_baseline = base_score - cand_score
        drop_vs_current = current_score - cand_score
        effective_drop = max(drop_vs_baseline, drop_vs_current)
        headroom = eff_max_drop - effective_drop

        if effective_drop > eff_max_drop + 1e-12:
            audit.append(
                PruningStepRecord(
                    section_id=sid,
                    token_count=sec_tokens,
                    score_before=current_score,
                    score_after=cand_score,
                    drop=effective_drop,
                    headroom=headroom,
                    pruned=False,
                    reason=(
                        f"kept: removal dropped dev score by {effective_drop:.4f} "
                        f"(> max_drop={eff_max_drop:.4f})"
                    ),
                )
            )
            continue

        if eff_noise > headroom + 1e-12:
            audit.append(
                PruningStepRecord(
                    section_id=sid,
                    token_count=sec_tokens,
                    score_before=current_score,
                    score_after=cand_score,
                    drop=effective_drop,
                    headroom=headroom,
                    pruned=False,
                    reason=(
                        f"kept: noise_floor {eff_noise:.4f} exceeds remaining headroom "
                        f"{headroom:.4f} (drop={effective_drop:.4f}, max_drop={eff_max_drop:.4f})"
                    ),
                )
            )
            continue

        prev_score = current_score
        kept = candidate_sections
        current_score = cand_score
        pruned_ids.append(sid)
        audit.append(
            PruningStepRecord(
                section_id=sid,
                token_count=sec_tokens,
                score_before=prev_score,
                score_after=cand_score,
                drop=effective_drop,
                headroom=headroom,
                pruned=True,
                reason=(
                    f"pruned: saved {sec_tokens} tokens with drop={effective_drop:.4f} "
                    f"and noise_floor={eff_noise:.4f} within max_drop={eff_max_drop:.4f}"
                ),
            )
        )

    tokens_after = sum(estimate_token_count(text) for text in kept.values())
    return PruningReport(
        kept_sections=kept,
        pruned_section_ids=tuple(pruned_ids),
        skipped_section_ids=tuple(skipped_ids),
        baseline_score=base_score,
        final_score=current_score,
        tokens_before=tokens_before,
        tokens_after=tokens_after,
        tokens_saved=max(0, tokens_before - tokens_after),
        noise_floor=eff_noise,
        max_drop=eff_max_drop,
        dev_evals_run=dev_evals_run,
        stopped_by_budget=stopped_by_budget,
        audit=tuple(audit),
    )
