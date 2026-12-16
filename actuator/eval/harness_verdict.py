"""Paired harness evaluation verdict and coupled artifact bundle writer.

Pure stdlib plus :mod:`actuator.eval.stats` and :mod:`actuator.eval.harness_sanity`.
Implements statistically honest, task-clustered evaluation for multi-attempt
agent harness rollouts:

- **Primary metric:** per-task ``avg@k`` (mean correctness across ``k`` attempts
  per task), evaluated with :func:`~actuator.eval.stats.continuous_paired_test`
  (task-level paired bootstrap 95% CI + Wilcoxon signed-rank test). Attempts are
  strictly grouped by ``task_id`` and never pooled as independent items.
- **Descriptive metrics:** unbiased ``pass@1`` and ``pass@k`` via
  :func:`unbiased_pass_at_k`; exact McNemar (:func:`~actuator.eval.stats.paired_verdict_statistics`)
  is applied strictly to single-attempt binary ``pass@1`` (when ``k == 1``) and
  task-level binary ``any-success`` ``pass@k``.
- **Survivorship-guarded efficiency:** unconditional mean/median output tokens,
  reasoning tokens, tool calls, and wall-clock time across all attempts; a free
  cumulative-solved-vs-output-token-budget curve; and a jointly-solved subset
  where all ``k`` attempts pass in both arms, suppressing efficiency delta
  claims whenever ``n_joint < 10``.
- **Coupled delivery bundle:** :func:`write_harness_bundle` packages adapter
  weights (injecting the ``harness-adapter`` model card tag and the
  ``trained_reasoning`` setting), harness patch diffs, verifier manifest,
  verdict JSON, optional receipt, and a SHA256 manifest.
- **Reasoning setting:** the verdict records the reasoning setting the adapter
  was trained at and the one it was judged at, with a plain
  ``reasoning_warning`` when they differ (an adapter used at a lower reasoning
  setting than it was trained at can score below the original model).
"""

from __future__ import annotations

import hashlib
import json
import math
import os
import re
import shutil
import stat
from collections import defaultdict
from collections.abc import Collection, Mapping, Sequence
from pathlib import Path, PurePosixPath, PureWindowsPath
from statistics import median
from typing import Any, Literal

from actuator.errors import ActuatorRefusal
from actuator.eval.harness_sanity import check_trajectory_sanity
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    paired_verdict_statistics,
    significant_regression,
)
from actuator.harness.contracts import (
    HarnessPatchArtifact,
    HarnessVerdictReport,
    RolloutResult,
    normalize_reasoning,
    reasoning_advice,
    reasoning_known,
    reasoning_warning,
)
from actuator.harness.refine import is_scored_rollout

__all__ = [
    "TOKEN_BUDGET_THRESHOLDS",
    "arm_efficiency",
    "evaluate_harness_verdict",
    "read_trained_reasoning",
    "unbiased_pass_at_k",
    "verify_harness_bundle",
    "write_harness_bundle",
]

TOKEN_BUDGET_THRESHOLDS: tuple[int, ...] = (1024, 2048, 4096, 8192, 16384, 32768)

_MIN_JOINT_FOR_EFFICIENCY_CLAIM = 10
_BUNDLE_IGNORE = shutil.ignore_patterns("__pycache__", "*.pyc", ".DS_Store", "training.log")
_ACL_SCOPE_RE = re.compile(r"^(?:public|org|(?:tenant|group):[a-zA-Z0-9._-]{1,64})$")


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact Chen et al. (2021) unbiased ``pass@k`` estimator for arbitrary ``k``.

    Computes ``1 - C(n - c, k) / C(n, k)`` using exact integer combinatorics
    (``math.comb``) for ``n`` total attempts, ``c`` passing attempts, and any
    ``1 <= k <= n`` (including ``k = 1``, ``k = 3``, and ``k = n``).
    """
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    if c == 0:
        return 0.0
    if n - c < k:
        return 1.0
    return 1.0 - (math.comb(n - c, k) / math.comb(n, k))


def _is_pass(rollout: RolloutResult) -> bool:
    return math.isfinite(rollout.correctness) and rollout.correctness >= 1.0


def _group_by_task(
    rollouts: Sequence[RolloutResult],
    *,
    arm_label: str,
    k_attempts: int,
) -> dict[str, list[RolloutResult]]:
    """Group rollouts strictly by ``task_id`` and verify attempt integrity."""
    if not rollouts:
        raise ValueError(f"{arm_label}_rollouts must be non-empty")
    grouped: dict[str, list[RolloutResult]] = defaultdict(list)
    for item in rollouts:
        tid = str(item.task_id).strip()
        if not tid:
            raise ValueError(f"{arm_label}_rollouts contains a rollout with an empty task_id")
        if not math.isfinite(item.correctness):
            raise ValueError(
                f"{arm_label}_rollouts task {tid!r} attempt {item.attempt_idx} has non-finite correctness={item.correctness!r}"
            )
        if not math.isfinite(item.wall_s):
            raise ValueError(
                f"{arm_label}_rollouts task {tid!r} attempt {item.attempt_idx} has non-finite wall_s={item.wall_s!r}"
            )
        grouped[tid].append(item)

    for tid, attempts in grouped.items():
        if len(attempts) != k_attempts:
            raise ValueError(
                f"{arm_label}_rollouts task {tid!r} has {len(attempts)} attempt(s), "
                f"expected k_attempts={k_attempts}"
            )
        seen_idx = {r.attempt_idx for r in attempts}
        if len(seen_idx) != len(attempts):
            raise ValueError(
                f"{arm_label}_rollouts task {tid!r} contains duplicate attempt_idx values"
            )
        attempts.sort(key=lambda r: r.attempt_idx)
    return dict(grouped)


def _mean_median(values: Sequence[float | int]) -> dict[str, float]:
    if not values:
        return {"mean": 0.0, "median": 0.0}
    floats = [float(v) for v in values]
    return {
        "mean": round(math.fsum(floats) / len(floats), 4),
        "median": round(float(median(floats)), 4),
    }


def _pct_delta(base_val: float, cand_val: float) -> float | None:
    if base_val == 0.0:
        return None
    return round(((cand_val - base_val) / base_val) * 100.0, 2)


def arm_efficiency(rollouts: Sequence[RolloutResult]) -> dict[str, Any]:
    """Mean and median output tokens, reasoning tokens, tool calls and seconds per attempt over
    an arm's scored attempts (``n_attempts``), with ``n_unscored`` the attempts that failed on
    this computer and are left out."""
    scored = [r for r in rollouts if is_scored_rollout(r)]
    return {
        "n_attempts": len(scored),
        "n_unscored": len(rollouts) - len(scored),
        "output_tokens": _mean_median([r.output_tokens for r in scored]),
        "reasoning_tokens": _mean_median([r.reasoning_tokens for r in scored]),
        "tool_calls": _mean_median([r.n_tool_calls for r in scored]),
        "wall_s": _mean_median([r.wall_s for r in scored]),
    }


def _token_budget_curve(
    task_ids: Sequence[str],
    base_by_task: Mapping[str, Sequence[RolloutResult]],
    cand_by_task: Mapping[str, Sequence[RolloutResult]],
    *,
    k_attempts: int,
    thresholds: Sequence[int] = TOKEN_BUDGET_THRESHOLDS,
) -> list[dict[str, Any]]:
    """Compute cumulative solve rate vs. output-token budget across all tasks."""
    n_tasks = len(task_ids)
    curve: list[dict[str, Any]] = []
    for budget in thresholds:
        base_avg_sum = 0.0
        cand_avg_sum = 0.0
        base_any = 0
        cand_any = 0
        for tid in task_ids:
            b_solved = sum(
                1 for r in base_by_task[tid] if _is_pass(r) and r.output_tokens <= budget
            )
            c_solved = sum(
                1 for r in cand_by_task[tid] if _is_pass(r) and r.output_tokens <= budget
            )
            base_avg_sum += b_solved / k_attempts
            cand_avg_sum += c_solved / k_attempts
            if b_solved >= 1:
                base_any += 1
            if c_solved >= 1:
                cand_any += 1
        base_rate = base_avg_sum / n_tasks
        cand_rate = cand_avg_sum / n_tasks
        curve.append(
            {
                "max_output_tokens": int(budget),
                "base_avg_solved_rate": round(base_rate, 4),
                "candidate_avg_solved_rate": round(cand_rate, 4),
                "delta_avg_solved_rate": round(cand_rate - base_rate, 4),
                "base_any_solved_rate": round(base_any / n_tasks, 4),
                "candidate_any_solved_rate": round(cand_any / n_tasks, 4),
            }
        )
    return curve


def _summarize_effort_frontier(
    effort_frontier_arms: Mapping[str, Sequence[RolloutResult]],
) -> dict[str, Any]:
    """Summarize multi-effort / thinking-on-off comparison arms for both Base and Candidate.

    By the rule the rest of the verdict uses (``refine.is_scored_rollout``): an attempt that did
    not reach a score on this computer (Docker, a task container or the model server) is left
    out, never averaged as a wrong answer with no tokens; every arm is compared on the same tasks,
    those with a scored attempt in every arm, and what was left out is reported (``n_unscored``
    per arm, ``excluded_task_ids``). With no task scored in every arm the frontier is
    ``unscored``, with no figures."""
    if not effort_frontier_arms:
        return {
            "status": "skipped",
            "reason": "No effort-frontier arms provided.",
            "arms": {},
            "pareto_frontier": [],
        }

    scored_by_arm: dict[str, dict[str, list[RolloutResult]]] = {}
    for arm_name, rollouts in effort_frontier_arms.items():
        by_task: dict[str, list[RolloutResult]] = defaultdict(list)
        for item in rollouts:
            if is_scored_rollout(item):
                by_task[str(item.task_id)].append(item)
        scored_by_arm[arm_name] = by_task
    every_task = sorted(
        {str(item.task_id) for rollouts in effort_frontier_arms.values() for item in rollouts}
    )
    compared_ids = [
        tid for tid in every_task if all(tid in by_task for by_task in scored_by_arm.values())
    ]
    excluded_ids = [tid for tid in every_task if tid not in set(compared_ids)]
    unscored = {
        name: sum(1 for r in rollouts if not is_scored_rollout(r))
        for name, rollouts in effort_frontier_arms.items()
    }
    if not compared_ids:
        return {
            "status": "unscored",
            "reason": (
                "No task had a scored attempt in every effort arm (each attempt that failed on "
                "this computer is left out), so the arms cannot be compared."
            ),
            "arms": {
                name: {
                    "n_rollouts": len(rollouts),
                    "n_scored": sum(len(v) for v in scored_by_arm[name].values()),
                    "n_unscored": unscored[name],
                    "infra_errors": unscored[name],
                }
                for name, rollouts in effort_frontier_arms.items()
            },
            "pareto_frontier": [],
            "excluded_task_ids": excluded_ids,
        }

    arms_out: dict[str, dict[str, Any]] = {}
    for arm_name, rollouts in effort_frontier_arms.items():
        by_task = scored_by_arm[arm_name]
        attempts = [r for tid in compared_ids for r in by_task[tid]]
        task_avgs = [
            math.fsum(r.correctness for r in by_task[tid]) / len(by_task[tid])
            for tid in compared_ids
        ]
        # pass@k on the compared tasks whose every attempt in this arm was scored.
        per_task: dict[str, int] = defaultdict(int)
        for item in rollouts:
            per_task[str(item.task_id)] += 1
        complete = [tid for tid in compared_ids if len(by_task[tid]) == per_task[tid]]
        task_pass_k = [
            unbiased_pass_at_k(
                len(by_task[tid]),
                sum(1 for r in by_task[tid] if _is_pass(r)),
                len(by_task[tid]),
            )
            for tid in complete
        ]
        out_stats = _mean_median([r.output_tokens for r in attempts])
        reas_stats = _mean_median([r.reasoning_tokens for r in attempts])
        tool_stats = _mean_median([r.n_tool_calls for r in attempts])
        wall_stats = _mean_median([r.wall_s for r in attempts])
        arms_out[arm_name] = {
            "n_tasks": len(compared_ids),
            "n_rollouts": len(rollouts),
            "n_scored": len(attempts),
            "n_unscored": unscored[arm_name],
            "avg_at_k": round(math.fsum(task_avgs) / len(task_avgs), 4),
            "pass_at_k": (
                round(math.fsum(task_pass_k) / len(task_pass_k), 4) if task_pass_k else None
            ),
            "n_tasks_all_attempts_scored": len(complete),
            "mean_output_tokens": out_stats["mean"],
            "median_output_tokens": out_stats["median"],
            "mean_reasoning_tokens": reas_stats["mean"],
            "mean_tool_calls": tool_stats["mean"],
            "mean_wall_s": wall_stats["mean"],
            "infra_errors": unscored[arm_name],
        }

    # Compute Pareto-efficient arms (higher avg_at_k, lower mean_output_tokens).
    pareto: list[str] = []
    populated = [(name, data) for name, data in arms_out.items() if data["n_scored"] > 0]
    for name, data in populated:
        dominated = any(
            other_name != name
            and other["avg_at_k"] >= data["avg_at_k"]
            and other["mean_output_tokens"] <= data["mean_output_tokens"]
            and (
                other["avg_at_k"] > data["avg_at_k"]
                or other["mean_output_tokens"] < data["mean_output_tokens"]
            )
            for other_name, other in populated
        )
        if not dominated:
            pareto.append(name)

    lower_names = [name.lower() for name in arms_out]
    has_base = any("base" in name or "ref" in name for name in lower_names)
    has_cand = any(
        "cand" in name or "adapter" in name or "trained" in name or "coopt" in name
        for name in lower_names
    )
    coverage_note = (
        "Both base and candidate arms represented."
        if (has_base and has_cand)
        else "Include both base and candidate effort arms for an apples-to-apples frontier."
    )

    return {
        "status": "evaluated",
        "arms": arms_out,
        "pareto_frontier": sorted(pareto),
        "coverage_note": coverage_note,
        "n_tasks_compared": len(compared_ids),
        "excluded_task_ids": excluded_ids,
    }


def evaluate_harness_verdict(
    base_rollouts: Sequence[RolloutResult],
    candidate_rollouts: Sequence[RolloutResult],
    *,
    k_attempts: int,
    expected_n: int | None = None,
    split_digests: Mapping[str, str] | None = None,
    test_reads: int = 1,
    effort_frontier_arms: Mapping[str, Sequence[RolloutResult]] | None = None,
    alpha: float = ALPHA,
    trained_reasoning: Mapping[str, Any] | None = None,
    evaluated_reasoning: Mapping[str, Any] | None = None,
) -> HarnessVerdictReport:
    """Evaluate Base vs. Candidate rollouts with task-clustered paired statistics.

    ``trained_reasoning`` is the reasoning setting the candidate adapter was trained at and
    ``evaluated_reasoning`` the one both arms were judged at (``{"effort", "thinking"}``,
    :func:`~actuator.harness.contracts.reasoning_setting`; ``None`` records nothing); the report
    carries both and a plain ``reasoning_warning`` when they differ."""
    if k_attempts < 1:
        raise ValueError(f"k_attempts must be >= 1, got {k_attempts}")
    if expected_n is not None and expected_n < 1:
        raise ValueError(f"expected_n must be >= 1 when provided, got {expected_n}")
    if test_reads < 0:
        raise ValueError(f"test_reads cannot be negative, got {test_reads}")

    base_by_task = _group_by_task(base_rollouts, arm_label="base", k_attempts=k_attempts)
    cand_by_task = _group_by_task(candidate_rollouts, arm_label="candidate", k_attempts=k_attempts)

    base_ids = set(base_by_task)
    cand_ids = set(cand_by_task)
    if base_ids != cand_ids:
        only_base = sorted(base_ids - cand_ids)[:5]
        only_cand = sorted(cand_ids - base_ids)[:5]
        raise ValueError(
            "Paired harness evaluation requires identical task_id sets in both arms "
            f"(only in base: {only_base}, only in candidate: {only_cand})."
        )

    task_ids = sorted(base_ids)
    unique_task_ids = len(task_ids)
    if expected_n is not None and unique_task_ids != expected_n:
        raise ValueError(
            f"Raw-JSON audit mismatch: expected_n={expected_n} unique tasks, "
            f"found unique_task_ids={unique_task_ids}."
        )

    base_infra_errors = sum(1 for r in base_rollouts if not is_scored_rollout(r))
    cand_infra_errors = sum(1 for r in candidate_rollouts if not is_scored_rollout(r))
    infra_errors = base_infra_errors + cand_infra_errors
    base_timed_out = sum(1 for r in base_rollouts if getattr(r, "timed_out", None))
    cand_timed_out = sum(1 for r in candidate_rollouts if getattr(r, "timed_out", None))

    # An attempt that failed on this computer (a container, Docker or the model server; no
    # reward) is left out of its task's score, never counted as a wrong answer; a task with no
    # scored attempt in either arm is left out of the paired comparison. Any such failure still
    # makes the verdict indeterminate below.
    base_scored = {tid: [r for r in base_by_task[tid] if is_scored_rollout(r)] for tid in task_ids}
    cand_scored = {tid: [r for r in cand_by_task[tid] if is_scored_rollout(r)] for tid in task_ids}
    compared_ids = [tid for tid in task_ids if base_scored[tid] and cand_scored[tid]]
    unscored_task_ids = [tid for tid in task_ids if not (base_scored[tid] and cand_scored[tid])]
    if not compared_ids:
        raise ActuatorRefusal(
            f"None of the {unique_task_ids} held-back tasks could be scored in both arms: every "
            f"attempt at {'it' if unique_task_ids == 1 else 'them'} failed on this computer (Docker, a task "
            "container or the model server) before a score, so there is nothing to judge. Fix "
            "the cause and judge again.",
            code="refused",
            facts={"tasks": unique_task_ids, "infra_errors": infra_errors},
        )
    # Descriptive pass@m needs every attempt: tasks complete in both arms.
    complete_ids = [
        tid
        for tid in compared_ids
        if len(base_scored[tid]) == k_attempts and len(cand_scored[tid]) == k_attempts
    ]
    n_compared = len(compared_ids)

    # Primary metric: per-task avg@k over scored attempts (never pooling across tasks).
    base_scores = [
        math.fsum(r.correctness for r in base_scored[tid]) / len(base_scored[tid])
        for tid in compared_ids
    ]
    cand_scores = [
        math.fsum(r.correctness for r in cand_scored[tid]) / len(cand_scored[tid])
        for tid in compared_ids
    ]

    base_avg_at_k = math.fsum(base_scores) / n_compared
    cand_avg_at_k = math.fsum(cand_scores) / n_compared
    delta_avg_at_k = cand_avg_at_k - base_avg_at_k

    primary_stats = continuous_paired_test(
        base_scores,
        cand_scores,
        higher_is_better=True,
        alpha=alpha,
    )
    boot_ci = primary_stats.get("bootstrap_ci")
    if isinstance(boot_ci, (list, tuple)) and len(boot_ci) == 2 and boot_ci[0] is not None and boot_ci[1] is not None:
        ci_95_low = float(boot_ci[0])
        ci_95_high = float(boot_ci[1])
    else:
        ci_95_low = 0.0
        ci_95_high = 0.0

    wilcoxon = primary_stats.get("wilcoxon") or {}
    p_value: float | None = (
        float(wilcoxon["p_two_sided"]) if "p_two_sided" in wilcoxon else None
    )

    # Verdict classification: infra errors always yield indeterminate (never regressed/improved).
    sufficient_n = significant_regression(better=0, worse=n_compared, alpha=alpha)
    verdict: Literal["improved", "regressed", "indeterminate", "tied"]
    if infra_errors > 0:
        verdict = "indeterminate"
    elif continuous_significant_regression(primary_stats, alpha=alpha):
        verdict = "regressed"
    elif (
        continuous_significant_improvement(primary_stats, alpha=alpha)
        and ci_95_low > 0.0
    ):
        verdict = "improved"
    elif (
        delta_avg_at_k == 0.0
        and int(primary_stats.get("better", 0)) == 0
        and int(primary_stats.get("worse", 0)) == 0
        and sufficient_n
    ):
        verdict = "tied"
    else:
        verdict = "indeterminate"

    # Descriptive metrics: unbiased pass@1, unbiased pass@k, and strictly scoped McNemar, over
    # the tasks every attempt of which was scored in both arms (all tasks when none failed).
    base_pass_counts = [sum(1 for r in base_by_task[tid] if _is_pass(r)) for tid in complete_ids]
    cand_pass_counts = [sum(1 for r in cand_by_task[tid] if _is_pass(r)) for tid in complete_ids]
    n_complete = len(complete_ids)

    def _mean_pass_at(counts: Sequence[int], m: int) -> float:
        return math.fsum(unbiased_pass_at_k(k_attempts, c, m) for c in counts) / n_complete

    pass_at_1_block: dict[str, Any] | None = None
    pass_at_k_block: dict[str, Any] | None = None
    pass_curve: dict[str, Any] = {}
    mcnemar_any_success: dict[str, Any] | None = None
    mcnemar_pass_at_1: dict[str, Any] | None = None
    if n_complete:
        base_pass_at_1 = _mean_pass_at(base_pass_counts, 1)
        cand_pass_at_1 = _mean_pass_at(cand_pass_counts, 1)
        base_pass_at_k = _mean_pass_at(base_pass_counts, k_attempts)
        cand_pass_at_k = _mean_pass_at(cand_pass_counts, k_attempts)
        pass_curve = {
            f"pass@{m}": {
                "base": round(_mean_pass_at(base_pass_counts, m), 4),
                "candidate": round(_mean_pass_at(cand_pass_counts, m), 4),
            }
            for m in range(1, k_attempts + 1)
        }
        base_any_binary = [1.0 if c >= 1 else 0.0 for c in base_pass_counts]
        cand_any_binary = [1.0 if c >= 1 else 0.0 for c in cand_pass_counts]
        mcnemar_any_success = paired_verdict_statistics(
            base_any_binary, cand_any_binary, alpha=alpha
        )
        if k_attempts == 1:
            base_k1 = [1.0 if _is_pass(base_by_task[tid][0]) else 0.0 for tid in complete_ids]
            cand_k1 = [1.0 if _is_pass(cand_by_task[tid][0]) else 0.0 for tid in complete_ids]
            mcnemar_pass_at_1 = paired_verdict_statistics(base_k1, cand_k1, alpha=alpha)
        pass_at_1_block = {
            "base": round(base_pass_at_1, 4),
            "candidate": round(cand_pass_at_1, 4),
            "delta": round(cand_pass_at_1 - base_pass_at_1, 4),
        }
        pass_at_k_block = {
            "k": k_attempts,
            "base": round(base_pass_at_k, 4),
            "candidate": round(cand_pass_at_k, 4),
            "delta": round(cand_pass_at_k - base_pass_at_k, 4),
            "base_solved_tasks": int(sum(base_any_binary)),
            "candidate_solved_tasks": int(sum(cand_any_binary)),
            "denominator_tasks": n_complete,
        }

    total_attempts = unique_task_ids * k_attempts
    descriptive_metrics: dict[str, Any] = {
        "label": "descriptive_only",
        "pass_at_1": pass_at_1_block,
        "pass_at_k": pass_at_k_block,
        "pass_at_m": pass_curve,
        "mcnemar_pass_at_1": mcnemar_pass_at_1,
        "mcnemar_any_success_pass_at_k": mcnemar_any_success,
        "avg_at_k_stats": {
            "better": int(primary_stats.get("better", 0)),
            "worse": int(primary_stats.get("worse", 0)),
            "ties": int(primary_stats.get("ties", 0)),
            "wilcoxon": wilcoxon,
            "bootstrap_ci": [round(ci_95_low, 4), round(ci_95_high, 4)],
            "alpha": alpha,
        },
        "audit": {
            "expected_n": expected_n,
            "unique_task_ids": unique_task_ids,
            "k_attempts": k_attempts,
            "base_rollouts": len(base_rollouts),
            "candidate_rollouts": len(candidate_rollouts),
            "base_pass_attempts": sum(base_pass_counts),
            "candidate_pass_attempts": sum(cand_pass_counts),
            "total_attempts_per_arm": total_attempts,
            "base_infra_errors": base_infra_errors,
            "candidate_infra_errors": cand_infra_errors,
            "base_timed_out": base_timed_out,
            "candidate_timed_out": cand_timed_out,
            "n_tasks_compared": n_compared,
            "unscored_task_ids": unscored_task_ids,
            "n_tasks_all_attempts_scored": n_complete,
        },
    }

    # Survivorship-guarded efficiency analysis (over scored attempts: one that failed on this
    # computer spent no agent tokens, and counting it would make an arm look cheaper).
    base_uncond = arm_efficiency(base_rollouts)
    cand_uncond = arm_efficiency(candidate_rollouts)
    uncond_deltas = {
        "output_tokens_delta": round(
            cand_uncond["output_tokens"]["mean"] - base_uncond["output_tokens"]["mean"], 4
        ),
        "output_tokens_delta_pct": _pct_delta(
            base_uncond["output_tokens"]["mean"], cand_uncond["output_tokens"]["mean"]
        ),
        "reasoning_tokens_delta": round(
            cand_uncond["reasoning_tokens"]["mean"] - base_uncond["reasoning_tokens"]["mean"], 4
        ),
        "reasoning_tokens_delta_pct": _pct_delta(
            base_uncond["reasoning_tokens"]["mean"], cand_uncond["reasoning_tokens"]["mean"]
        ),
        "tool_calls_delta": round(
            cand_uncond["tool_calls"]["mean"] - base_uncond["tool_calls"]["mean"], 4
        ),
        "tool_calls_delta_pct": _pct_delta(
            base_uncond["tool_calls"]["mean"], cand_uncond["tool_calls"]["mean"]
        ),
        "wall_s_delta": round(cand_uncond["wall_s"]["mean"] - base_uncond["wall_s"]["mean"], 4),
        "wall_s_delta_pct": _pct_delta(base_uncond["wall_s"]["mean"], cand_uncond["wall_s"]["mean"]),
    }

    # Jointly-solved subset: ALL k attempts pass in BOTH arms.
    joint_task_ids = [
        tid
        for tid in complete_ids
        if all(_is_pass(r) for r in base_by_task[tid])
        and all(_is_pass(r) for r in cand_by_task[tid])
    ]
    n_joint = len(joint_task_ids)
    n_joint_share = round(n_joint / n_compared, 4)
    efficiency_claim_suppressed = n_joint < _MIN_JOINT_FOR_EFFICIENCY_CLAIM

    joint_block: dict[str, Any] = {
        "definition": "all_k_attempts_pass_in_both_arms",
        "n_joint": n_joint,
        "n_joint_share": n_joint_share,
        "min_n_joint_for_claim": _MIN_JOINT_FOR_EFFICIENCY_CLAIM,
        "efficiency_claim_suppressed": efficiency_claim_suppressed,
        "suppression_reason": (
            f"n_joint={n_joint} < {_MIN_JOINT_FOR_EFFICIENCY_CLAIM}; jointly-solved subset is "
            "too small to separate efficiency gains from survivorship bias."
            if efficiency_claim_suppressed
            else None
        ),
        "delta_claim": None,
    }
    if n_joint > 0:
        base_joint_tokens = [
            math.fsum(r.output_tokens for r in base_by_task[tid]) / k_attempts
            for tid in joint_task_ids
        ]
        cand_joint_tokens = [
            math.fsum(r.output_tokens for r in cand_by_task[tid]) / k_attempts
            for tid in joint_task_ids
        ]
        base_joint_tools = [
            math.fsum(r.n_tool_calls for r in base_by_task[tid]) / k_attempts
            for tid in joint_task_ids
        ]
        cand_joint_tools = [
            math.fsum(r.n_tool_calls for r in cand_by_task[tid]) / k_attempts
            for tid in joint_task_ids
        ]
        base_joint_wall = [
            math.fsum(r.wall_s for r in base_by_task[tid]) / k_attempts for tid in joint_task_ids
        ]
        cand_joint_wall = [
            math.fsum(r.wall_s for r in cand_by_task[tid]) / k_attempts for tid in joint_task_ids
        ]
        b_tok_stats = _mean_median(base_joint_tokens)
        c_tok_stats = _mean_median(cand_joint_tokens)
        b_tool_stats = _mean_median(base_joint_tools)
        c_tool_stats = _mean_median(cand_joint_tools)
        b_wall_stats = _mean_median(base_joint_wall)
        c_wall_stats = _mean_median(cand_joint_wall)
        joint_block["base"] = {
            "output_tokens": b_tok_stats,
            "tool_calls": b_tool_stats,
            "wall_s": b_wall_stats,
        }
        joint_block["candidate"] = {
            "output_tokens": c_tok_stats,
            "tool_calls": c_tool_stats,
            "wall_s": c_wall_stats,
        }
        if not efficiency_claim_suppressed:
            tok_test = continuous_paired_test(
                base_joint_tokens,
                cand_joint_tokens,
                higher_is_better=False,
                alpha=alpha,
            )
            joint_block["delta_claim"] = {
                "output_tokens_delta": round(c_tok_stats["mean"] - b_tok_stats["mean"], 4),
                "output_tokens_delta_pct": _pct_delta(b_tok_stats["mean"], c_tok_stats["mean"]),
                "tool_calls_delta": round(c_tool_stats["mean"] - b_tool_stats["mean"], 4),
                "tool_calls_delta_pct": _pct_delta(b_tool_stats["mean"], c_tool_stats["mean"]),
                "wall_s_delta": round(c_wall_stats["mean"] - b_wall_stats["mean"], 4),
                "wall_s_delta_pct": _pct_delta(b_wall_stats["mean"], c_wall_stats["mean"]),
                "tokens_significantly_lower": continuous_significant_improvement(
                    tok_test, alpha=alpha
                ),
                "tokens_p_two_sided": round(
                    float((tok_test.get("wilcoxon") or {}).get("p_two_sided", 1.0)), 6
                ),
            }

    efficiency: dict[str, Any] = {
        "unconditional": {
            "base": base_uncond,
            "candidate": cand_uncond,
            "deltas": uncond_deltas,
        },
        "token_budget_curve": (
            _token_budget_curve(complete_ids, base_by_task, cand_by_task, k_attempts=k_attempts)
            if complete_ids
            else []
        ),
        "jointly_solved": joint_block,
        # Top-level convenience mirrors for downstream callers & tests.
        "n_joint": n_joint,
        "n_joint_share": n_joint_share,
        "efficiency_claim_suppressed": efficiency_claim_suppressed,
    }

    effort_frontier = (
        None
        if effort_frontier_arms is None
        else _summarize_effort_frontier(effort_frontier_arms)
    )

    base_sanity = check_trajectory_sanity(base_rollouts)
    cand_sanity = check_trajectory_sanity(candidate_rollouts)
    sanity: dict[str, Any] = {
        "passed": bool(cand_sanity["passed"]),
        "base": base_sanity,
        "candidate": cand_sanity,
    }

    return HarnessVerdictReport(
        primary_metric="avg@k",
        k_attempts=k_attempts,
        n_test=unique_task_ids,
        unique_task_ids=unique_task_ids,
        infra_errors=infra_errors,
        base_avg_at_k=base_avg_at_k,
        candidate_avg_at_k=cand_avg_at_k,
        delta_avg_at_k=delta_avg_at_k,
        ci_95_low=ci_95_low,
        ci_95_high=ci_95_high,
        p_value=p_value,
        verdict=verdict,
        descriptive_metrics=descriptive_metrics,
        efficiency=efficiency,
        effort_frontier=effort_frontier,
        sanity=sanity,
        split_digests=dict(split_digests or {}),
        test_reads=test_reads,
        trained_reasoning=normalize_reasoning(trained_reasoning),
        evaluated_reasoning=normalize_reasoning(evaluated_reasoning),
        reasoning_warning=reasoning_warning(trained_reasoning, evaluated_reasoning),
    )


def _validate_acl_scope_str(scope: str) -> str:
    text = str(scope).strip()
    if not _ACL_SCOPE_RE.fullmatch(text):
        raise ValueError(
            f"invalid acl_scope {scope!r}; expected 'public', 'org', 'tenant:<id>', or 'group:<id>'"
        )
    return text


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_model_from_adapter_dir(adapter_dir: Path) -> str | None:
    cfg_path = adapter_dir / "adapter_config.json"
    if not cfg_path.is_file():
        return None
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    if not isinstance(cfg, dict):
        return None
    name = str(cfg.get("base_model_name_or_path") or "").strip()
    if not name or Path(name).expanduser().is_dir():
        return None
    return name


def _trained_reasoning_line(trained_reasoning: Mapping[str, Any]) -> str:
    """The ``trained_reasoning`` frontmatter line: a JSON object, which YAML reads as a mapping."""
    return "trained_reasoning: " + json.dumps(
        normalize_reasoning(trained_reasoning), sort_keys=True
    )


def _set_yaml_key_line(lines: list[str], key: str, line: str) -> list[str]:
    """Replace top-level ``key:`` (and its indented continuation lines) in frontmatter ``lines``
    with ``line``, or append it, without requiring PyYAML."""
    out: list[str] = []
    skipping = False
    for item in lines:
        if skipping and (item.startswith((" ", "\t", "- ")) or not item.strip()):
            continue
        skipping = False
        if item.startswith(f"{key}:"):
            skipping = True
            continue
        out.append(item)
    out.append(line)
    return out


def _inject_harness_adapter_tag(
    adapter_dir: Path,
    trained_reasoning: Mapping[str, Any] | None = None,
) -> Path:
    """Ensure ``adapter_dir / 'README.md'`` carries the ``harness-adapter`` YAML tag and the
    ``trained_reasoning`` the adapter was trained at (``{"effort", "thinking"}``, nulls when it
    was not recorded)."""
    readme = adapter_dir / "README.md"
    tag = "harness-adapter"
    reasoning_line = _trained_reasoning_line(trained_reasoning or {})

    if not readme.is_file():
        base_model = _base_model_from_adapter_dir(adapter_dir)
        lines = ["---"]
        if base_model:
            lines.append(f"base_model: {base_model}")
        advice = reasoning_advice(trained_reasoning)
        lines.extend(
            [
                "library_name: peft",
                "tags:",
                "- actuator",
                "- lora",
                f"- {tag}",
                reasoning_line,
                "---",
                "",
                "# Harness Adapter",
                "",
                "LoRA adapter trained and verified with Actuator.",
                "",
                *([advice, ""] if advice else []),
            ]
        )
        readme.write_text("\n".join(lines), encoding="utf-8")
        return readme

    content = readme.read_text(encoding="utf-8")
    if content.startswith(("---\n", "---\r\n")):
        sep = "\r\n" if content.startswith("---\r\n") else "\n"
        parts = content.split(f"{sep}---", 1)
        if len(parts) == 2:
            header_body = parts[0].split(sep, 1)[1] if sep in parts[0] else ""
            tail = parts[1]
            header_lines = header_body.splitlines()
            updated_lines = _set_yaml_key_line(
                _ensure_tag_in_yaml_lines(header_lines, tag), "trained_reasoning", reasoning_line
            )
            rebuilt = "---" + sep + sep.join(updated_lines) + f"{sep}---" + tail
            readme.write_text(rebuilt, encoding="utf-8")
            return readme

    # Existing README without YAML frontmatter: prepend clean frontmatter.
    base_model = _base_model_from_adapter_dir(adapter_dir)
    prefix = ["---"]
    if base_model:
        prefix.append(f"base_model: {base_model}")
    prefix.extend(
        [
            "library_name: peft",
            "tags:",
            "- actuator",
            "- lora",
            f"- {tag}",
            reasoning_line,
            "---",
            "",
        ]
    )
    readme.write_text("\n".join(prefix) + content, encoding="utf-8")
    return readme


def _ensure_tag_in_yaml_lines(lines: list[str], tag: str) -> list[str]:
    """Insert ``tag`` into frontmatter ``tags:`` without requiring PyYAML."""
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("tags:"):
            continue
        rest = stripped[len("tags:") :].strip()
        # Inline list: tags: [a, b]
        if rest.startswith("[") and rest.endswith("]"):
            inner = rest[1:-1].strip()
            existing = [item.strip().strip("'\"") for item in inner.split(",") if item.strip()]
            if tag in existing:
                return lines
            existing.append(tag)
            indent = line[: len(line) - len(line.lstrip())]
            out = list(lines)
            out[idx] = f"{indent}tags: [{', '.join(existing)}]"
            return out

        # Block list: tags:\n  - a\n  - b
        if not rest:
            insert_at = idx + 1
            item_indent = ""
            while insert_at < len(lines):
                cand = lines[insert_at]
                cand_strip = cand.strip()
                if cand_strip.startswith("- "):
                    item_val = cand_strip[2:].strip().strip("'\"")
                    if item_val == tag:
                        return lines
                    item_indent = cand[: len(cand) - len(cand.lstrip())]
                    insert_at += 1
                elif not cand_strip:
                    insert_at += 1
                else:
                    break
            out = list(lines)
            out.insert(insert_at, f"{item_indent}- {tag}")
            return out

    # No tags: key found in frontmatter.
    out = list(lines)
    out.extend(["tags:", f"- {tag}"])
    return out


def _copy_tree_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_BUNDLE_IGNORE)


def write_harness_bundle(
    out_dir: Path | str,
    *,
    adapter_dir: Path | None,
    harness_patch: HarnessPatchArtifact | None,
    verifiers_manifest: Mapping[str, Any],
    verdict: HarnessVerdictReport | None,
    receipt_path: Path | None = None,
    acl_scope: str = "org",
    trained_reasoning: Mapping[str, Any] | None = None,
) -> Path:
    """Write a coupled, SHA256-digested delivery bundle to ``<out_dir>/bundle/``.

    The manifest and the adapter's model card carry ``trained_reasoning``: the setting given,
    else the one the verdict or the receipt recorded, else nulls (not recorded)."""
    clean_acl = _validate_acl_scope_str(acl_scope)
    bundle_reasoning = _bundle_trained_reasoning(trained_reasoning, verdict, receipt_path)
    bundle_dir = Path(out_dir).expanduser() / "bundle"
    if bundle_dir.exists():
        resolved_bundle = bundle_dir.resolve()
        input_paths = [
            p.expanduser().resolve()
            for p in (
                adapter_dir,
                harness_patch.patch_dir if harness_patch is not None else None,
                receipt_path,
            )
            if p is not None and p.expanduser().exists()
        ]
        if not any(
            inp == resolved_bundle or resolved_bundle in inp.parents for inp in input_paths
        ):
            shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    has_adapter = adapter_dir is not None
    has_patch = harness_patch is not None

    if has_adapter:
        src_adapter = Path(adapter_dir).expanduser()
        if not src_adapter.is_dir():
            raise FileNotFoundError(f"adapter_dir does not exist or is not a directory: {src_adapter}")
        dst_adapter = bundle_dir / "adapter"
        _copy_tree_contents(src_adapter, dst_adapter)
        _inject_harness_adapter_tag(dst_adapter, bundle_reasoning)

    if has_patch:
        assert harness_patch is not None
        dst_patch = bundle_dir / "harness_patch"
        dst_patch.mkdir(parents=True, exist_ok=True)
        src_patch_dir = Path(harness_patch.patch_dir).expanduser()
        if src_patch_dir.is_dir():
            _copy_tree_contents(src_patch_dir, dst_patch)
        (dst_patch / "patch_metadata.json").write_text(
            json.dumps(harness_patch.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )
        (dst_patch / "patch.diff").write_text(
            harness_patch.diff_text,
            encoding="utf-8",
        )

    verifiers_dir = bundle_dir / "verifiers"
    verifiers_dir.mkdir(parents=True, exist_ok=True)
    (verifiers_dir / "manifest.json").write_text(
        json.dumps(dict(verifiers_manifest), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )

    has_verdict = verdict is not None
    if verdict is not None:
        (bundle_dir / "verdict.json").write_text(
            json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n",
            encoding="utf-8",
        )

    has_receipt = False
    if receipt_path is not None:
        src_receipt = Path(receipt_path).expanduser()
        if not src_receipt.is_file():
            raise FileNotFoundError(f"receipt_path does not exist: {src_receipt}")
        shutil.copyfile(src_receipt, bundle_dir / "receipt.json")
        has_receipt = True

    artifact_kind: Literal["bundle", "harness_patch", "model"]
    if has_adapter and has_patch:
        artifact_kind = "bundle"
    elif has_patch:
        artifact_kind = "harness_patch"
    elif has_adapter:
        artifact_kind = "model"
    else:
        artifact_kind = "bundle"

    manifest_path = bundle_dir / "bundle_manifest.json"
    file_digests: dict[str, dict[str, Any]] = {}
    for path in sorted(p for p in bundle_dir.rglob("*") if p.is_file()):
        if path == manifest_path:
            continue
        rel = path.relative_to(bundle_dir).as_posix()
        file_digests[rel] = {
            "sha256": _sha256_file(path),
            "bytes": path.stat().st_size,
        }

    bundle_sha256 = hashlib.sha256(
        json.dumps(file_digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()

    manifest: dict[str, Any] = {
        "schema": "actuator.harness_bundle/v1",
        "artifact_kind": artifact_kind,
        "acl_scope": clean_acl,
        "has_adapter": has_adapter,
        "has_harness_patch": has_patch,
        "has_verdict": has_verdict,
        "has_receipt": has_receipt,
        "trained_reasoning": bundle_reasoning,
        "verdict_summary": (
            {
                "primary_metric": verdict.primary_metric,
                "verdict": verdict.verdict,
                "base_avg_at_k": round(verdict.base_avg_at_k, 4),
                "candidate_avg_at_k": round(verdict.candidate_avg_at_k, 4),
                "delta_avg_at_k": round(verdict.delta_avg_at_k, 4),
                "ci_95": [round(verdict.ci_95_low, 4), round(verdict.ci_95_high, 4)],
                "k_attempts": verdict.k_attempts,
                "n_test": verdict.n_test,
                "infra_errors": verdict.infra_errors,
                "reasoning_warning": verdict.reasoning_warning,
            }
            if verdict is not None
            else None
        ),
        "files": file_digests,
        "bundle_sha256": bundle_sha256,
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
    )
    return bundle_dir


def _read_json_object(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _bundle_trained_reasoning(
    explicit: Mapping[str, Any] | None,
    verdict: HarnessVerdictReport | None,
    receipt_path: Path | None,
) -> dict[str, Any]:
    if explicit is not None:
        return normalize_reasoning(explicit)
    if verdict is not None and reasoning_known(verdict.trained_reasoning):
        return normalize_reasoning(verdict.trained_reasoning)
    if receipt_path is not None:
        receipt = _read_json_object(Path(receipt_path).expanduser()) or {}
        if reasoning_known(receipt.get("trained_reasoning")):
            return normalize_reasoning(receipt["trained_reasoning"])
    return normalize_reasoning(None)


def _frontmatter_trained_reasoning(readme: Path) -> dict[str, Any] | None:
    """``trained_reasoning`` from a model card's YAML frontmatter, in any YAML form: the
    one-line JSON mapping the bundle writes (:func:`_trained_reasoning_line`) and the block
    mapping the Hub card writes (``ModelCardData.to_yaml``, ``actuators/hub._card``)."""
    import yaml

    if not readme.is_file():
        return None
    try:
        lines = readme.read_text(encoding="utf-8").splitlines()
    except (OSError, UnicodeDecodeError):
        return None
    if not lines or lines[0].strip() != "---":
        return None
    end = next((i for i in range(1, len(lines)) if lines[i].strip() == "---"), None)
    if end is None:
        return None
    try:
        header = yaml.safe_load("\n".join(lines[1:end]))
    except yaml.YAMLError:
        return None
    value = header.get("trained_reasoning") if isinstance(header, dict) else None
    return value if isinstance(value, dict) else None


def read_trained_reasoning(path: Path | str) -> dict[str, Any] | None:
    """The ``trained_reasoning`` Actuator recorded for the adapter at ``path``: a delivery bundle
    (its ``bundle_manifest.json``), a folder holding one at ``bundle/``, a run folder (its
    ``receipt.json``), or an adapter folder (its model card's frontmatter). ``None`` when none
    is recorded, as for another tool's adapter."""
    root = Path(path).expanduser()
    if root.is_file():
        root = root.parent
    candidates = [
        root / "bundle_manifest.json",
        root / "bundle" / "bundle_manifest.json",
        root / "receipt.json",
    ]
    if root.name == "adapter":  # a bundle's own adapter folder
        candidates.append(root.parent / "bundle_manifest.json")
    for candidate in candidates:
        doc = _read_json_object(candidate)
        if doc is not None and "trained_reasoning" in doc:
            return normalize_reasoning(doc["trained_reasoning"])
    for readme in (root / "README.md", root / "adapter" / "README.md"):
        found = _frontmatter_trained_reasoning(readme)
        if found is not None:
            return normalize_reasoning(found)
    return None


_LINK_REPARSE_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)


def _is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS


def validate_artifact_relpath(
    rel: Any,
    *,
    forbidden_names: Collection[str] = (),
    label: str = "bundle manifest",
) -> tuple[PurePosixPath | None, str | None]:
    """Validate that a manifest key is a canonical relative POSIX file path inside an artifact."""
    if not isinstance(rel, str) or not rel or "\x00" in rel or "\\" in rel:
        return None, f"Invalid {label} path: {rel!r}"
    if (
        Path(rel).is_absolute()
        or PurePosixPath(rel).is_absolute()
        or PureWindowsPath(rel).is_absolute()
    ):
        return None, f"Absolute path not allowed in {label}: {rel!r}"
    posix = PurePosixPath(rel)
    if not posix.parts or any(part in ("", ".", "..") for part in posix.parts):
        return None, f"Path traversal not allowed in {label}: {rel!r}"
    if posix.as_posix() != rel:
        return None, f"Non-canonical path not allowed in {label}: {rel!r}"
    if rel in forbidden_names:
        return None, f"{rel} must not list itself in files."
    return posix, None


def _validate_bundle_relpath(rel: Any) -> tuple[PurePosixPath | None, str | None]:
    """Validate that a manifest key is a canonical relative POSIX file path inside the bundle."""
    return validate_artifact_relpath(
        rel,
        forbidden_names=("bundle_manifest.json",),
        label="bundle manifest",
    )


def copy_tree_resolved_safe(
    src: Path | str,
    dst: Path | str,
    *,
    ignore_names: Collection[str] = (".git",),
) -> None:
    """Copy directory ``src`` into ``dst`` as plain regular files with zero symlinks left behind.

    Safe symlinks whose resolved targets remain strictly inside ``src`` are dereferenced into
    regular files/directories (with symlink-loop detection). Escaping, dangling, or non-regular
    symlinks raise :class:`ValueError`.
    """
    src_root = Path(src).expanduser()
    dst_root = Path(dst).expanduser()
    resolved_src = src_root.resolve(strict=True)
    if not resolved_src.is_dir():
        raise ValueError(f"Source path is not a directory: {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)
    ignored = set(ignore_names)

    def _copy_dir(cur_src: Path, cur_dst: Path, rel_prefix: str, active_dirs: frozenset[tuple[int, int]]) -> None:
        cur_dst.mkdir(parents=True, exist_ok=True)
        with os.scandir(cur_src) as entries:
            ordered = sorted(entries, key=lambda e: e.name)
        for entry in ordered:
            name = entry.name
            if name in ignored:
                continue
            rel_posix = f"{rel_prefix}{name}"
            posix, err = validate_artifact_relpath(rel_posix, label="harness_patch")
            if err is not None or posix is None:
                raise ValueError(err or f"Invalid relative path: {rel_posix!r}")
            src_path = cur_src / name
            dst_path = cur_dst / name
            try:
                lst = os.lstat(src_path)
            except OSError as exc:
                raise ValueError(f"Could not stat {rel_posix!r}: {exc.strerror or exc}") from exc
            if _is_symlink_stat(lst):
                try:
                    resolved_target = src_path.resolve(strict=True)
                except OSError as exc:
                    raise ValueError(
                        f"Dangling or unreadable symlink not allowed in harness_patch: {rel_posix}"
                    ) from exc
                if not resolved_target.is_relative_to(resolved_src):
                    raise ValueError(
                        f"Symlink escapes editable root and cannot be promoted: {rel_posix}"
                    )
                target_st = os.stat(resolved_target)
                if stat.S_ISDIR(target_st.st_mode):
                    dir_key = (target_st.st_dev, target_st.st_ino)
                    if dir_key in active_dirs:
                        raise ValueError(f"Symlink directory cycle detected: {rel_posix}")
                    _copy_dir(resolved_target, dst_path, f"{rel_posix}/", active_dirs | {dir_key})
                elif stat.S_ISREG(target_st.st_mode):
                    shutil.copy2(resolved_target, dst_path)
                else:
                    raise ValueError(
                        f"Symlink target is not a regular file or directory: {rel_posix}"
                    )
            elif stat.S_ISDIR(lst.st_mode):
                dir_key = (lst.st_dev, lst.st_ino)
                _copy_dir(src_path, dst_path, f"{rel_posix}/", active_dirs | {dir_key})
            elif stat.S_ISREG(lst.st_mode):
                shutil.copy2(src_path, dst_path)
            else:
                raise ValueError(f"Non-regular file not allowed in harness_patch: {rel_posix}")

    root_st = os.stat(resolved_src)
    _copy_dir(resolved_src, dst_root, "", frozenset({(root_st.st_dev, root_st.st_ino)}))


def compute_harness_patch_files_manifest(
    patch_dir: Path | str,
    *,
    exclude: Collection[str] = ("manifest.json", "patch_metadata.json"),
) -> dict[str, dict[str, Any]]:
    """Compute a canonical sorted ``{rel_posix: {"sha256": hex, "bytes": int}}`` digest map for
    every regular file in ``patch_dir`` (outside ``exclude``), rejecting symlinks, non-regular
    entries, invalid paths, and escapes outside ``patch_dir``."""
    root = Path(patch_dir).expanduser()
    try:
        root_st = os.lstat(root)
    except OSError as exc:
        raise ValueError(f"Missing harness_patch directory: {root}") from exc
    if _is_symlink_stat(root_st) or not stat.S_ISDIR(root_st.st_mode):
        raise ValueError(f"harness_patch must be a regular directory: {root}")
    resolved_root = root.resolve(strict=True)
    excluded = set(exclude)

    digests: dict[str, dict[str, Any]] = {}
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        with os.scandir(folder) as entries:
            names = sorted(entry.name for entry in entries)
        for name in names:
            rel_posix = f"{prefix}{name}"
            posix, err = validate_artifact_relpath(rel_posix, label="harness_patch")
            if err is not None or posix is None:
                raise ValueError(err or f"Invalid harness_patch path: {rel_posix!r}")
            entry_path = folder / name
            entry_st = os.lstat(entry_path)
            if _is_symlink_stat(entry_st):
                raise ValueError(f"Symlink not allowed inside harness_patch: {rel_posix}")
            if stat.S_ISDIR(entry_st.st_mode):
                pending.append((entry_path, f"{rel_posix}/"))
            elif stat.S_ISREG(entry_st.st_mode):
                resolved_entry = entry_path.resolve(strict=True)
                if not resolved_entry.is_relative_to(resolved_root):
                    raise ValueError(f"harness_patch file escapes patch directory: {rel_posix}")
                if rel_posix not in excluded:
                    digests[rel_posix] = {
                        "sha256": _sha256_file(entry_path),
                        "bytes": int(entry_st.st_size),
                    }
            else:
                raise ValueError(f"Non-regular file not allowed inside harness_patch: {rel_posix}")

    return {k: digests[k] for k in sorted(digests)}


def verify_harness_bundle(bundle_dir: Path | str) -> tuple[bool, list[str]]:
    """Verify every file SHA256 digest, path confinement, and exact regular-file parity in
    ``bundle_manifest.json`` (rejecting symlinks, path traversal, and extra unmanifested files)."""
    root = Path(bundle_dir).expanduser()
    try:
        root_st = os.lstat(root)
    except OSError:
        return False, [f"Missing bundle directory: {root}."]
    if _is_symlink_stat(root_st):
        return False, [f"Bundle directory cannot be a symlink: {root}."]
    if not stat.S_ISDIR(root_st.st_mode):
        return False, [f"Bundle path is not a directory: {root}."]

    resolved_root = root.resolve()
    manifest_path = root / "bundle_manifest.json"
    try:
        manifest_st = os.lstat(manifest_path)
    except OSError:
        return False, [f"Missing bundle_manifest.json in {root}."]
    if _is_symlink_stat(manifest_st) or not stat.S_ISREG(manifest_st.st_mode):
        return False, [f"bundle_manifest.json must be a regular file inside {root}."]
    if not manifest_path.resolve().is_relative_to(resolved_root):
        return False, [f"bundle_manifest.json escapes bundle directory {root}."]

    try:
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        return False, [f"Could not parse {manifest_path}: {exc}"]
    if not isinstance(manifest, dict):
        return False, ["bundle_manifest.json must contain a JSON object."]

    files = manifest.get("files")
    if not isinstance(files, dict):
        return False, ["bundle_manifest.json is missing a 'files' map."]

    problems: list[str] = []
    valid_manifest_keys: set[str] = set()
    for rel, info in sorted(files.items()):
        posix, path_err = _validate_bundle_relpath(rel)
        if path_err is not None or posix is None:
            problems.append(path_err or f"Invalid bundle manifest path: {rel!r}")
            continue
        cur = root
        component_err: str | None = None
        last_st: os.stat_result | None = None
        for part in posix.parts:
            cur = cur / part
            try:
                last_st = os.lstat(cur)
            except FileNotFoundError:
                component_err = f"Missing bundle file: {rel}"
                break
            except OSError as exc:
                component_err = f"Could not inspect bundle file {rel}: {exc.strerror or exc}"
                break
            if _is_symlink_stat(last_st):
                component_err = f"Symlink not allowed in bundle path: {rel}"
                break
        if component_err is not None or last_st is None:
            problems.append(component_err or f"Missing bundle file: {rel}")
            continue
        if not stat.S_ISREG(last_st.st_mode):
            problems.append(f"Bundle entry is not a regular file: {rel}")
            continue
        target = root / posix
        try:
            resolved_target = target.resolve(strict=True)
        except OSError as exc:
            problems.append(f"Could not resolve bundle file {rel}: {exc.strerror or exc}")
            continue
        if not resolved_target.is_relative_to(resolved_root):
            problems.append(f"Bundle file escapes bundle directory: {rel}")
            continue

        valid_manifest_keys.add(rel)
        expected = info.get("sha256") if isinstance(info, dict) else None
        if not isinstance(expected, str) or not expected:
            problems.append(f"Missing SHA256 digest in manifest for {rel}")
            continue
        actual = _sha256_file(target)
        if actual != expected:
            problems.append(f"SHA256 mismatch for {rel}: expected {expected}, got {actual}")
        expected_bytes = info.get("bytes") if isinstance(info, dict) else None
        if (
            isinstance(expected_bytes, int)
            and not isinstance(expected_bytes, bool)
            and last_st.st_size != expected_bytes
        ):
            problems.append(
                f"Size mismatch for {rel}: expected {expected_bytes} bytes, got {last_st.st_size}"
            )

    # Walk bundle directory without following symlinks to reject any symlink, non-regular entry,
    # or extra unmanifested file inside the bundle root.
    disk_files: set[str] = set()
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as entries:
                names = sorted(entry.name for entry in entries)
        except OSError as exc:
            problems.append(f"Could not scan bundle folder {prefix or '.'}: {exc.strerror or exc}")
            continue
        for entry_name in names:
            entry_path = folder / entry_name
            rel_posix = f"{prefix}{entry_name}"
            try:
                entry_st = os.lstat(entry_path)
            except OSError as exc:
                problems.append(f"Could not stat {rel_posix}: {exc.strerror or exc}")
                continue
            if _is_symlink_stat(entry_st):
                problems.append(f"Symlink not allowed inside bundle: {rel_posix}")
                continue
            if stat.S_ISDIR(entry_st.st_mode):
                pending.append((entry_path, f"{rel_posix}/"))
            elif stat.S_ISREG(entry_st.st_mode):
                try:
                    resolved_entry = entry_path.resolve(strict=True)
                except OSError as exc:
                    problems.append(f"Could not resolve {rel_posix}: {exc.strerror or exc}")
                    continue
                if not resolved_entry.is_relative_to(resolved_root):
                    problems.append(f"Bundle file escapes bundle directory: {rel_posix}")
                    continue
                if rel_posix != "bundle_manifest.json":
                    disk_files.add(rel_posix)
            else:
                problems.append(f"Non-regular file not allowed inside bundle: {rel_posix}")

    for extra in sorted(disk_files - valid_manifest_keys):
        problems.append(f"Unmanifested extra file in bundle: {extra}")

    expected_bundle_sha = manifest.get("bundle_sha256")
    actual_bundle_sha = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if expected_bundle_sha != actual_bundle_sha:
        problems.append(
            f"bundle_sha256 mismatch: expected {expected_bundle_sha}, got {actual_bundle_sha}"
        )

    return not problems, problems
