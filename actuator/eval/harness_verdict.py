"""Paired task-clustered harness evaluation verdict and SHA256 delivery bundle writer."""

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
from actuator.eval.sanity import check_trajectory_sanity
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
_ACL_SCOPE_RE = re.compile(r"^(?:public|org|[a-z0-9][a-z0-9._-]{0,31}:[a-zA-Z0-9._/-]{1,128})$")
_LINK_REPARSE_TAGS = (
    getattr(stat, "IO_REPARSE_TAG_SYMLINK", 0xA000000C),
    getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", 0xA0000003),
)


def unbiased_pass_at_k(n: int, c: int, k: int) -> float:
    """Exact Chen et al. (2021) unbiased ``pass@k`` estimator ``1 - C(n - c, k) / C(n, k)``."""
    if n <= 0:
        raise ValueError(f"n must be positive, got {n}")
    if k <= 0 or k > n:
        raise ValueError(f"k must satisfy 1 <= k <= n ({n}), got {k}")
    if c < 0 or c > n:
        raise ValueError(f"c must satisfy 0 <= c <= n ({n}), got {c}")
    return 0.0 if c == 0 else (1.0 if n - c < k else 1.0 - math.comb(n - c, k) / math.comb(n, k))


def _is_pass(rollout: RolloutResult) -> bool:
    return math.isfinite(rollout.correctness) and rollout.correctness >= 1.0


def _group_by_task(
    rollouts: Sequence[RolloutResult], *, arm_label: str, k_attempts: int
) -> dict[str, list[RolloutResult]]:
    if not rollouts:
        raise ValueError(f"{arm_label}_rollouts must be non-empty")
    grouped: dict[str, list[RolloutResult]] = defaultdict(list)
    for item in rollouts:
        tid = str(item.task_id).strip()
        if not tid:
            raise ValueError(f"{arm_label}_rollouts contains a rollout with an empty task_id")
        if not math.isfinite(item.correctness):
            raise ValueError(
                (
                    f"{arm_label}_rollouts task {tid!r} attempt {item.attempt_idx} has "
                    f"non-finite correctness={item.correctness!r}"
                )
            )
        if not math.isfinite(item.wall_s):
            raise ValueError(
                (
                    f"{arm_label}_rollouts task {tid!r} attempt {item.attempt_idx} has "
                    f"non-finite wall_s={item.wall_s!r}"
                )
            )
        grouped[tid].append(item)
    for tid, attempts in grouped.items():
        if len(attempts) != k_attempts:
            raise ValueError(
                (
                    f"{arm_label}_rollouts task {tid!r} has {len(attempts)} attempt(s), "
                    f"expected k_attempts={k_attempts}"
                )
            )
        if len({r.attempt_idx for r in attempts}) != len(attempts):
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
    return None if base_val == 0.0 else round(((cand_val - base_val) / base_val) * 100.0, 2)


def arm_efficiency(rollouts: Sequence[RolloutResult]) -> dict[str, Any]:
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
    n_tasks = len(task_ids)
    curve: list[dict[str, Any]] = []
    for budget in thresholds:
        base_avg = cand_avg = 0.0
        base_any = cand_any = 0
        for tid in task_ids:
            bs = sum(1 for r in base_by_task[tid] if _is_pass(r) and r.output_tokens <= budget)
            cs = sum(1 for r in cand_by_task[tid] if _is_pass(r) and r.output_tokens <= budget)
            base_avg = base_avg + bs / k_attempts
            cand_avg = cand_avg + cs / k_attempts
            base_any = base_any + int(bs >= 1)
            cand_any = cand_any + int(cs >= 1)
        br = base_avg / n_tasks
        cr = cand_avg / n_tasks
        curve.append(
            {
                "max_output_tokens": int(budget),
                "base_avg_solved_rate": round(br, 4),
                "candidate_avg_solved_rate": round(cr, 4),
                "delta_avg_solved_rate": round(cr - br, 4),
                "base_any_solved_rate": round(base_any / n_tasks, 4),
                "candidate_any_solved_rate": round(cand_any / n_tasks, 4),
            }
        )
    return curve


def _summarize_effort_frontier(
    effort_frontier_arms: Mapping[str, Sequence[RolloutResult]],
) -> dict[str, Any]:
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
    every_task = sorted({str(r.task_id) for rs in effort_frontier_arms.values() for r in rs})
    compared_ids = [tid for tid in every_task if all(tid in bt for bt in scored_by_arm.values())]
    excluded_ids = [tid for tid in every_task if tid not in set(compared_ids)]
    unscored = {
        name: sum(1 for r in rs if not is_scored_rollout(r))
        for name, rs in effort_frontier_arms.items()
    }
    if not compared_ids:
        return {
            "status": "unscored",
            "reason": (
                "No task had a scored attempt in every effort arm (each attempt that failed "
                "on this computer is left out), so the arms cannot be compared."
            ),
            "arms": {
                n: {
                    "n_rollouts": len(rs),
                    "n_scored": sum(len(v) for v in scored_by_arm[n].values()),
                    "n_unscored": unscored[n],
                    "infra_errors": unscored[n],
                }
                for n, rs in effort_frontier_arms.items()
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
        per_task: dict[str, int] = defaultdict(int)
        for item in rollouts:
            per_task[str(item.task_id)] += 1
        complete = [tid for tid in compared_ids if len(by_task[tid]) == per_task[tid]]
        task_pass_k = [
            unbiased_pass_at_k(
                len(by_task[t]), sum(1 for r in by_task[t] if _is_pass(r)), len(by_task[t])
            )
            for t in complete
        ]
        out_s = _mean_median([r.output_tokens for r in attempts])
        arms_out[arm_name] = {
            "n_tasks": len(compared_ids),
            "n_rollouts": len(rollouts),
            "n_scored": len(attempts),
            "n_unscored": unscored[arm_name],
            "avg_at_k": round(math.fsum(task_avgs) / len(task_avgs), 4),
            "pass_at_k": round(math.fsum(task_pass_k) / len(task_pass_k), 4)
            if task_pass_k
            else None,
            "n_tasks_all_attempts_scored": len(complete),
            "mean_output_tokens": out_s["mean"],
            "median_output_tokens": out_s["median"],
            "mean_reasoning_tokens": _mean_median([r.reasoning_tokens for r in attempts])["mean"],
            "mean_tool_calls": _mean_median([r.n_tool_calls for r in attempts])["mean"],
            "mean_wall_s": _mean_median([r.wall_s for r in attempts])["mean"],
            "infra_errors": unscored[arm_name],
        }
    populated = [(n, d) for n, d in arms_out.items() if d["n_scored"] > 0]
    pareto = [
        n
        for n, d in populated
        if not any(
            on != n
            and od["avg_at_k"] >= d["avg_at_k"]
            and od["mean_output_tokens"] <= d["mean_output_tokens"]
            and (
                od["avg_at_k"] > d["avg_at_k"] or od["mean_output_tokens"] < d["mean_output_tokens"]
            )
            for on, od in populated
        )
    ]
    lower_names = [n.lower() for n in arms_out]
    has_both = any("base" in n or "ref" in n for n in lower_names) and any(
        t in n for n in lower_names for t in ("cand", "adapter", "trained", "coopt")
    )
    return {
        "status": "evaluated",
        "arms": arms_out,
        "pareto_frontier": sorted(pareto),
        "coverage_note": "Both base and candidate arms represented."
        if has_both
        else "Include both base and candidate effort arms for an apples-to-apples frontier.",
        "n_tasks_compared": len(compared_ids),
        "excluded_task_ids": excluded_ids,
    }


def _classify_harness_verdict(
    primary_stats: dict[str, Any],
    delta_avg_at_k: float,
    ci_95_low: float,
    *,
    infra_errors: int,
    sufficient_n: bool,
    alpha: float,
) -> Literal["improved", "regressed", "indeterminate", "tied"]:
    if infra_errors > 0:
        return "indeterminate"
    if continuous_significant_regression(primary_stats, alpha=alpha):
        return "regressed"
    if continuous_significant_improvement(primary_stats, alpha=alpha) and ci_95_low > 0.0:
        return "improved"
    if (
        delta_avg_at_k == 0.0
        and int(primary_stats.get("better", 0)) == 0
        and int(primary_stats.get("worse", 0)) == 0
        and sufficient_n
    ):
        return "tied"
    return "indeterminate"


def _build_descriptive_metrics(
    complete_ids: Sequence[str],
    base_by_task: Mapping[str, Sequence[RolloutResult]],
    cand_by_task: Mapping[str, Sequence[RolloutResult]],
    primary_stats: Mapping[str, Any],
    audit_info: dict[str, Any],
    *,
    k_attempts: int,
    alpha: float,
    ci_95: tuple[float, float],
) -> dict[str, Any]:
    b_cnt = [sum(1 for r in base_by_task[tid] if _is_pass(r)) for tid in complete_ids]
    c_cnt = [sum(1 for r in cand_by_task[tid] if _is_pass(r)) for tid in complete_ids]
    n_c = len(complete_ids)
    pass_at_1 = pass_at_k = mcnemar_any = mcnemar_k1 = None
    pass_curve: dict[str, Any] = {}
    if n_c:

        def _mp(counts: Sequence[int], m: int) -> float:
            return math.fsum(unbiased_pass_at_k(k_attempts, c, m) for c in counts) / n_c

        b1 = _mp(b_cnt, 1)
        c1 = _mp(c_cnt, 1)
        bk = _mp(b_cnt, k_attempts)
        ck = _mp(c_cnt, k_attempts)
        pass_curve = {
            f"pass@{m}": {"base": round(_mp(b_cnt, m), 4), "candidate": round(_mp(c_cnt, m), 4)}
            for m in range(1, k_attempts + 1)
        }
        b_any = [1.0 if c >= 1 else 0.0 for c in b_cnt]
        c_any = [1.0 if c >= 1 else 0.0 for c in c_cnt]
        mcnemar_any = paired_verdict_statistics(b_any, c_any, alpha=alpha)
        if k_attempts == 1:
            mcnemar_k1 = paired_verdict_statistics(
                [1.0 if _is_pass(base_by_task[t][0]) else 0.0 for t in complete_ids],
                [1.0 if _is_pass(cand_by_task[t][0]) else 0.0 for t in complete_ids],
                alpha=alpha,
            )
        pass_at_1 = {"base": round(b1, 4), "candidate": round(c1, 4), "delta": round(c1 - b1, 4)}
        pass_at_k = {
            "k": k_attempts,
            "base": round(bk, 4),
            "candidate": round(ck, 4),
            "delta": round(ck - bk, 4),
            "base_solved_tasks": int(sum(b_any)),
            "candidate_solved_tasks": int(sum(c_any)),
            "denominator_tasks": n_c,
        }
    return {
        "label": "descriptive_only",
        "pass_at_1": pass_at_1,
        "pass_at_k": pass_at_k,
        "pass_at_m": pass_curve,
        "mcnemar_pass_at_1": mcnemar_k1,
        "mcnemar_any_success_pass_at_k": mcnemar_any,
        "avg_at_k_stats": {
            "better": int(primary_stats.get("better", 0)),
            "worse": int(primary_stats.get("worse", 0)),
            "ties": int(primary_stats.get("ties", 0)),
            "wilcoxon": primary_stats.get("wilcoxon") or {},
            "bootstrap_ci": [round(ci_95[0], 4), round(ci_95[1], 4)],
            "alpha": alpha,
        },
        "audit": {
            **audit_info,
            "base_pass_attempts": sum(b_cnt),
            "candidate_pass_attempts": sum(c_cnt),
            "n_tasks_all_attempts_scored": n_c,
        },
    }


def _build_efficiency_block(
    base_rollouts: Sequence[RolloutResult],
    candidate_rollouts: Sequence[RolloutResult],
    complete_ids: Sequence[str],
    base_by_task: Mapping[str, Sequence[RolloutResult]],
    cand_by_task: Mapping[str, Sequence[RolloutResult]],
    *,
    k_attempts: int,
    n_compared: int,
    alpha: float,
) -> dict[str, Any]:
    base_uncond = arm_efficiency(base_rollouts)
    cand_uncond = arm_efficiency(candidate_rollouts)
    uncond_deltas: dict[str, Any] = {}
    for key in ("output_tokens", "reasoning_tokens", "tool_calls", "wall_s"):
        bv = base_uncond[key]["mean"]
        cv = cand_uncond[key]["mean"]
        uncond_deltas[f"{key}_delta"], uncond_deltas[f"{key}_delta_pct"] = (
            round(cv - bv, 4),
            _pct_delta(bv, cv),
        )

    joint_ids = [
        t
        for t in complete_ids
        if all(_is_pass(r) for r in base_by_task[t]) and all(_is_pass(r) for r in cand_by_task[t])
    ]
    n_joint = len(joint_ids)
    n_joint_share = round(len(joint_ids) / n_compared, 4)
    suppressed = n_joint < _MIN_JOINT_FOR_EFFICIENCY_CLAIM
    joint_block: dict[str, Any] = {
        "definition": "all_k_attempts_pass_in_both_arms",
        "n_joint": n_joint,
        "n_joint_share": n_joint_share,
        "min_n_joint_for_claim": _MIN_JOINT_FOR_EFFICIENCY_CLAIM,
        "efficiency_claim_suppressed": suppressed,
        "suppression_reason": (
            (
                f"n_joint={n_joint} < {_MIN_JOINT_FOR_EFFICIENCY_CLAIM}; jointly-solved "
                "subset is too small to separate efficiency gains from survivorship bias."
            )
            if suppressed
            else None
        ),
        "delta_claim": None,
    }
    if n_joint > 0:
        fields = (
            ("output_tokens", "output_tokens"),
            ("tool_calls", "n_tool_calls"),
            ("wall_s", "wall_s"),
        )
        b_vecs = {
            k: [
                math.fsum(getattr(r, attr) for r in base_by_task[t]) / k_attempts for t in joint_ids
            ]
            for k, attr in fields
        }
        c_vecs = {
            k: [
                math.fsum(getattr(r, attr) for r in cand_by_task[t]) / k_attempts for t in joint_ids
            ]
            for k, attr in fields
        }
        b_s = {k: _mean_median(b_vecs[k]) for k, _ in fields}
        c_s = {k: _mean_median(c_vecs[k]) for k, _ in fields}
        joint_block["base"], joint_block["candidate"] = b_s, c_s
        if not suppressed:
            tok_test = continuous_paired_test(
                b_vecs["output_tokens"],
                c_vecs["output_tokens"],
                higher_is_better=False,
                alpha=alpha,
            )
            claim: dict[str, Any] = {}
            for k, _ in fields:
                claim[f"{k}_delta"] = round(c_s[k]["mean"] - b_s[k]["mean"], 4)
                claim[f"{k}_delta_pct"] = _pct_delta(b_s[k]["mean"], c_s[k]["mean"])
            claim["tokens_significantly_lower"] = continuous_significant_improvement(
                tok_test, alpha=alpha
            )
            claim["tokens_p_two_sided"] = round(
                float((tok_test.get("wilcoxon") or {}).get("p_two_sided", 1.0)), 6
            )
            joint_block["delta_claim"] = claim
    return {
        "unconditional": {"base": base_uncond, "candidate": cand_uncond, "deltas": uncond_deltas},
        "token_budget_curve": _token_budget_curve(
            complete_ids, base_by_task, cand_by_task, k_attempts=k_attempts
        )
        if complete_ids
        else [],
        "jointly_solved": joint_block,
        "n_joint": n_joint,
        "n_joint_share": n_joint_share,
        "efficiency_claim_suppressed": suppressed,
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
    """Evaluate Base vs. Candidate rollouts with task-clustered paired statistics."""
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
        raise ValueError(
            "Paired harness evaluation requires identical task_id sets in both arms "
            f"(only in base: {sorted(base_ids - cand_ids)[:5]}, only in candidate: {sorted(cand_ids - base_ids)[:5]})."
        )
    task_ids = sorted(base_ids)
    unique_task_ids = len(task_ids)
    if expected_n is not None and unique_task_ids != expected_n:
        raise ValueError(
            (
                f"Raw-JSON audit mismatch: expected_n={expected_n} unique tasks, found "
                f"unique_task_ids={unique_task_ids}."
            )
        )

    base_infra = sum(1 for r in base_rollouts if not is_scored_rollout(r))
    cand_infra = sum(1 for r in candidate_rollouts if not is_scored_rollout(r))
    infra_errors = base_infra + cand_infra
    base_scored = {t: [r for r in base_by_task[t] if is_scored_rollout(r)] for t in task_ids}
    cand_scored = {t: [r for r in cand_by_task[t] if is_scored_rollout(r)] for t in task_ids}
    compared_ids = [t for t in task_ids if base_scored[t] and cand_scored[t]]
    unscored_task_ids = [t for t in task_ids if not (base_scored[t] and cand_scored[t])]
    if not compared_ids:
        raise ActuatorRefusal(
            f"None of the {unique_task_ids} held-back tasks could be scored in both arms: every "
            f"attempt at {'it' if unique_task_ids == 1 else 'them'} failed on this computer (Docker, a task "
            "container or the model server) before a score, so there is nothing to judge. Fix the cause and judge again.",
            code="refused",
            facts={"tasks": unique_task_ids, "infra_errors": infra_errors},
        )

    complete_ids = [
        t
        for t in compared_ids
        if len(base_scored[t]) == k_attempts and len(cand_scored[t]) == k_attempts
    ]
    n_compared = len(compared_ids)
    base_scores = [
        math.fsum(r.correctness for r in base_scored[t]) / len(base_scored[t]) for t in compared_ids
    ]
    cand_scores = [
        math.fsum(r.correctness for r in cand_scored[t]) / len(cand_scored[t]) for t in compared_ids
    ]
    base_avg = math.fsum(base_scores) / n_compared
    cand_avg = math.fsum(cand_scores) / n_compared
    delta_avg = cand_avg - base_avg
    primary_stats = continuous_paired_test(
        base_scores, cand_scores, higher_is_better=True, alpha=alpha
    )
    boot_ci = primary_stats.get("bootstrap_ci")
    ci_low, ci_high = (
        (float(boot_ci[0]), float(boot_ci[1]))
        if isinstance(boot_ci, (list, tuple))
        and len(boot_ci) == 2
        and boot_ci[0] is not None
        and boot_ci[1] is not None
        else (0.0, 0.0)
    )
    wilcoxon = primary_stats.get("wilcoxon") or {}
    p_value: float | None = float(wilcoxon["p_two_sided"]) if "p_two_sided" in wilcoxon else None
    verdict = _classify_harness_verdict(
        primary_stats,
        delta_avg,
        ci_low,
        infra_errors=infra_errors,
        sufficient_n=significant_regression(better=0, worse=n_compared, alpha=alpha),
        alpha=alpha,
    )
    audit_info = {
        "expected_n": expected_n,
        "unique_task_ids": unique_task_ids,
        "k_attempts": k_attempts,
        "base_rollouts": len(base_rollouts),
        "candidate_rollouts": len(candidate_rollouts),
        "total_attempts_per_arm": unique_task_ids * k_attempts,
        "base_infra_errors": base_infra,
        "candidate_infra_errors": cand_infra,
        "base_timed_out": sum(1 for r in base_rollouts if getattr(r, "timed_out", None)),
        "candidate_timed_out": sum(1 for r in candidate_rollouts if getattr(r, "timed_out", None)),
        "n_tasks_compared": n_compared,
        "unscored_task_ids": unscored_task_ids,
    }
    descriptive = _build_descriptive_metrics(
        complete_ids,
        base_by_task,
        cand_by_task,
        primary_stats,
        audit_info,
        k_attempts=k_attempts,
        alpha=alpha,
        ci_95=(ci_low, ci_high),
    )
    efficiency = _build_efficiency_block(
        base_rollouts,
        candidate_rollouts,
        complete_ids,
        base_by_task,
        cand_by_task,
        k_attempts=k_attempts,
        n_compared=n_compared,
        alpha=alpha,
    )
    base_sanity = check_trajectory_sanity(base_rollouts)
    cand_sanity = check_trajectory_sanity(candidate_rollouts)
    return HarnessVerdictReport(
        primary_metric="avg@k",
        k_attempts=k_attempts,
        n_test=unique_task_ids,
        unique_task_ids=unique_task_ids,
        infra_errors=infra_errors,
        base_avg_at_k=base_avg,
        candidate_avg_at_k=cand_avg,
        delta_avg_at_k=delta_avg,
        ci_95_low=ci_low,
        ci_95_high=ci_high,
        p_value=p_value,
        verdict=verdict,
        descriptive_metrics=descriptive,
        efficiency=efficiency,
        effort_frontier=None
        if effort_frontier_arms is None
        else _summarize_effort_frontier(effort_frontier_arms),
        sanity={
            "passed": bool(cand_sanity["passed"]),
            "base": base_sanity,
            "candidate": cand_sanity,
        },
        split_digests=dict(split_digests or {}),
        test_reads=test_reads,
        trained_reasoning=normalize_reasoning(trained_reasoning),
        evaluated_reasoning=normalize_reasoning(evaluated_reasoning),
        reasoning_warning=reasoning_warning(trained_reasoning, evaluated_reasoning),
    )


def _validate_acl_scope_str(scope: str) -> str:
    from actuator.recipes.stages import validate_acl_scope

    return validate_acl_scope(scope)


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _base_model_from_adapter_dir(adapter_dir: Path) -> str | None:
    cfg = _read_json_object(adapter_dir / "adapter_config.json")
    name = str(cfg.get("base_model_name_or_path") or "").strip() if cfg else ""
    return None if (not name or Path(name).expanduser().is_dir()) else name


def _trained_reasoning_line(trained_reasoning: Mapping[str, Any]) -> str:
    return "trained_reasoning: " + json.dumps(
        normalize_reasoning(trained_reasoning), sort_keys=True
    )


def _set_yaml_key_line(lines: list[str], key: str, line: str) -> list[str]:
    out: list[str] = []
    skipping = False
    for item in lines:
        if skipping and (item.startswith((" ", "\t", "- ")) or not item.strip()):
            continue
        skipping = item.startswith(f"{key}:")
        if not skipping:
            out.append(item)
    out.append(line)
    return out


def _ensure_tag_in_yaml_lines(lines: list[str], tag: str) -> list[str]:
    for idx, line in enumerate(lines):
        stripped = line.strip()
        if not stripped.startswith("tags:"):
            continue
        rest = stripped[len("tags:") :].strip()
        if rest.startswith("[") and rest.endswith("]"):
            existing = [
                item.strip().strip("'\"") for item in rest[1:-1].strip().split(",") if item.strip()
            ]
            if tag in existing:
                return lines
            indent = line[: len(line) - len(line.lstrip())]
            out = list(lines)
            out[idx] = f"{indent}tags: [{', '.join([*existing, tag])}]"
            return out
        if not rest:
            insert_at = idx + 1
            item_indent = ""
            while insert_at < len(lines):
                cand = lines[insert_at]
                cs = cand.strip()
                if cs.startswith("- "):
                    if cs[2:].strip().strip("'\"") == tag:
                        return lines
                    item_indent = cand[: len(cand) - len(cand.lstrip())]
                    insert_at += 1
                elif not cs:
                    insert_at += 1
                else:
                    break
            out = list(lines)
            out.insert(insert_at, f"{item_indent}- {tag}")
            return out
    return [*lines, "tags:", f"- {tag}"]


def _inject_harness_adapter_tag(
    adapter_dir: Path, trained_reasoning: Mapping[str, Any] | None = None
) -> Path:
    readme = adapter_dir / "README.md"
    tag = "harness-adapter"
    reasoning_line = _trained_reasoning_line(trained_reasoning or {})
    if readme.is_file():
        content = readme.read_text(encoding="utf-8")
        if content.startswith(("---\n", "---\r\n")):
            sep = "\r\n" if content.startswith("---\r\n") else "\n"
            parts = content.split(f"{sep}---", 1)
            if len(parts) == 2:
                header = parts[0].split(sep, 1)[1] if sep in parts[0] else ""
                updated = _set_yaml_key_line(
                    _ensure_tag_in_yaml_lines(header.splitlines(), tag),
                    "trained_reasoning",
                    reasoning_line,
                )
                readme.write_text(
                    "---" + sep + sep.join(updated) + f"{sep}---" + parts[1], encoding="utf-8"
                )
                return readme
        base_model = _base_model_from_adapter_dir(adapter_dir)
        prefix = [
            "---",
            *([f"base_model: {base_model}"] if base_model else []),
            "library_name: peft",
            "tags:",
            "- actuator",
            "- lora",
            f"- {tag}",
            reasoning_line,
            "---",
            "",
        ]
        readme.write_text("\n".join(prefix) + content, encoding="utf-8")
        return readme
    base_model = _base_model_from_adapter_dir(adapter_dir)
    advice = reasoning_advice(trained_reasoning)
    lines = [
        "---",
        *([f"base_model: {base_model}"] if base_model else []),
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
    readme.write_text("\n".join(lines), encoding="utf-8")
    return readme


def _copy_tree_contents(src: Path, dst: Path) -> None:
    dst.mkdir(parents=True, exist_ok=True)
    shutil.copytree(src, dst, dirs_exist_ok=True, ignore=_BUNDLE_IGNORE)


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
    """Write a coupled, SHA256-digested delivery bundle to ``<out_dir>/bundle/``."""
    clean_acl = _validate_acl_scope_str(acl_scope)
    bundle_reasoning = _bundle_trained_reasoning(trained_reasoning, verdict, receipt_path)
    bundle_dir = Path(out_dir).expanduser() / "bundle"
    if bundle_dir.exists():
        resolved_bundle = bundle_dir.resolve()
        inputs = [
            p.expanduser().resolve()
            for p in (
                adapter_dir,
                harness_patch.patch_dir if harness_patch is not None else None,
                receipt_path,
            )
            if p is not None and p.expanduser().exists()
        ]
        if not any(inp == resolved_bundle or resolved_bundle in inp.parents for inp in inputs):
            shutil.rmtree(bundle_dir)
    bundle_dir.mkdir(parents=True, exist_ok=True)

    has_adapter = adapter_dir is not None
    has_patch = harness_patch is not None
    if has_adapter:
        src_adapter = Path(adapter_dir).expanduser()
        if not src_adapter.is_dir():
            raise FileNotFoundError(
                f"adapter_dir does not exist or is not a directory: {src_adapter}"
            )
        _copy_tree_contents(src_adapter, bundle_dir / "adapter")
        _inject_harness_adapter_tag(bundle_dir / "adapter", bundle_reasoning)
    if has_patch and harness_patch is not None:
        dst_patch = bundle_dir / "harness_patch"
        dst_patch.mkdir(parents=True, exist_ok=True)
        src_patch_dir = Path(harness_patch.patch_dir).expanduser()
        if src_patch_dir.is_dir():
            _copy_tree_contents(src_patch_dir, dst_patch)
        (dst_patch / "patch_metadata.json").write_text(
            json.dumps(harness_patch.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        (dst_patch / "patch.diff").write_text(harness_patch.diff_text, encoding="utf-8")

    (bundle_dir / "verifiers").mkdir(parents=True, exist_ok=True)
    (bundle_dir / "verifiers" / "manifest.json").write_text(
        json.dumps(dict(verifiers_manifest), indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    if verdict is not None:
        (bundle_dir / "verdict.json").write_text(
            json.dumps(verdict.to_dict(), indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
    has_receipt = False
    if receipt_path is not None:
        src_receipt = Path(receipt_path).expanduser()
        if not src_receipt.is_file():
            raise FileNotFoundError(f"receipt_path does not exist: {src_receipt}")
        shutil.copyfile(src_receipt, bundle_dir / "receipt.json")
        has_receipt = True

    artifact_kind: Literal["bundle", "harness_patch", "model"] = (
        "bundle"
        if (has_adapter and has_patch)
        else ("harness_patch" if has_patch else ("model" if has_adapter else "bundle"))
    )
    manifest_path = bundle_dir / "bundle_manifest.json"
    file_digests = {
        p.relative_to(bundle_dir).as_posix(): {"sha256": _sha256_file(p), "bytes": p.stat().st_size}
        for p in sorted(p for p in bundle_dir.rglob("*") if p.is_file() and p != manifest_path)
    }
    manifest: dict[str, Any] = {
        "schema": "actuator.harness_bundle/v1",
        "artifact_kind": artifact_kind,
        "acl_scope": clean_acl,
        "has_adapter": has_adapter,
        "has_harness_patch": has_patch,
        "has_verdict": verdict is not None,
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
        "bundle_sha256": hashlib.sha256(
            json.dumps(file_digests, sort_keys=True, separators=(",", ":")).encode("utf-8")
        ).hexdigest(),
    }
    manifest_path.write_text(
        json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8"
    )
    return bundle_dir


def _frontmatter_trained_reasoning(readme: Path) -> dict[str, Any] | None:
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
    root = Path(path).expanduser()
    if root.is_file():
        root = root.parent
    candidates = [
        root / "bundle_manifest.json",
        root / "bundle" / "bundle_manifest.json",
        root / "receipt.json",
    ]
    if root.name == "adapter":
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


def _is_symlink_stat(st: os.stat_result) -> bool:
    return stat.S_ISLNK(st.st_mode) or getattr(st, "st_reparse_tag", 0) in _LINK_REPARSE_TAGS


def validate_artifact_relpath(
    rel: Any, *, forbidden_names: Collection[str] = (), label: str = "bundle manifest"
) -> tuple[PurePosixPath | None, str | None]:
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
    return validate_artifact_relpath(
        rel, forbidden_names=("bundle_manifest.json",), label="bundle manifest"
    )


def copy_tree_resolved_safe(
    src: Path | str, dst: Path | str, *, ignore_names: Collection[str] = (".git",)
) -> None:
    """Copy ``src`` into ``dst`` as plain regular files with zero symlinks left behind."""
    src_root = Path(src).expanduser()
    dst_root = Path(dst).expanduser()
    resolved_src = src_root.resolve(strict=True)
    if not resolved_src.is_dir():
        raise ValueError(f"Source path is not a directory: {src_root}")
    dst_root.mkdir(parents=True, exist_ok=True)
    ignored = set(ignore_names)

    def _copy_entry(
        cur_src: Path,
        cur_dst: Path,
        name: str,
        rel_posix: str,
        active_dirs: frozenset[tuple[int, int]],
    ) -> None:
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
                raise ValueError(f"Symlink target is not a regular file or directory: {rel_posix}")
        elif stat.S_ISDIR(lst.st_mode):
            _copy_dir(src_path, dst_path, f"{rel_posix}/", active_dirs | {(lst.st_dev, lst.st_ino)})
        elif stat.S_ISREG(lst.st_mode):
            shutil.copy2(src_path, dst_path)
        else:
            raise ValueError(f"Non-regular file not allowed in harness_patch: {rel_posix}")

    def _copy_dir(
        cur_src: Path, cur_dst: Path, rel_prefix: str, active_dirs: frozenset[tuple[int, int]]
    ) -> None:
        cur_dst.mkdir(parents=True, exist_ok=True)
        with os.scandir(cur_src) as entries:
            names = sorted(e.name for e in entries)
        for name in names:
            if name in ignored:
                continue
            rel_posix = f"{rel_prefix}{name}"
            posix, err = validate_artifact_relpath(rel_posix, label="harness_patch")
            if err is not None or posix is None:
                raise ValueError(err or f"Invalid relative path: {rel_posix!r}")
            _copy_entry(cur_src, cur_dst, name, rel_posix, active_dirs)

    root_st = os.stat(resolved_src)
    _copy_dir(resolved_src, dst_root, "", frozenset({(root_st.st_dev, root_st.st_ino)}))


def compute_harness_patch_files_manifest(
    patch_dir: Path | str, *, exclude: Collection[str] = ("manifest.json", "patch_metadata.json")
) -> dict[str, dict[str, Any]]:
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
            names = sorted(e.name for e in entries)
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
                if not entry_path.resolve(strict=True).is_relative_to(resolved_root):
                    raise ValueError(f"harness_patch file escapes patch directory: {rel_posix}")
                if rel_posix not in excluded:
                    digests[rel_posix] = {
                        "sha256": _sha256_file(entry_path),
                        "bytes": int(entry_st.st_size),
                    }
            else:
                raise ValueError(f"Non-regular file not allowed inside harness_patch: {rel_posix}")
    return {k: digests[k] for k in sorted(digests)}


def _check_manifest_entry(
    root: Path, resolved_root: Path, rel: Any, info: Any
) -> tuple[bool, list[str]]:
    posix, path_err = _validate_bundle_relpath(rel)
    if path_err is not None or posix is None:
        return False, [path_err or f"Invalid bundle manifest path: {rel!r}"]
    cur = root
    last_st = None
    for part in posix.parts:
        cur = cur / part
        try:
            last_st = os.lstat(cur)
        except FileNotFoundError:
            return False, [f"Missing bundle file: {rel}"]
        except OSError as exc:
            return False, [f"Could not inspect bundle file {rel}: {exc.strerror or exc}"]
        if _is_symlink_stat(last_st):
            return False, [f"Symlink not allowed in bundle path: {rel}"]
    if last_st is None or not stat.S_ISREG(last_st.st_mode):
        return False, [f"Bundle entry is not a regular file: {rel}"]
    target = root / posix
    try:
        resolved_target = target.resolve(strict=True)
    except OSError as exc:
        return False, [f"Could not resolve bundle file {rel}: {exc.strerror or exc}"]
    if not resolved_target.is_relative_to(resolved_root):
        return False, [f"Bundle file escapes bundle directory: {rel}"]

    entry_problems: list[str] = []
    expected = info.get("sha256") if isinstance(info, dict) else None
    if not isinstance(expected, str) or not expected:
        entry_problems.append(f"Missing SHA256 digest in manifest for {rel}")
    else:
        actual = _sha256_file(target)
        if actual != expected:
            entry_problems.append(f"SHA256 mismatch for {rel}: expected {expected}, got {actual}")
    expected_bytes = info.get("bytes") if isinstance(info, dict) else None
    if (
        isinstance(expected_bytes, int)
        and not isinstance(expected_bytes, bool)
        and last_st.st_size != expected_bytes
    ):
        entry_problems.append(
            f"Size mismatch for {rel}: expected {expected_bytes} bytes, got {last_st.st_size}"
        )
    return True, entry_problems


def _scan_bundle_disk(root: Path, resolved_root: Path) -> tuple[set[str], list[str]]:
    disk_files: set[str] = set()
    problems: list[str] = []
    pending: list[tuple[Path, str]] = [(root, "")]
    while pending:
        folder, prefix = pending.pop()
        try:
            with os.scandir(folder) as entries:
                names = sorted(e.name for e in entries)
        except OSError as exc:
            problems.append(f"Could not scan bundle folder {prefix or '.'}: {exc.strerror or exc}")
            continue
        for name in names:
            entry_path = folder / name
            rel_posix = f"{prefix}{name}"
            try:
                entry_st = os.lstat(entry_path)
            except OSError as exc:
                problems.append(f"Could not stat {rel_posix}: {exc.strerror or exc}")
                continue
            if _is_symlink_stat(entry_st):
                problems.append(f"Symlink not allowed inside bundle: {rel_posix}")
            elif stat.S_ISDIR(entry_st.st_mode):
                pending.append((entry_path, f"{rel_posix}/"))
            elif stat.S_ISREG(entry_st.st_mode):
                try:
                    resolved_entry = entry_path.resolve(strict=True)
                except OSError as exc:
                    problems.append(f"Could not resolve {rel_posix}: {exc.strerror or exc}")
                    continue
                if not resolved_entry.is_relative_to(resolved_root):
                    problems.append(f"Bundle file escapes bundle directory: {rel_posix}")
                elif rel_posix != "bundle_manifest.json":
                    disk_files.add(rel_posix)
            else:
                problems.append(f"Non-regular file not allowed inside bundle: {rel_posix}")
    return disk_files, problems


def verify_harness_bundle(bundle_dir: Path | str) -> tuple[bool, list[str]]:
    """Verify every file SHA256 digest, path confinement, and regular-file parity in a bundle."""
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
    valid_keys: set[str] = set()
    for rel, info in sorted(files.items()):
        ok_key, entry_problems = _check_manifest_entry(root, resolved_root, rel, info)
        if ok_key:
            valid_keys.add(rel)
        problems.extend(entry_problems)

    disk_files, scan_problems = _scan_bundle_disk(root, resolved_root)
    problems.extend(scan_problems)
    problems.extend(
        f"Unmanifested extra file in bundle: {extra}" for extra in sorted(disk_files - valid_keys)
    )
    expected_sha = manifest.get("bundle_sha256")
    actual_sha = hashlib.sha256(
        json.dumps(files, sort_keys=True, separators=(",", ":")).encode("utf-8")
    ).hexdigest()
    if expected_sha != actual_sha:
        problems.append(f"bundle_sha256 mismatch: expected {expected_sha}, got {actual_sha}")
    return not problems, problems
