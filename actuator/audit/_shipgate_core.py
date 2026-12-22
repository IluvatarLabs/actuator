"""Core ship-gate types, ``pass^k`` reliability, ``decision.tsv`` logging, and ``ship_gate()``."""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, replace
from datetime import UTC, datetime
from pathlib import Path
from typing import Any

from actuator.eval.heldout import HeldoutScore, paired_bpb, uses_bpb_comparison
from actuator.eval.heldout import paired as heldout_pairs
from actuator.eval.sanity import check_generation_sanity
from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    is_binary_outcomes,
    mcnemar_exact,
    sign_counts,
    significant_improvement,
    significant_regression,
)
from actuator.probes.pack import PackScore

DECISION_TSV_COLUMNS: tuple[str, ...] = (
    "timestamp",
    "run_id",
    "decision",
    "strict_gate",
    "certified",
    "paired_p",
    "delta",
    "override_reason",
)
UNVERIFIED_OVERRIDE_REASON = "unverified_override"

_SHIP_GATE_OPT_DEFAULTS: dict[str, Any] = {
    "artifact_path": "",
    "model": "",
    "method": "",
    "multi_sample_pairs": None,
    "pass_k_value": None,
}


def _as_mapping(obj: Any) -> Mapping[str, Any] | None:
    if obj is None:
        return None
    if isinstance(obj, Mapping):
        return obj
    as_dict = getattr(obj, "as_dict", None)
    if callable(as_dict):
        result = as_dict()
        return result if isinstance(result, Mapping) else None
    return None


@dataclass(frozen=True)
class GateCheck:
    """One declared check, measured before and after."""

    probe: str
    reference: float
    final: float
    delta: float
    verdict: str
    reason: str
    improved: bool = False
    statistics: Mapping[str, Any] | None = None
    generation_sanity: Mapping[str, Any] | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "reference": self.reference,
            "final": self.final,
            "delta": self.delta,
            "verdict": self.verdict,
            "reason": self.reason,
            **({"improved": True} if self.improved else {}),
            **({"statistics": dict(self.statistics)} if self.statistics is not None else {}),
            **(
                {"generation_sanity": dict(self.generation_sanity)}
                if self.generation_sanity is not None
                else {}
            ),
        }


def _summary_verdict(status: str, checks: tuple[GateCheck, ...]) -> str:
    if status in ("blocked", "regressed"):
        return "regressed"
    if status == "generation_warning":
        return "generation_warning"
    if status in ("indeterminate", "not_applicable"):
        return "inconclusive"
    return "improved" if any(check.improved for check in checks) else "held"


@dataclass(frozen=True)
class GateVerdict:
    """The gate's verdict, certification status, and export policy."""

    status: str
    certified: bool
    blocks_export: bool
    reason: str
    checks: tuple[GateCheck, ...]
    tolerance: float
    alpha: float = ALPHA
    strict_gate: bool = False
    verdict: str = ""
    canary_regressed: bool = False
    override_reason: str = ""
    pass_k: Mapping[str, Any] | None = None

    def __post_init__(self) -> None:
        if (
            not self.strict_gate
            and not self.certified
            and not self.blocks_export
            and self.status
            in ("regressed", "generation_warning", "indeterminate", "not_applicable")
            and not str(self.override_reason or "").strip()
        ):
            object.__setattr__(self, "override_reason", UNVERIFIED_OVERRIDE_REASON)
        if not self.verdict:
            object.__setattr__(self, "verdict", _summary_verdict(self.status, self.checks))

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verdict": self.verdict,
            "certified": self.certified,
            "blocks_export": self.blocks_export,
            "strict_gate": self.strict_gate,
            "override_reason": self.override_reason,
            "reason": self.reason,
            "tolerance": self.tolerance,
            "alpha": self.alpha,
            **({"canary_regressed": True} if self.canary_regressed else {}),
            **({"pass_k": dict(self.pass_k)} if self.pass_k is not None else {}),
            "checks": [c.as_dict() for c in self.checks],
        }


def compute_pass_pow_k(
    per_task_outcomes: Mapping[str, Sequence[float | int | bool]]
    | Sequence[Sequence[float | int | bool]],
    *,
    k: int | None = None,
    pass_threshold: float = 1.0 - 1e-6,
) -> dict[str, Any]:
    """Compute ``pass^k`` reliability alongside mean accuracy (``avg@k``) from multi-sample trials."""
    items = (
        [(str(tid), list(vals)) for tid, vals in sorted(per_task_outcomes.items())]
        if isinstance(per_task_outcomes, Mapping)
        else [(f"task_{idx}", list(vals)) for idx, vals in enumerate(per_task_outcomes)]
    )
    non_empty = [(tid, vals) for tid, vals in items if vals]
    if not non_empty:
        raise ValueError("compute_pass_pow_k requires at least one non-empty task trial sequence")
    eff_k = int(k) if k is not None else max(1, min(len(vals) for _, vals in non_empty))
    if eff_k < 1:
        raise ValueError(f"k must be >= 1, got {eff_k}")

    per_task_acc: dict[str, float] = {}
    per_task_pk: dict[str, float] = {}
    for tid, vals in non_empty:
        n = len(vals)
        successes = sum(1 for raw in vals if math.isfinite(v := float(raw)) and v >= pass_threshold)
        acc = successes / n
        per_task_acc[tid] = acc
        per_task_pk[tid] = (
            (math.comb(successes, eff_k) / math.comb(n, eff_k) if successes >= eff_k else 0.0)
            if n >= eff_k
            else (acc**eff_k)
        )

    n_tasks = len(non_empty)
    return {
        "k": eff_k,
        "n_tasks": n_tasks,
        "mean_accuracy": round(math.fsum(per_task_acc.values()) / n_tasks, 6),
        "pass_pow_k": round(math.fsum(per_task_pk.values()) / n_tasks, 6),
        "per_task_pass_pow_k": {tid: round(val, 6) for tid, val in sorted(per_task_pk.items())},
    }


def compute_paired_pass_pow_k(
    reference_outcomes: Mapping[str, Sequence[float | int | bool]]
    | Sequence[Sequence[float | int | bool]],
    candidate_outcomes: Mapping[str, Sequence[float | int | bool]]
    | Sequence[Sequence[float | int | bool]],
    *,
    k: int | None = None,
    pass_threshold: float = 1.0 - 1e-6,
) -> dict[str, Any]:
    """Compute paired ``pass^k`` and mean-accuracy deltas between reference and candidate."""
    if isinstance(reference_outcomes, Mapping) and isinstance(candidate_outcomes, Mapping):
        shared = sorted(set(reference_outcomes.keys()) & set(candidate_outcomes.keys()))
        if not shared:
            raise ValueError("reference_outcomes and candidate_outcomes share no task IDs")
        ref_pk = compute_pass_pow_k(
            {tid: reference_outcomes[tid] for tid in shared}, k=k, pass_threshold=pass_threshold
        )
        cand_pk = compute_pass_pow_k(
            {tid: candidate_outcomes[tid] for tid in shared},
            k=ref_pk["k"],
            pass_threshold=pass_threshold,
        )
    else:
        ref_pk = compute_pass_pow_k(reference_outcomes, k=k, pass_threshold=pass_threshold)
        cand_pk = compute_pass_pow_k(
            candidate_outcomes, k=ref_pk["k"], pass_threshold=pass_threshold
        )
    return {
        "k": ref_pk["k"],
        "n_tasks": min(ref_pk["n_tasks"], cand_pk["n_tasks"]),
        "reference_mean_accuracy": ref_pk["mean_accuracy"],
        "candidate_mean_accuracy": cand_pk["mean_accuracy"],
        "delta_mean_accuracy": round(cand_pk["mean_accuracy"] - ref_pk["mean_accuracy"], 6),
        "reference_pass_pow_k": ref_pk["pass_pow_k"],
        "candidate_pass_pow_k": cand_pk["pass_pow_k"],
        "delta_pass_pow_k": round(cand_pk["pass_pow_k"] - ref_pk["pass_pow_k"], 6),
        "per_task_candidate_pass_pow_k": cand_pk["per_task_pass_pow_k"],
    }


def _extract_verdict_p_and_delta(verdict: GateVerdict) -> tuple[float | None, float | None]:
    paired_p = delta = None
    for check in verdict.checks:
        if delta is None and math.isfinite(check.delta):
            delta = float(check.delta)
        stats = check.statistics
        if isinstance(stats, Mapping):
            for key in ("p_value", "p_one_sided", "p_regression"):
                raw = stats.get(key)
                if (
                    isinstance(raw, (int, float))
                    and not isinstance(raw, bool)
                    and math.isfinite(float(raw))
                ):
                    paired_p = float(raw)
                    break
            if paired_p is None:
                wilc = stats.get("wilcoxon")
                if isinstance(wilc, Mapping):
                    raw = wilc.get("p_regression")
                    if (
                        isinstance(raw, (int, float))
                        and not isinstance(raw, bool)
                        and math.isfinite(float(raw))
                    ):
                        paired_p = float(raw)
        if paired_p is not None and delta is not None:
            break
    return paired_p, delta


def _sanitize_tsv_cell(value: Any) -> str:
    return (
        str("" if value is None else value)
        .replace("\t", " ")
        .replace("\r", " ")
        .replace("\n", " ")
        .strip()
    )


def append_decision_tsv(
    path: Path | str,
    verdict: GateVerdict,
    *,
    run_id: str = "",
    timestamp: str | None = None,
    paired_p: float | None = None,
    delta: float | None = None,
    override_reason: str | None = None,
) -> Path:
    """Append one auditable ship-gate decision row to an append-only ``decision.tsv`` file."""
    dest = Path(path)
    dest.parent.mkdir(parents=True, exist_ok=True)
    derived_p, derived_delta = _extract_verdict_p_and_delta(verdict)
    eff_p = derived_p if paired_p is None else paired_p
    eff_delta = derived_delta if delta is None else delta
    eff_certified = bool(verdict.certified)
    eff_override = (
        str(override_reason).strip()
        if override_reason is not None and str(override_reason).strip()
        else str(verdict.override_reason or "").strip()
    )
    if (
        not verdict.strict_gate
        and not eff_certified
        and not verdict.blocks_export
        and not eff_override
    ):
        eff_override = UNVERIFIED_OVERRIDE_REASON

    row_values = (
        timestamp or datetime.now(UTC).isoformat(),
        run_id or "unnamed",
        f"{verdict.status}:{verdict.verdict}" if verdict.verdict else verdict.status,
        str(bool(verdict.strict_gate)).lower(),
        str(eff_certified).lower(),
        "" if eff_p is None else f"{float(eff_p):.6g}",
        "" if eff_delta is None else f"{float(eff_delta):+.6f}",
        eff_override,
    )
    needs_header = (not dest.exists()) or dest.stat().st_size == 0
    with dest.open("a", encoding="utf-8") as handle:
        if needs_header:
            handle.write("\t".join(DECISION_TSV_COLUMNS) + "\n")
        handle.write("\t".join(_sanitize_tsv_cell(v) for v in row_values) + "\n")
    return dest


def _moved(better: int, worse: int, alpha: float) -> str:
    p = mcnemar_exact(gains=better, losses=worse)[0]
    if worse > better:
        sig = "significant" if p <= alpha else "not significant"
        return (
            f"better on {better} item(s), worse on {worse}; the drop is {sig} (exact "
            f"one-sided p={p:.3g}, alpha {alpha})"
        )
    return f"better on {better} item(s), worse on {worse}: no drop"


def _continuous_clause(cont: Mapping[str, Any], alpha: float) -> str:
    wilc = cont["wilcoxon"]
    parts = [f"better on {int(cont['better'])} item(s), worse on {int(cont['worse'])}"]
    if cont.get("non_finite_candidate"):
        parts.append(f"{cont['non_finite_candidate']} non-finite value(s) after training")
    elif cont.get("mean_delta") is not None:
        ci = cont.get("bootstrap_ci")
        ci_text = f" [{ci[0]:+.4g}, {ci[1]:+.4g}]" if ci else ""
        parts.append(
            f"mean improvement delta {cont['mean_delta']:+.4g} (95% bootstrap CI{ci_text})"
        )
    parts.append(
        (
            f"Wilcoxon p(reg)={float(wilc['p_regression']):.3g}, p(imp)="
            f"{float(wilc['p_improvement']):.3g} at alpha {alpha}"
        )
    )
    return "; ".join(parts)


def _unscored(reference: PackScore, final: PackScore) -> str:
    silent = [
        (label, score.n - score.scored)
        for label, score in (("reference", reference), ("final", final))
        if score.n - score.scored
    ]
    if not silent:
        return ""
    detail = "; ".join(f"{n} of {reference.n} on the {label}" for label, n in silent)
    return (
        f" [probes that produced no completion at all: {detail} — an unmeasured probe counts "
        "as a miss here, so a generation failure and a capability drop reach this verdict by the same arithmetic]"
    )


def _refuse_incomparable(probe: str, reference: PackScore, final: PackScore) -> None:
    if reference.n != final.n:
        raise ValueError(
            f"{probe}: the reference scored {reference.n} probes and the final score {final.n}. "
            "That is not a regression, it is a different probe set, and reporting the difference as a capability drop would be a fabricated result."
        )
    if reference.digest != final.digest:
        raise ValueError(
            f"{probe}: the two scores carry different pack digests ({reference.digest} vs {final.digest}) — "
            "same prompt count, different frozen prompt set. Nothing about the shapes gives this away, which is exactly why it is checked rather than assumed."
        )


def _heldout_check(
    probe: str, reference: HeldoutScore, final: HeldoutScore, alpha: float
) -> GateCheck:
    bpb_mode = uses_bpb_comparison(reference, final)
    truncated_excluded = 0
    if bpb_mode:
        before, after, unscored, truncated_excluded = paired_bpb(reference, final)
        effective_metric = "bits_per_byte"
        higher_is_better = False
    else:
        before, after, unscored = heldout_pairs(reference, final)
        effective_metric = reference.metric
        higher_is_better = reference.higher_is_better

    n = len(before)
    better, worse, _ = (
        sign_counts(before, after, higher_is_better=higher_is_better) if n else (0, 0, 0)
    )
    mean_before = math.fsum(before) / n if n else 0.0
    finite_after = [v for v in after if math.isfinite(v)]
    has_non_finite = len(finite_after) < n
    mean_after = (
        math.fsum(finite_after) / len(finite_after)
        if finite_after and not has_non_finite
        else (float("nan") if has_non_finite else 0.0)
    )
    unit = "task" if effective_metric == "task_reward" else "row"
    trunc_clause = (
        f"; {truncated_excluded} truncated row(s) excluded from BPB"
        if bpb_mode and truncated_excluded > 0
        else ""
    )
    means = (
        f"mean {effective_metric} {mean_before:.4g} -> "
        f"{'non-finite' if has_non_finite else f'{mean_after:.4g}'} on {n} unseen {unit}"
        "(s)"
    ) + (
        f" ({unscored} more could not be scored and were left out{trunc_clause})"
        if unscored
        else ""
    )
    sanity = (
        check_generation_sanity(
            reference.answers,
            final.answers,
            eos_base=reference.answers_eos or None,
            eos_trained=final.answers_eos or None,
        )
        if (reference.answers or final.answers)
        else None
    )
    use_continuous = bool(n) and (
        bpb_mode
        or effective_metric in ("nll", "margin", "bits_per_byte")
        or (reference.is_continuous and not is_binary_outcomes(before, after))
    )
    cont = (
        continuous_paired_test(before, after, higher_is_better=higher_is_better, alpha=alpha)
        if use_continuous
        else None
    )
    if bpb_mode and cont is not None:
        cont = {
            **cont,
            "primary_metric": "bits_per_byte",
            "truncated_rows_excluded_from_bpb": truncated_excluded,
        }

    resolvable = bool(n) and significant_regression(better=0, worse=n, alpha=alpha)
    if cont is not None:
        is_regressed = has_non_finite or (
            resolvable and continuous_significant_regression(cont, alpha=alpha)
        )
        is_improved = (
            (not has_non_finite)
            and resolvable
            and continuous_significant_improvement(cont, alpha=alpha)
        )
        evidence_clause = _continuous_clause(cont, alpha)
    else:
        is_regressed = has_non_finite or (
            resolvable and significant_regression(better=better, worse=worse, alpha=alpha)
        )
        is_improved = (
            (not has_non_finite)
            and resolvable
            and significant_improvement(better=better, worse=worse, alpha=alpha)
        )
        evidence_clause = _moved(better, worse, alpha)

    if is_regressed:
        verdict = "regressed"
        reason = f"{probe} regressed: {means}; {evidence_clause}"
        if sanity is not None and not sanity.passed:
            reason += "; generation sanity also failed: " + "; ".join(sanity.warnings)
    elif sanity is not None and not sanity.passed:
        verdict = "generation_warning"
        is_improved = False
        reason = (
            f"{probe} generation sanity failed: {'; '.join(sanity.warnings)} (not certified "
            f"even though {means}; {evidence_clause})"
        )
    elif not resolvable:
        verdict = "indeterminate"
        reason = (
            f"{probe}: {means}; with {n} scored {unit}(s), even every one getting worse could not be "
            f"told apart from chance at alpha {alpha}, so no outcome could have failed this check. "
            f"Hold back more {unit}s to make it one."
        )
    else:
        verdict = "held"
        reason = f"{probe} held: {means}; {evidence_clause}"

    return GateCheck(
        probe=probe,
        reference=mean_before,
        final=0.0 if not math.isfinite(mean_after) else mean_after,
        delta=(better - worse) / n if n else 0.0,
        verdict=verdict,
        reason=reason,
        improved=is_improved,
        statistics=cont,
        generation_sanity=sanity.as_dict() if sanity is not None else None,
    )


def _verdict(
    checks: tuple[GateCheck, ...],
    tolerance: float,
    alpha: float = ALPHA,
    *,
    strict_gate: bool = False,
    override_reason: str = "",
) -> GateVerdict:
    eff_override = str(override_reason or "").strip() or (
        "" if strict_gate else UNVERIFIED_OVERRIDE_REASON
    )
    if not checks:
        return GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason=(
                "no invariant was declared, so nothing was checked. Export proceeds and is NOT certified: "
                "a certification granted on no evidence is the same rubber stamp as one granted on a "
                "reference that cannot discriminate. Declare a probe with setpoint 'no-regression' to make this gate say something."
            ),
            checks=(),
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=strict_gate,
            verdict="inconclusive",
            override_reason="" if strict_gate else eff_override,
        )

    regressed = [c for c in checks if c.verdict == "regressed"]
    if regressed:
        detail = "; ".join(c.reason for c in regressed)
        if strict_gate:
            return GateVerdict(
                status="blocked",
                certified=False,
                blocks_export=True,
                reason="EXPORT BLOCKED — " + detail,
                checks=checks,
                tolerance=tolerance,
                alpha=alpha,
                strict_gate=True,
                verdict="regressed",
            )
        return GateVerdict(
            status="regressed",
            certified=False,
            blocks_export=False,
            reason=(
                f"NOT CERTIFIED (advisory regression warning) — {detail}. Export proceeds so "
                "you can inspect the artifact; pass --strict-gate to block export "
                "automatically on regressions."
            ),
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=False,
            verdict="regressed",
            override_reason=eff_override,
        )

    gen_warnings = [c for c in checks if c.verdict == "generation_warning"]
    if gen_warnings:
        detail = "; ".join(c.reason for c in gen_warnings)
        prefix = "EXPORT BLOCKED — " if strict_gate else "NOT CERTIFIED — "
        suffix = (
            ""
            if strict_gate
            else (
                ". Export proceeds so you can inspect the artifact; pass --strict-gate to "
                "block export."
            )
        )
        return GateVerdict(
            status="generation_warning",
            certified=False,
            blocks_export=bool(strict_gate),
            reason=prefix + detail + suffix,
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=strict_gate,
            verdict="generation_warning",
            override_reason="" if strict_gate else eff_override,
        )

    unmeasurable = [c for c in checks if c.verdict == "indeterminate"]
    if unmeasurable:
        return GateVerdict(
            status="indeterminate",
            certified=False,
            blocks_export=False,
            reason=(
                "NOT CERTIFIED — no outcome of this check could have failed it (the untouched model's score "
                "has no room to fall past the tolerance, or there are too few items for any drop to be told "
                f"apart from chance): {'; '.join(c.reason for c in unmeasurable)}. Nothing here is a failure "
                "of the run; it is a statement about what this reference is able to show. A reference further "
                "above the floor, or more items, produces a gate that can certify."
            ),
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=strict_gate,
            verdict="inconclusive",
            override_reason="" if strict_gate else eff_override,
        )

    return GateVerdict(
        status="certified",
        certified=True,
        blocks_export=False,
        reason="every declared invariant held: " + "; ".join(c.reason for c in checks),
        checks=checks,
        tolerance=tolerance,
        alpha=alpha,
        strict_gate=strict_gate,
        verdict="improved" if any(c.improved for c in checks) else "held",
        override_reason="",
    )


def ship_gate(
    pairs: Mapping[str, tuple[PackScore, PackScore] | tuple[HeldoutScore, HeldoutScore]],
    *,
    tolerance: float = 0.0,
    alpha: float = ALPHA,
    strict_gate: bool = False,
    override_reason: str = "",
    decision_log_path: Path | str | None = None,
    acceptance_log_path: Path | str | None = None,
    run_id: str = "",
    **options: Any,
) -> GateVerdict:
    """Adjudicate every declared check against the untouched reference.

    Optional keyword arguments: ``artifact_path``, ``model``, ``method``,
    ``multi_sample_pairs``, ``pass_k_value``.
    """
    unknown = sorted(set(options) - set(_SHIP_GATE_OPT_DEFAULTS))
    if unknown:
        raise TypeError(f"ship_gate() got unexpected keyword argument(s): {', '.join(unknown)}")
    opts = {**_SHIP_GATE_OPT_DEFAULTS, **options}
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError(
            f"tolerance must be a fraction in [0, 1], got {tolerance}. A negative tolerance would "
            "demand a higher score than the reference rather than the same one; a tolerance above 1 would accept any collapse."
        )

    checks: list[GateCheck] = []
    for probe in sorted(pairs):
        reference, final = pairs[probe]
        if isinstance(reference, HeldoutScore):
            checks.append(_heldout_check(probe, reference, final, alpha))
            continue
        _refuse_incomparable(probe, reference, final)
        delta = final.fraction - reference.fraction
        better, worse, _ = sign_counts(reference.per_probe, final.per_probe)
        moved = _moved(better, worse, alpha)
        imp = significant_improvement(better=better, worse=worse, alpha=alpha)
        if reference.cannot_fall_beyond(tolerance) or not significant_regression(
            better=0, worse=reference.hits, alpha=alpha
        ):
            reason = (
                reference.unmeasurable_reason(tolerance)
                if reference.cannot_fall_beyond(tolerance)
                else (
                    f"{probe} scored {reference.hits} of {reference.n} before training: even "
                    f"losing all of them could not be told apart from chance at alpha {alpha}"
                    ", so no outcome could have failed this check"
                )
            )
            checks.append(
                GateCheck(
                    probe=probe,
                    reference=reference.fraction,
                    final=final.fraction,
                    delta=delta,
                    verdict="indeterminate",
                    reason=reason,
                )
            )
        elif delta < -tolerance and significant_regression(better=better, worse=worse, alpha=alpha):
            checks.append(
                GateCheck(
                    probe=probe,
                    reference=reference.fraction,
                    final=final.fraction,
                    delta=delta,
                    verdict="regressed",
                    reason=(
                        f"{probe} fell from {reference.hits}/{reference.n} to {final.hits}/"
                        f"{final.n} ({delta:+.3f}), outside the declared tolerance of "
                        f"{tolerance:.3f}; {moved}{_unscored(reference, final)}"
                    ),
                )
            )
        else:
            checks.append(
                GateCheck(
                    probe=probe,
                    reference=reference.fraction,
                    final=final.fraction,
                    delta=delta,
                    verdict="held",
                    improved=imp,
                    reason=(
                        f"{probe} held: {reference.hits}/{reference.n} -> {final.hits}/"
                        f"{final.n} ({delta:+.3f}); {moved}{_unscored(reference, final)}"
                    ),
                )
            )

    verdict = _verdict(
        tuple(checks), tolerance, alpha, strict_gate=strict_gate, override_reason=override_reason
    )
    if opts["multi_sample_pairs"] is not None:
        ref_ms, cand_ms = opts["multi_sample_pairs"]
        verdict = replace(
            verdict, pass_k=compute_paired_pass_pow_k(ref_ms, cand_ms, k=opts["pass_k_value"])
        )
    if decision_log_path is not None:
        append_decision_tsv(
            decision_log_path, verdict, run_id=run_id, override_reason=verdict.override_reason
        )
    if acceptance_log_path is not None:
        from actuator.audit.acceptance_log import append_acceptance_entry, entry_from_verdict

        append_acceptance_entry(
            acceptance_log_path,
            entry_from_verdict(
                verdict,
                run_id=run_id,
                artifact_path=opts["artifact_path"],
                model=opts["model"],
                method=opts["method"],
                override_reason=verdict.override_reason,
            ),
        )
    return verdict
