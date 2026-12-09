"""The ship-gate — generation-aware, magnitude-sensitive Verdict and export policy.

Every check compares the trained model against the untouched reference on the
same paired items:

- **Binary pass/fail checks** (probe packs, lm-eval tasks, pairwise accuracy):
  exact conditional McNemar test (:func:`actuator.eval.stats.mcnemar_exact`).
- **Continuous metrics** (held-out NLL, preference margins, continuous rewards):
  exact win/loss counts PLUS paired Wilcoxon signed-rank test and seeded paired
  bootstrap 95% CI on mean delta (:func:`actuator.eval.stats.continuous_paired_test`),
  so tiny majority wins can never hide catastrophic magnitude blow-ups.
- **Generation sanity gate** (:mod:`actuator.eval.sanity`): inspects paired
  greedy completions for EOS termination collapse, n-gram repetition loops,
  empty replies, and garbage tokens. A model whose greedy generation loops or
  loses EOS is flagged ``generation_warning`` and **never certified**, even if
  teacher-forced NLL improved.

**Advisory by default, strict on demand:** By default (``strict_gate=False``),
the ship-gate always records the complete Verdict (``improved`` / ``held`` /
``inconclusive`` / ``regressed`` / ``generation_warning``), refuses to certify
regressed or looping runs, and allows exporting so users can inspect and chat
with their artifact. Passing ``strict_gate=True`` (``--strict-gate``) enables
export blocking (``blocks_export=True``, exit code 2) for automated pipelines.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.eval.heldout import HeldoutScore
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

__all__ = ["GateCheck", "GateVerdict", "apply_canary", "ship_gate"]


@dataclass(frozen=True)
class GateCheck:
    """One declared check, measured before and after."""

    probe: str
    reference: float
    final: float
    delta: float
    verdict: str
    """``held`` | ``regressed`` | ``generation_warning`` | ``indeterminate``."""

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


@dataclass(frozen=True)
class GateVerdict:
    """The gate's verdict, certification status, and export policy."""

    status: str
    """``certified`` | ``regressed`` | ``blocked`` | ``generation_warning`` | ``indeterminate`` | ``not_applicable``."""

    certified: bool
    """True only when checks ran against a usable reference, no regression occurred, and generation sanity passed."""

    blocks_export: bool
    """True only when ``strict_gate=True`` and a regression/generation failure (or unmeasured block) forbids export."""

    reason: str
    checks: tuple[GateCheck, ...]
    tolerance: float
    alpha: float = ALPHA
    """The one-sided significance level a regression must reach."""

    strict_gate: bool = False
    """Whether regressions and generation sanity failures block export."""

    verdict: str = ""
    """High-level summary verdict: ``improved`` | ``held`` | ``inconclusive`` | ``regressed`` | ``generation_warning``."""

    canary_regressed: bool = False
    """True when the general-capability forgetting canary ran and significantly regressed."""

    def __post_init__(self) -> None:
        if not self.verdict:
            derived = _summary_verdict(self.status, self.checks)
            object.__setattr__(self, "verdict", derived)

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "verdict": self.verdict,
            "certified": self.certified,
            "blocks_export": self.blocks_export,
            "strict_gate": self.strict_gate,
            "reason": self.reason,
            "tolerance": self.tolerance,
            "alpha": self.alpha,
            **({"canary_regressed": True} if self.canary_regressed else {}),
            "checks": [c.as_dict() for c in self.checks],
        }


def _summary_verdict(status: str, checks: tuple[GateCheck, ...]) -> str:
    if status in ("blocked", "regressed"):
        return "regressed"
    if status == "generation_warning":
        return "generation_warning"
    if status in ("indeterminate", "not_applicable"):
        return "inconclusive"
    if any(check.improved for check in checks):
        return "improved"
    return "held"


def ship_gate(
    pairs: Mapping[str, tuple[PackScore, PackScore] | tuple[HeldoutScore, HeldoutScore]],
    *,
    tolerance: float = 0.0,
    alpha: float = ALPHA,
    strict_gate: bool = False,
) -> GateVerdict:
    """Adjudicate every declared check against the untouched reference.

    Args:
        pairs: probe name -> ``(reference score, final score)``. Two ``PackScore``s
            for a probe pack / lm-eval task / canary, or two ``HeldoutScore``s for
            ``heldout``.
        tolerance: how far a pack fraction may fall and still count as held
            (defaults to ``0.0``).
        alpha: one-sided significance level (defaults to ``0.05``).
        strict_gate: when ``False`` (the default, advisory mode), always records
            the full Verdict and allows exporting (``blocks_export=False``). When
            ``True`` (``--strict-gate``), blocks export on significant regression
            or generation sanity failure.
    """
    if not 0.0 <= tolerance <= 1.0:
        raise ValueError(
            f"tolerance must be a fraction in [0, 1], got {tolerance}. A negative "
            f"tolerance would demand a higher score than the reference rather than "
            f"the same one; a tolerance above 1 would accept any collapse."
        )

    checks: list[GateCheck] = []
    for probe in sorted(pairs):
        reference, final = pairs[probe]
        if isinstance(reference, HeldoutScore):
            checks.append(_heldout_check(probe, reference, final, alpha))
            continue
        _refuse_incomparable(probe, reference, final)
        delta = final.fraction - reference.fraction
        better, worse, _ties = sign_counts(reference.per_probe, final.per_probe)
        moved = _moved(better, worse, alpha)
        imp = significant_improvement(better=better, worse=worse, alpha=alpha)
        if reference.cannot_fall_beyond(tolerance) or not significant_regression(
            better=0, worse=reference.hits, alpha=alpha
        ):
            checks.append(
                GateCheck(
                    probe=probe,
                    reference=reference.fraction,
                    final=final.fraction,
                    delta=delta,
                    verdict="indeterminate",
                    reason=(
                        reference.unmeasurable_reason(tolerance)
                        if reference.cannot_fall_beyond(tolerance)
                        else f"{probe} scored {reference.hits} of {reference.n} before "
                        f"training: even losing all of them could not be told apart from "
                        f"chance at alpha {alpha}, so no outcome could have failed this check"
                    ),
                )
            )
        elif delta < -tolerance and significant_regression(
            better=better, worse=worse, alpha=alpha
        ):
            checks.append(
                GateCheck(
                    probe=probe,
                    reference=reference.fraction,
                    final=final.fraction,
                    delta=delta,
                    verdict="regressed",
                    reason=(
                        f"{probe} fell from {reference.hits}/{reference.n} to "
                        f"{final.hits}/{final.n} ({delta:+.3f}), outside the declared "
                        f"tolerance of {tolerance:.3f}; {moved}"
                        + _unscored(reference, final)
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
                        f"{probe} held: {reference.hits}/{reference.n} -> "
                        f"{final.hits}/{final.n} ({delta:+.3f}); {moved}"
                        + _unscored(reference, final)
                    ),
                )
            )

    return _verdict(tuple(checks), tolerance, alpha, strict_gate=strict_gate)


def apply_canary(gate: GateVerdict, canary: Any) -> GateVerdict:
    """Fold an optional general-capability canary result into ``gate``.

    When ``canary`` ran and ``significant_regression`` (``regressed``) is true,
    certification is revoked, ``canary_regressed=True`` is recorded, a ``canary``
    ``GateCheck`` is appended, the summary verdict can never read ``improved`` or
    ``certified``, and ``strict_gate=True`` (``--strict-gate``) blocks export.
    """
    if canary is None:
        return gate
    if isinstance(canary, Mapping):
        regressed = bool(canary.get("significant_regression") or canary.get("regressed"))
        orig = canary.get("original") or {}
        trained = canary.get("trained") or {}
        orig_hits = int(orig.get("hits", 0))
        orig_n = int(orig.get("n", 0))
        orig_frac = float(orig.get("fraction", orig_hits / orig_n if orig_n else 0.0))
        tr_hits = int(trained.get("hits", 0))
        tr_n = int(trained.get("n", 0))
        tr_frac = float(trained.get("fraction", tr_hits / tr_n if tr_n else 0.0))
        delta = float(canary.get("delta", tr_frac - orig_frac))
        stats = dict(canary.get("statistics") or {})
    else:
        regressed = bool(
            getattr(canary, "significant_regression", False) or getattr(canary, "regressed", False)
        )
        orig_obj = getattr(canary, "original", None)
        tr_obj = getattr(canary, "trained", None)
        orig_hits = int(getattr(orig_obj, "hits", 0))
        orig_n = int(getattr(orig_obj, "n", 0))
        orig_frac = float(getattr(orig_obj, "fraction", orig_hits / orig_n if orig_n else 0.0))
        tr_hits = int(getattr(tr_obj, "hits", 0))
        tr_n = int(getattr(tr_obj, "n", 0))
        tr_frac = float(getattr(tr_obj, "fraction", tr_hits / tr_n if tr_n else 0.0))
        delta = float(getattr(canary, "delta", tr_frac - orig_frac))
        stats = dict(getattr(canary, "statistics", None) or {})
    if not regressed:
        return gate

    p_one = stats.get("p_one_sided")
    p_clause = (
        f", exact one-sided p={float(p_one):.3g}"
        if isinstance(p_one, (int, float))
        else ""
    )
    score_text = f"{orig_hits}/{orig_n} -> {tr_hits}/{tr_n} ({100.0 * delta:+.1f}%{p_clause})"
    canary_check = GateCheck(
        probe="canary",
        reference=orig_frac,
        final=tr_frac,
        delta=delta,
        verdict="regressed",
        reason=f"canary regressed: general skills dropped from {score_text}",
        statistics=stats or None,
    )
    existing = tuple(c for c in gate.checks if c.probe != "canary")
    checks = (*existing, canary_check)
    task_improved = any(c.improved for c in existing)
    p_short = f", p={float(p_one):.3g}" if isinstance(p_one, (int, float)) else ""
    headline = (
        f"Better on your examples, but forgot general skills "
        f"(canary regressed: {orig_hits}/{orig_n} -> {tr_hits}/{tr_n}{p_short})"
        if task_improved
        else f"General skills regressed significantly "
        f"(canary: {orig_hits}/{orig_n} -> {tr_hits}/{tr_n}{p_short})"
    )
    if gate.strict_gate:
        return GateVerdict(
            status="blocked",
            certified=False,
            blocks_export=True,
            reason=f"EXPORT BLOCKED — {headline}.",
            checks=checks,
            tolerance=gate.tolerance,
            alpha=gate.alpha,
            strict_gate=True,
            verdict="regressed",
            canary_regressed=True,
        )
    status = gate.status if gate.status in ("blocked", "generation_warning") else "regressed"
    return GateVerdict(
        status=status,
        certified=False,
        blocks_export=gate.blocks_export,
        reason=(
            f"NOT CERTIFIED (canary regression warning) — {headline}. "
            "Export proceeds so you can inspect the artifact; pass --strict-gate to block "
            "export automatically on regressions."
        ),
        checks=checks,
        tolerance=gate.tolerance,
        alpha=gate.alpha,
        strict_gate=False,
        verdict="regressed",
        canary_regressed=True,
    )


def _moved(better: int, worse: int, alpha: float) -> str:
    """The paired sign-test evidence behind a binary check's verdict, in one clause."""
    p = mcnemar_exact(gains=better, losses=worse)[0]
    significant = "significant" if p <= alpha else "not significant"
    return (
        f"better on {better} item(s), worse on {worse}; the drop is {significant} "
        f"(exact one-sided p={p:.3g}, alpha {alpha})"
        if worse > better
        else f"better on {better} item(s), worse on {worse}: no drop"
    )


def _continuous_clause(cont: Mapping[str, Any], alpha: float) -> str:
    """Describe continuous paired statistics (sign counts + Wilcoxon + bootstrap CI)."""
    better = int(cont["better"])
    worse = int(cont["worse"])
    wilc = cont["wilcoxon"]
    p_reg = float(wilc["p_regression"])
    p_imp = float(wilc["p_improvement"])
    parts = [f"better on {better} item(s), worse on {worse}"]
    if cont.get("non_finite_candidate"):
        parts.append(f"{cont['non_finite_candidate']} non-finite value(s) after training")
    elif cont.get("mean_delta") is not None:
        ci = cont.get("bootstrap_ci")
        ci_text = f" [{ci[0]:+.4g}, {ci[1]:+.4g}]" if ci else ""
        parts.append(
            f"mean improvement delta {cont['mean_delta']:+.4g} (95% bootstrap CI{ci_text})"
        )
    parts.append(f"Wilcoxon p(reg)={p_reg:.3g}, p(imp)={p_imp:.3g} at alpha {alpha}")
    return "; ".join(parts)


def _heldout_check(
    probe: str, reference: HeldoutScore, final: HeldoutScore, alpha: float
) -> GateCheck:
    """Evaluate a paired :class:`HeldoutScore` using continuous or binary stats + generation sanity."""
    before, after, unscored = heldout_pairs(reference, final)
    n = len(before)
    better, worse, _ties = (
        sign_counts(before, after, higher_is_better=reference.higher_is_better)
        if n
        else (0, 0, 0)
    )
    mean_before = math.fsum(before) / n if n else 0.0
    finite_after = [v for v in after if math.isfinite(v)]
    has_non_finite = len(finite_after) < n
    mean_after = (
        math.fsum(finite_after) / len(finite_after)
        if finite_after and not has_non_finite
        else (float("nan") if has_non_finite else 0.0)
    )
    unit = "task" if reference.metric == "task_reward" else "row"
    after_label = "non-finite" if has_non_finite else f"{mean_after:.4g}"
    means = (
        f"mean {reference.metric} {mean_before:.4g} -> {after_label} on {n} unseen {unit}(s)"
        + (
            f" ({unscored} more could not be scored and were left out)"
            if unscored
            else ""
        )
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
    sanity_dict = sanity.as_dict() if sanity is not None else None

    use_continuous = bool(n) and (
        reference.metric in ("nll", "margin")
        or (reference.is_continuous and not is_binary_outcomes(before, after))
    )
    cont: dict[str, Any] | None = (
        continuous_paired_test(
            before, after, higher_is_better=reference.higher_is_better, alpha=alpha
        )
        if use_continuous
        else None
    )

    resolvable = bool(n) and significant_regression(better=0, worse=n, alpha=alpha)
    if cont is not None:
        is_regressed = resolvable and continuous_significant_regression(cont, alpha=alpha)
        is_improved = resolvable and continuous_significant_improvement(cont, alpha=alpha)
        evidence_clause = _continuous_clause(cont, alpha)
    else:
        is_regressed = resolvable and significant_regression(
            better=better, worse=worse, alpha=alpha
        )
        is_improved = resolvable and significant_improvement(
            better=better, worse=worse, alpha=alpha
        )
        evidence_clause = _moved(better, worse, alpha)

    if is_regressed:
        verdict = "regressed"
        reason = f"{probe} regressed: {means}; {evidence_clause}"
        if sanity is not None and not sanity.passed:
            reason += "; generation sanity also failed: " + "; ".join(sanity.warnings)
    elif sanity is not None and not sanity.passed:
        # Generation sanity ALWAYS blocks certification, even when NLL improved.
        verdict = "generation_warning"
        is_improved = False
        reason = (
            f"{probe} generation sanity failed: {'; '.join(sanity.warnings)} "
            f"(not certified even though {means}; {evidence_clause})"
        )
    elif not resolvable:
        verdict = "indeterminate"
        reason = (
            f"{probe}: {means}; with {n} scored {unit}(s), even every one getting worse "
            f"could not be told apart from chance at alpha {alpha}, so no outcome could have "
            f"failed this check. Hold back more {unit}s to make it one."
        )
    else:
        verdict = "held"
        reason = f"{probe} held: {means}; {evidence_clause}"

    safe_final = 0.0 if not math.isfinite(mean_after) else mean_after
    return GateCheck(
        probe=probe,
        reference=mean_before,
        final=safe_final,
        delta=(better - worse) / n if n else 0.0,
        verdict=verdict,
        reason=reason,
        improved=is_improved,
        statistics=cont,
        generation_sanity=sanity_dict,
    )


def _verdict(
    checks: tuple[GateCheck, ...],
    tolerance: float,
    alpha: float = ALPHA,
    *,
    strict_gate: bool = False,
) -> GateVerdict:
    if not checks:
        return GateVerdict(
            status="not_applicable",
            certified=False,
            blocks_export=False,
            reason=(
                "no invariant was declared, so nothing was checked. Export proceeds "
                "and is NOT certified: a certification granted on no evidence is the "
                "same rubber stamp as one granted on a reference that cannot "
                "discriminate. Declare a probe with setpoint 'no-regression' to make "
                "this gate say something."
            ),
            checks=(),
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=strict_gate,
            verdict="inconclusive",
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
                "NOT CERTIFIED (advisory regression warning) — "
                + detail
                + ". Export proceeds so you can inspect the artifact; pass --strict-gate to "
                "block export automatically on regressions."
            ),
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=False,
            verdict="regressed",
        )

    gen_warnings = [c for c in checks if c.verdict == "generation_warning"]
    if gen_warnings:
        detail = "; ".join(c.reason for c in gen_warnings)
        prefix = "EXPORT BLOCKED — " if strict_gate else "NOT CERTIFIED — "
        suffix = (
            ""
            if strict_gate
            else ". Export proceeds so you can inspect the artifact; pass --strict-gate to block export."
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
        )

    unmeasurable = [c for c in checks if c.verdict == "indeterminate"]
    if unmeasurable:
        return GateVerdict(
            status="indeterminate",
            certified=False,
            blocks_export=False,
            reason=(
                "NOT CERTIFIED — no outcome of this check could have failed it (the "
                "untouched model's score has no room to fall past the tolerance, or "
                "there are too few items for any drop to be told apart from chance): "
                + "; ".join(c.reason for c in unmeasurable)
                + ". Nothing here is a failure of the run; it is a statement about "
                "what this reference is able to show. A reference further above the "
                "floor, or more items, produces a gate that can certify."
            ),
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
            strict_gate=strict_gate,
            verdict="inconclusive",
        )

    summary = "improved" if any(c.improved for c in checks) else "held"
    return GateVerdict(
        status="certified",
        certified=True,
        blocks_export=False,
        reason="every declared invariant held: " + "; ".join(c.reason for c in checks),
        checks=checks,
        tolerance=tolerance,
        alpha=alpha,
        strict_gate=strict_gate,
        verdict=summary,
    )


def _unscored(reference: PackScore, final: PackScore) -> str:
    """Say how many probes produced nothing, on either side."""
    silent = [
        (label, score.n - score.scored)
        for label, score in (("reference", reference), ("final", final))
        if score.n - score.scored
    ]
    if not silent:
        return ""
    detail = "; ".join(f"{n} of {reference.n} on the {label}" for label, n in silent)
    return (
        f" [probes that produced no completion at all: {detail} — an unmeasured "
        f"probe counts as a miss here, so a generation failure and a capability "
        f"drop reach this verdict by the same arithmetic]"
    )


def _refuse_incomparable(probe: str, reference: PackScore, final: PackScore) -> None:
    if reference.n != final.n:
        raise ValueError(
            f"{probe}: the reference scored {reference.n} probes and the final score "
            f"{final.n}. That is not a regression, it is a different probe set, and "
            f"reporting the difference as a capability drop would be a fabricated "
            f"result."
        )
    if reference.digest != final.digest:
        raise ValueError(
            f"{probe}: the two scores carry different pack digests "
            f"({reference.digest} vs {final.digest}) — same prompt count, different "
            f"frozen prompt set. Nothing about the shapes gives this away, which is "
            f"exactly why it is checked rather than assumed."
        )
