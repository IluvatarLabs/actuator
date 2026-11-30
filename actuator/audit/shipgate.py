"""The ship-gate — the appliance's last step, a regression check before export.

The final appliance step is a **ship-gate**: export is blocked if declared
invariants (e.g. tool-calling/JSON format adherence on held-out prompts) silently
broke, regardless of headline metrics.

The four words carrying the weight are **regardless of headline metrics**. A run
that moved its target and quietly lost JSON adherence looks like a success in
every number anyone reports; the gate exists because that is the shape of the
failure, not an edge case of it.

**Three verdicts, not two.** ``held`` and ``regressed`` are the obvious pair. The
third, ``indeterminate``, is what stops this from being a rubber stamp: if the
untouched model's score on an invariant sits at or below the tolerance that would
count as a regression, then no outcome it can produce would fail this check. "No
regression from zero" is true and worthless. Reporting it as a pass is a gate with
a hole exactly the shape of the gate, which is not a gate.

**Degeneracy is DOWNWARD headroom, and only that.** A reference with zero
per-probe spread is not unusable: a **saturated** pack is the state a healthy model
is expected to be in, and the one with the most room to fall of any reference
there is, so treating it as unusable would make it unblockable.
:meth:`~actuator.probes.pack.PackScore.cannot_fall_beyond` decides it, against the
tolerance actually in force, and a 64/64 -> 0/64 fall blocks.

**Blocking and certifying are different questions.** The gate blocks on *broke*,
and "cannot tell" is not "broke": blocking every small-model run would get the
gate switched off, and certifying one would be the rubber stamp. So an
indeterminate gate lets the export proceed and refuses to certify it, loudly, on
the receipt.

**"Broke" means a regression significant at alpha, one-sided.** A point comparison
would block a neutral candidate with odd churn with probability 0.5 (``eval/stats.py``'s
header). Every check is paired evidence, item by item: a pack's or an lm-eval task's 0/1
outcomes, or the held-out rows' per-row scores
(:class:`~actuator.eval.heldout.HeldoutScore`), reduced to better, worse and tied items
(:func:`~actuator.eval.stats.sign_counts`) and blocked only when the exact one-sided sign
test says the drop is not chance
(:func:`~actuator.eval.stats.significant_regression`). A drop that is not significant
holds, and its reason says so with the counts and the p. A real regression blocks,
and a check where no outcome could be significant (a reference at the floor, too few
items) is ``indeterminate``: the rule above, a gate that cannot fail is not one.
A trained value that is not a number (a diverged run's NaN loss) counts as worse, never as
better (:func:`~actuator.eval.stats.sign_counts`).
"""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.eval.heldout import HeldoutScore
from actuator.eval.heldout import paired as heldout_pairs
from actuator.eval.stats import ALPHA, mcnemar_exact, sign_counts, significant_regression
from actuator.probes.pack import PackScore

__all__ = ["GateCheck", "GateVerdict", "ship_gate"]


@dataclass(frozen=True)
class GateCheck:
    """One declared invariant, measured twice."""

    probe: str
    reference: float
    final: float
    delta: float
    verdict: str
    """``held`` | ``regressed`` | ``indeterminate``."""

    reason: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "probe": self.probe,
            "reference": self.reference,
            "final": self.final,
            "delta": self.delta,
            "verdict": self.verdict,
            "reason": self.reason,
        }


@dataclass(frozen=True)
class GateVerdict:
    """The gate's answer, and whether an export may call itself certified."""

    status: str
    """``certified`` | ``blocked`` | ``indeterminate`` | ``not_applicable``."""

    certified: bool
    """True only when the gate ran against a usable reference and everything held."""

    blocks_export: bool
    """Whether this verdict authorizes writing a deployable artifact.

    The measured :func:`ship_gate` sets this only for a regression. A backend
    path that cannot produce reference/final evidence may also construct an
    explicit ``blocked`` verdict: absence of measurement is not a regression,
    but exporting from it would fabricate certification.
    """

    reason: str
    checks: tuple[GateCheck, ...]
    tolerance: float
    alpha: float = ALPHA
    """The one-sided significance level a regression must reach to block."""

    def as_dict(self) -> dict[str, Any]:
        return {
            "status": self.status,
            "certified": self.certified,
            "blocks_export": self.blocks_export,
            "reason": self.reason,
            "tolerance": self.tolerance,
            "alpha": self.alpha,
            "checks": [c.as_dict() for c in self.checks],
        }


def ship_gate(
    pairs: Mapping[str, tuple[PackScore, PackScore] | tuple[HeldoutScore, HeldoutScore]],
    *,
    tolerance: float = 0.0,
    alpha: float = ALPHA,
) -> GateVerdict:
    """Adjudicate every declared invariant.

    Args:
        pairs: probe name -> ``(reference score, final score)``. The reference is
            the untouched model's, from the baseline flow: two ``PackScore``s (a pack, an
            lm-eval task), or two ``HeldoutScore``s for ``heldout``.
        tolerance: how far a fraction may fall and still count as held. Defaults
            to **zero**, because ``no-regression`` is what the recipe said. A pack's
            regression blocks only when it is both past the tolerance and significant.
        alpha: the one-sided level a regression must reach to block.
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
                    reason=(
                        f"{probe} held: {reference.hits}/{reference.n} -> "
                        f"{final.hits}/{final.n} ({delta:+.3f}); {moved}"
                        + _unscored(reference, final)
                    ),
                )
            )

    return _verdict(tuple(checks), tolerance, alpha)


def _moved(better: int, worse: int, alpha: float) -> str:
    """The paired evidence behind a check's verdict, in one clause."""
    p = mcnemar_exact(gains=better, losses=worse)[0]
    significant = "significant" if p <= alpha else "not significant"
    return (
        f"better on {better} item(s), worse on {worse}; the drop is {significant} "
        f"(exact one-sided p={p:.3g}, alpha {alpha})"
        if worse > better
        else f"better on {better} item(s), worse on {worse}: no drop"
    )


def _heldout_check(
    probe: str, reference: HeldoutScore, final: HeldoutScore, alpha: float
) -> GateCheck:
    """The held-out check: the per-row values of both models, by the same sign test, on the
    rows both were scored on (a row that could not be scored is left out and counted,
    :func:`~actuator.eval.heldout.paired`; too few scored rows make it ``indeterminate``).
    ``reference`` and ``final`` on the check are each model's mean over those rows, in the
    metric's units; ``delta`` is the net share of them that got better, ``(better - worse) /
    n``, positive when the trained model is better: the convention of every pack check's
    ``delta`` and of the receipt's ``heldout`` block."""
    before, after, unscored = heldout_pairs(reference, final)
    n = len(before)
    better, worse, _ties = (
        sign_counts(before, after, higher_is_better=reference.higher_is_better)
        if n
        else (0, 0, 0)
    )
    mean_before = sum(before) / n if n else 0.0
    mean_after = sum(after) / n if n else 0.0
    # A container task set's check (its measure `task_reward`) is on its unseen tasks.
    unit = "task" if reference.metric == "task_reward" else "row"
    means = (
        f"mean {reference.metric} {mean_before:.4g} -> {mean_after:.4g} on {n} unseen {unit}(s)"
        + (
            f" ({unscored} more could not be scored and were left out)"
            if unscored
            else ""
        )
    )
    if not n or not significant_regression(better=0, worse=n, alpha=alpha):
        verdict = "indeterminate"
        reason = (
            f"{probe}: {means}; with {n} scored {unit}(s), even every one getting worse "
            f"could not be told apart from chance at alpha {alpha}, so no outcome could have "
            f"failed this check. Hold back more {unit}s to make it one."
        )
    elif significant_regression(better=better, worse=worse, alpha=alpha):
        verdict, reason = "regressed", f"{probe} regressed: {means}; {_moved(better, worse, alpha)}"
    else:
        verdict, reason = "held", f"{probe} held: {means}; {_moved(better, worse, alpha)}"
    return GateCheck(
        probe=probe,
        reference=mean_before,
        final=mean_after,
        delta=(better - worse) / n if n else 0.0,
        verdict=verdict,
        reason=reason,
    )


def _verdict(
    checks: tuple[GateCheck, ...], tolerance: float, alpha: float = ALPHA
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
        )

    regressed = [c for c in checks if c.verdict == "regressed"]
    if regressed:
        return GateVerdict(
            status="blocked",
            certified=False,
            blocks_export=True,
            reason="EXPORT BLOCKED — " + "; ".join(c.reason for c in regressed),
            checks=checks,
            tolerance=tolerance,
            alpha=alpha,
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
        )

    return GateVerdict(
        status="certified",
        certified=True,
        blocks_export=False,
        reason="every declared invariant held: " + "; ".join(c.reason for c in checks),
        checks=checks,
        tolerance=tolerance,
        alpha=alpha,
    )


def _unscored(reference: PackScore, final: PackScore) -> str:
    """Say how many probes produced nothing, on either side.

    A model which emitted nothing *"has not scored zero — it has not been measured,
    and the two must not print alike"* (``PackScore.scored``). An unscored probe
    counts as a miss in ``hits``, so a generation failure on enough probes blocks an
    export as a **capability regression** would, a different event with the same
    number. This clause names the unscored probes in the gate's reason, so an
    operator reading only that reason can tell the two apart.
    """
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
