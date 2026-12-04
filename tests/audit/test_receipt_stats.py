"""The receipt's verdicts carry their own statistics.

``audit/receipt.py`` holds both per-item vectors, so its verdict is not
``met = delta >= -tolerance`` alone. It is the surface every ``actuator run``
prints, so it is where a point verdict printed as certainty would do the most
damage.

What is pinned here is the *policy*, on this surface, in both directions:

* a point **fail** keeps blocking and carries its exact p and interval (a
  categorical rejection is never folded into "cannot tell");
* a point **pass** the instrument cannot resolve renders ``met = None`` with the
  power reason;
* a drop inside a tolerance the instrument **can** resolve stays ``held``;
* the ship-gate's own blocking verdict is untouched by any of it.
"""

from __future__ import annotations

import pytest

from actuator.audit.receipt import outcome_for
from actuator.audit.shipgate import ship_gate
from actuator.probes.pack import PackScore

PACK = "gsm8k-mini"


def pair(
    hits: int, *, losses: int, gains: int, n: int = 64, pack: str = PACK
) -> tuple[PackScore, PackScore]:
    """A reference/final pair with exactly the requested churn.

    The reference scores the first ``hits`` probes. The final loses ``losses`` of
    those and gains ``gains`` of the rest, so the paired 2x2 table is exactly
    what each test declares rather than whatever contiguous vectors happen to
    produce.
    """
    assert losses <= hits and gains <= n - hits
    reference = [1.0] * hits + [0.0] * (n - hits)
    final = list(reference)
    for index in range(losses):
        final[index] = 0.0
    for index in range(hits, hits + gains):
        final[index] = 1.0
    return (
        PackScore(pack=pack, n=n, scored=n, hits=int(sum(reference)),
                  per_probe=tuple(reference), digest="sha256:x"),
        PackScore(pack=pack, n=n, scored=n, hits=int(sum(final)),
                  per_probe=tuple(final), digest="sha256:x"),
    )


def outcome(reference, final, *, tolerance: float, kind: str = "relative"):
    return outcome_for(
        probe=PACK, declared=f"within {tolerance:.0%} of baseline", kind=kind,
        reference=reference, final=final, target=None, tolerance=tolerance,
    )


# ---------------------------------------------------------------------------
# the demotion, and what it must never touch
# ---------------------------------------------------------------------------


def test_an_underresolved_pass_is_unmeasurable_with_the_power_reason() -> None:
    reference, final = pair(20, losses=2, gains=3)
    result = outcome(reference, final, tolerance=0.03)
    assert result.met is None
    assert "1.92 of 64 probes" in result.reason
    assert "2 of them regressions" in result.reason
    assert "unmeasurable, not as preservation" in result.reason
    # The measured detail survives: the power sentence is appended, not swapped.
    assert "20/64 -> 21/64" in result.reason


def test_a_drop_inside_a_resolvable_tolerance_still_holds() -> None:
    """The declared tolerance is genuinely consulted, on a bound that resolves.

    Eight probes of tolerance against 13 changed probes: the smallest net
    regression distinguishable from churn there is 7 probes, so the bound is
    wider than the instrument's resolution and a point-pass means something.
    This is the tolerance case that stays ``held`` — without it, a rule that
    demoted every tolerance pass would look identical to ``met = delta >= 0.0``.
    """
    reference, final = pair(20, losses=7, gains=6)
    result = outcome(reference, final, tolerance=0.125)
    assert result.met is True
    assert result.statistics["bound_items"] == pytest.approx(8.0)
    assert result.statistics["minimal_detectable_items"] == 7


def test_a_categorical_rejection_is_never_folded_into_cannot_tell() -> None:
    """A categorical rejection: 37 losses, 0 gains, p ~ 7e-12, under a zero tolerance."""
    reference, final = pair(37, losses=37, gains=0)
    result = outcome(reference, final, tolerance=0.0, kind="no_regression")
    assert result.met is False
    assert result.statistics["p_one_sided"] == pytest.approx(2.0**-37)
    advisory = ship_gate({PACK: (reference, final)})
    assert advisory.status == "regressed"
    assert advisory.certified is False
    assert advisory.blocks_export is False
    strict = ship_gate({PACK: (reference, final)}, strict_gate=True)
    assert strict.status == "blocked"
    assert strict.blocks_export is True


def test_the_ship_gate_still_flags_a_real_regression_beside_a_demoted_pass() -> None:
    """The gate's verdict is its own (the one-sided sign test) and the
    receipt's demotion does not reach it: a demoted pass on one property cannot stop a
    genuine regression on another from failing certification (and blocking under strict_gate)."""
    held_reference, held_final = pair(20, losses=2, gains=3)
    lost_reference, lost_final = pair(40, losses=20, gains=0, pack="format-invariants")
    demoted = outcome(held_reference, held_final, tolerance=0.03)
    regressed = outcome_for(
        probe="format-invariants", declared="no-regression", kind="no_regression",
        reference=lost_reference, final=lost_final, target=None,
    )
    assert demoted.met is None
    assert regressed.met is False
    advisory = ship_gate({"format-invariants": (lost_reference, lost_final)})
    assert advisory.status == "regressed"
    assert advisory.certified is False
    assert advisory.blocks_export is False
    strict = ship_gate({"format-invariants": (lost_reference, lost_final)}, strict_gate=True)
    assert strict.status == "blocked"
    assert strict.blocks_export is True
