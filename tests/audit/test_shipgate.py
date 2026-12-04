"""The ship-gate, and the hole it must not have.

The final appliance step is a **ship-gate**, a regression check before export: export
is blocked if declared invariants (e.g. tool-calling/JSON format adherence on held-out
prompts) silently broke, regardless of headline metrics.

Three verdicts, and the third is the one that makes the gate real. A reference
that scored zero, or too few items right for losing all of them to be significant,
cannot detect a regression — so certifying against it would be a rubber stamp
wearing a gate's name.

One receipt can hold both cases: a property whose reference scored zero is reported
``UNMEASURABLE`` instead of preserved, while a pack the untouched model scores with
spread (``format-invariants``, across its five output shapes) is a reference that can
discriminate, and the gate certifies against it.
"""

from __future__ import annotations

import pytest

from actuator.audit.shipgate import ship_gate
from actuator.probes.pack import PackScore


def score(hits: int, n: int = 8, *, pack: str = "format-invariants") -> PackScore:
    """A score with genuine spread, so it is a usable reference."""
    per = tuple([1.0] * hits + [0.0] * (n - hits))
    return PackScore(pack=pack, n=n, scored=n, hits=hits, per_probe=per, digest="sha256:x")


def flat(value: float, n: int = 8, *, pack: str = "format-invariants") -> PackScore:
    per = tuple([value] * n)
    return PackScore(
        pack=pack, n=n, scored=n, hits=int(sum(per)), per_probe=per, digest="sha256:x"
    )


# ---------------------------------------------------------------------------
# held / regressed / indeterminate
# ---------------------------------------------------------------------------


def test_a_drop_chance_explains_holds_and_does_not_block_the_export() -> None:
    """6/8 -> 2/8 loses four items and gains none: one-sided p = 0.0625, above alpha 0.05,
    so the drop cannot be told apart from chance and the gate holds it (only a significant
    regression blocks); a point comparison would block this run. The gate stays certified,
    not indeterminate: losing all six reference hits would be significant (p = 0.5**6), so
    this check could have failed. A significant drop still blocks: the saturated collapse
    below."""
    verdict = ship_gate({"format-invariants": (score(6), score(2))})
    assert [check.verdict for check in verdict.checks] == ["held"]
    assert verdict.status == "certified"
    assert verdict.certified is True
    assert verdict.blocks_export is False
    assert "format-invariants" in verdict.reason


def test_a_degenerate_reference_is_indeterminate_and_never_certifies() -> None:
    """The hole this gate must not have.

    "No regression from zero" is true and worthless. A gate that reports it as a
    pass is a gate with a hole exactly the shape of the gate.
    """
    verdict = ship_gate({"format-invariants": (score(0), score(0))})
    assert verdict.status == "indeterminate"
    assert verdict.certified is False
    assert "0 of 8" in verdict.reason or "0/8" in verdict.reason


def test_a_saturated_reference_that_collapsed_is_advisory_by_default_and_blocks_under_strict_gate() -> None:
    """A saturated reference that collapses is the gate's own design case.

    64/64 -> 0/64 is caught as a regression and never certified. By default
    (advisory mode, ``strict_gate=False``), export proceeds with status
    ``regressed`` so users can inspect the artifact; under ``strict_gate=True``
    (``--strict-gate``), export is blocked (``status == "blocked"``,
    ``blocks_export is True``).
    """
    advisory = ship_gate({"format-invariants": (flat(1.0, 64), flat(0.0, 64))})
    assert advisory.status == "regressed"
    assert advisory.verdict == "regressed"
    assert advisory.certified is False
    assert advisory.blocks_export is False
    assert advisory.strict_gate is False

    strict = ship_gate({"format-invariants": (flat(1.0, 64), flat(0.0, 64))}, strict_gate=True)
    assert strict.status == "blocked"
    assert strict.verdict == "regressed"
    assert strict.certified is False
    assert strict.blocks_export is True
    assert strict.strict_gate is True


def test_declaring_no_invariant_is_not_a_pass() -> None:
    """Certifying on zero evidence is the same rubber stamp by another route."""
    verdict = ship_gate({})
    assert verdict.certified is False
    assert verdict.blocks_export is False
    assert verdict.status == "not_applicable"
    assert "no invariant" in verdict.reason.lower()


# ---------------------------------------------------------------------------
# the record
# ---------------------------------------------------------------------------


def test_a_pair_whose_digests_differ_is_refused() -> None:
    """Same length, different frozen prompt set. Worse than a mismatch, because
    nothing about the shapes gives it away."""
    a = score(4, 8)
    b = PackScore(
        pack="format-invariants",
        n=8,
        scored=8,
        hits=4,
        per_probe=a.per_probe,
        digest="sha256:different",
    )
    with pytest.raises(ValueError) as exc:
        ship_gate({"format-invariants": (a, b)})
    assert "digest" in str(exc.value)
