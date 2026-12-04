"""Paired continuous statistics: Wilcoxon signed-rank and deterministic paired bootstrap CI.

Pins exact Wilcoxon subset-sum probabilities (both untied and tied), verifies
the tie-corrected normal approximation on large vectors, and proves that
magnitude-sensitive tests catch catastrophic blow-ups hidden behind tiny
majority wins (the exact trap that a pure sign test misses).
"""

from __future__ import annotations

import json
import math

import pytest

from actuator.audit.shipgate import ship_gate
from actuator.eval.heldout import HeldoutScore
from actuator.eval.stats import (
    continuous_paired_test,
    continuous_significant_improvement,
    continuous_significant_regression,
    paired_bootstrap_ci,
    sign_counts,
    significant_regression,
    wilcoxon_signed_rank,
)


class TestWilcoxonExact:
    def test_five_all_worse_matches_exact_one_in_thirty_two(self) -> None:
        ref = [1.0, 1.0, 1.0, 1.0, 1.0]
        cand = [1.1, 1.2, 1.3, 1.4, 1.5]  # NLL went up on all 5
        res = wilcoxon_signed_rank(ref, cand, higher_is_better=False)
        assert res["exact"] is True
        assert res["n_nonzero"] == 5
        assert res["w_pos"] == 0.0
        assert res["w_neg"] == 15.0
        assert res["p_regression"] == pytest.approx(1.0 / 32.0)
        assert res["p_improvement"] == pytest.approx(1.0)
        assert res["p_two_sided"] == pytest.approx(2.0 / 32.0)

    def test_exact_four_worse_one_tiny_win(self) -> None:
        ref = [2.0, 2.0, 2.0, 2.0, 2.0]
        # Magnitudes: 0.01 (win, rank 1), 0.1 (loss, rank 2), 0.2 (rank 3), 0.3 (rank 4), 0.4 (rank 5)
        cand = [1.99, 2.1, 2.2, 2.3, 2.4]
        res = wilcoxon_signed_rank(ref, cand, higher_is_better=False)
        assert res["exact"] is True
        assert res["w_pos"] == pytest.approx(1.0)
        assert res["w_neg"] == pytest.approx(14.0)
        # Only subsets {2,3,4,5} and {1,2,3,4,5} achieve W- >= 14 -> 2/32 = 0.0625
        assert res["p_regression"] == pytest.approx(2.0 / 32.0)

    def test_exact_handles_ties_and_zeros(self) -> None:
        ref = [1.0, 1.0, 1.0, 1.0, 1.0, 1.0]
        cand = [1.0, 2.0, 2.0, 2.0, 2.0, 2.0]  # 1 zero diff + 5 tied losses
        res = wilcoxon_signed_rank(ref, cand, higher_is_better=False)
        assert res["exact"] is True
        assert res["n_nonzero"] == 5
        assert res["p_regression"] == pytest.approx(1.0 / 32.0)

    def test_all_identical_returns_p_one(self) -> None:
        ref = [1.5] * 25
        res = wilcoxon_signed_rank(ref, ref, higher_is_better=False)
        assert res["n_nonzero"] == 0
        assert res["p_regression"] == 1.0
        assert res["p_improvement"] == 1.0
        assert res["p_two_sided"] == 1.0


class TestMagnitudeBlowupTrap:
    def test_110_tiny_wins_and_90_catastrophic_blowups_caught_as_regression(self) -> None:
        """The exact sign-test trap: 110 tiny -0.001 NLL wins and 90 catastrophic +5.0 blow-ups.

        Pure sign test counts better=110 > worse=90 and fails to flag a regression.
        Wilcoxon signed-rank + paired bootstrap CI catch the massive magnitude collapse,
        and ship_gate refuses to certify it.
        """
        ref = [2.0] * 200
        cand = [1.999] * 110 + [7.0] * 90  # lower NLL is better

        better, worse, ties = sign_counts(ref, cand, higher_is_better=False)
        assert (better, worse, ties) == (110, 90, 0)
        # Pure sign test misses this completely!
        assert significant_regression(better=better, worse=worse) is False

        stats = continuous_paired_test(ref, cand, higher_is_better=False)
        assert stats["wilcoxon"]["exact"] is False
        assert stats["wilcoxon"]["w_neg"] > stats["wilcoxon"]["w_pos"]
        assert stats["wilcoxon"]["p_regression"] < 1e-6
        assert stats["mean_delta"] == pytest.approx((110 * 0.001 - 90 * 5.0) / 200.0)
        assert stats["mean_delta"] < -2.0
        assert stats["bootstrap_ci"] is not None
        assert stats["bootstrap_ci"][1] < 0.0  # entire 95% CI strictly negative
        assert continuous_significant_regression(stats) is True
        assert continuous_significant_improvement(stats) is False

        # Ship-gate catches it as a regression and NEVER certifies it.
        verdict = ship_gate(
            {
                "heldout": (
                    HeldoutScore("nll", tuple(ref)),
                    HeldoutScore("nll", tuple(cand)),
                )
            }
        )
        assert verdict.status == "regressed"
        assert verdict.verdict == "regressed"
        assert verdict.certified is False
        assert verdict.blocks_export is False  # advisory by default

        strict = ship_gate(
            {
                "heldout": (
                    HeldoutScore("nll", tuple(ref)),
                    HeldoutScore("nll", tuple(cand)),
                )
            },
            strict_gate=True,
        )
        assert strict.status == "blocked"
        assert strict.blocks_export is True

    def test_extreme_tail_blowups_caught_by_paired_bootstrap_ci(self) -> None:
        """Even 195 tiny wins + 5 huge +100.0 NLL blow-ups is caught by paired bootstrap CI."""
        ref = [2.0] * 200
        cand = [1.999] * 195 + [102.0] * 5
        stats = continuous_paired_test(ref, cand, higher_is_better=False)
        assert stats["mean_delta"] < -2.0
        assert stats["bootstrap_ci"] is not None
        assert stats["bootstrap_ci"][1] < 0.0
        assert continuous_significant_regression(stats) is True
        assert continuous_significant_improvement(stats) is False

    def test_genuine_continuous_improvement_detected_and_certified(self) -> None:
        ref = [2.5] * 60
        cand = [1.8] * 48 + [2.6] * 12
        stats = continuous_paired_test(ref, cand, higher_is_better=False)
        assert stats["mean_delta"] > 0.4
        assert stats["bootstrap_ci"][0] > 0.0
        assert stats["wilcoxon"]["p_improvement"] < 1e-6
        assert continuous_significant_regression(stats) is False
        assert continuous_significant_improvement(stats) is True

        verdict = ship_gate(
            {
                "heldout": (
                    HeldoutScore("nll", tuple(ref)),
                    HeldoutScore("nll", tuple(cand)),
                )
            }
        )
        assert verdict.status == "certified"
        assert verdict.verdict == "improved"
        assert verdict.certified is True


class TestBootstrapAndNonFinite:
    def test_paired_bootstrap_ci_is_deterministic(self) -> None:
        ref = [1.0 + 0.01 * i for i in range(40)]
        cand = [0.85 + 0.01 * i + (0.05 if i % 4 == 0 else -0.02) for i in range(40)]
        first = paired_bootstrap_ci(ref, cand, higher_is_better=False, seed=0)
        second = paired_bootstrap_ci(ref, cand, higher_is_better=False, seed=0)
        assert first == second
        assert first[0] is not None and first[1] is not None
        assert first[0] < first[1]

    def test_non_finite_candidate_is_regression_and_strict_json_safe(self) -> None:
        ref = [2.0] * 20
        cand = [1.5] * 18 + [math.nan, math.inf]
        stats = continuous_paired_test(ref, cand, higher_is_better=False)
        assert stats["non_finite_candidate"] == 2
        assert stats["mean_delta"] is None
        assert stats["bootstrap_ci"] is None
        assert continuous_significant_regression(stats) is True
        assert continuous_significant_improvement(stats) is False
        # Must serialize cleanly under strict JSON (no NaN/Inf literals).
        encoded = json.dumps(stats, allow_nan=False)
        assert "NaN" not in encoded and "Infinity" not in encoded
