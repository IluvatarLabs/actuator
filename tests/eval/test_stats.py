"""Exact paired statistics pinned against values computed independently of the code
under test.

14 losses / 5 gains gives one-sided exact McNemar p = 16664/524288 (0.032; two-sided
0.064) and a 95% interval on the paired difference (Newcombe 1998, method 10) of
[-0.264956, -0.010359], which excludes 0 as the one-sided p says. Wilson 95% on 49/64 is
[64.9%, 85.3%]. The minimal detectable regression on 64 items is pinned at ten
discordant counts, each from direct binomial summation.
"""


import pytest

from actuator.eval.stats import (
    mcnemar_exact,
    minimal_detectable_regression,
    paired_delta_ci,
    wilson_interval,
)


class TestMcNemarExact:
    def test_14_losses_5_gains_is_marginally_significant_one_sided(self):
        one_sided, two_sided = mcnemar_exact(gains=5, losses=14)
        assert one_sided == 16664 / 524288  # exact rational: sum C(19,k) k=14..19 over 2^19
        assert round(one_sided, 3) == 0.032
        assert round(two_sided, 3) == 0.064


class TestWilsonInterval:
    def test_wilson_interval_on_49_of_64(self):
        low, high = wilson_interval(49, 64)
        assert round(low, 3) == 0.649
        assert round(high, 3) == 0.853


class TestPairedDeltaCI:
    def test_14_losses_5_gains_interval_excludes_zero_as_its_one_sided_p_says(self):
        # n=64, reference 49 hits, 14 losses / 5 gains: both-hit 35, both-miss 10.
        # Newcombe (1998), method 10: [-0.264956, -0.010359].
        low, high = paired_delta_ci(both_hit=35, ref_only=14, cand_only=5, both_miss=10)
        assert round(low, 6) == -0.264956
        assert round(high, 6) == -0.010359
        assert high < 0  # coherent with one-sided p = 0.032 <= 0.05


class TestMinimalDetectableRegression:
    @pytest.mark.parametrize(
        ("discordant", "expected"),
        [(0, 0), (1, None), (4, None), (5, 5), (7, 7), (13, 7), (19, 9),
         (20, 10), (21, 9), (37, 11)],
    )
    def test_pins_from_direct_binomial_summation(self, discordant, expected):
        assert minimal_detectable_regression(64, discordant) == expected
