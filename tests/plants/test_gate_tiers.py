"""The plant-ID gate: scale invariance and the two-tier evidence policy.

The raw ``K_snr`` statistic rises with noise, scales with the PV's unit choice, and
saturates in N, so a gate on it can refuse a well-identified plant and pass
estimates it should refuse.

The raw statistic (``compute_K_snr``) is also exported.
These tests cover the product statistic and the tiers built on it. The RETUNE
threshold (``RETUNE_MIN_K_SNR``, 1.0) has not been validated by measurements with
this control law.
"""

from __future__ import annotations

import pytest

from actuator.core.excite import PRBSExciter
from actuator.core.gates import (
    AUTHORIZE_MIN_K_SNR,
    RETUNE_MIN_K_SNR,
    GateTier,
    compute_K_snr,
    compute_K_snr_normalized,
    passes_plant_id_gate,
)
from actuator.core.ident import RLSEstimator

from .fopdt import FOPDTPlant

PV_HI, PV_LO, U_MAX = 1.0, 0.0, 5.0


def identify(
    *,
    n: int,
    amplitude: float = 5.0,
    noise: float = 1e-3,
    pv_scale: float = 1.0,
    excited: bool = True,
    initial_covariance: float = 1000.0,
    cov_reset_threshold: float = 1e4,
    seed: int = 5,
) -> RLSEstimator:
    """Run a PRBS (or unexcited) identification and return the estimator."""
    plant = FOPDTPlant(
        a1=0.85, b0=0.03 * pv_scale, y0=1.0 * pv_scale,
        noise_sigma=noise * pv_scale, seed=seed, y_min=-1e9, y_max=1e9,
    )
    prbs = PRBSExciter(
        level_lo=0.0, level_hi=amplitude, min_hold_steps=8, max_hold_steps=25, seed=1234
    )
    rls = RLSEstimator(
        forgetting_factor=1.0,
        initial_covariance=initial_covariance,
        cov_reset_threshold=cov_reset_threshold,
    )
    y_prev = None
    u_prev = None
    for _ in range(n):
        u = prbs.step() if excited else 0.0
        y = plant.y
        if y_prev is not None:
            rls.update(y, y_prev, u_prev)
        y_prev, u_prev = y, u
        plant.step(u)
    return rls


# ==========================================================================
# The statistic
# ==========================================================================


def test_unnormalized_statistic_scales_with_the_pv_unit_and_ours_does_not():
    """The headline property. Diffuse prior, so the estimator itself is scale-free."""
    kwargs = {"n": 800, "initial_covariance": 1e7, "cov_reset_threshold": 1e12}
    base = identify(pv_scale=1.0, **kwargs)
    scaled = identify(pv_scale=1000.0, **kwargs)
    f_base = base.get_fopdt_params(1.0)
    f_scaled = scaled.get_fopdt_params(1.0)

    # The raw statistic: exactly x1000 — the same plant flips PASS/FAIL on a unit choice.
    assert compute_K_snr(scaled, f_scaled) == pytest.approx(
        1000.0 * compute_K_snr(base, f_base), rel=1e-3
    )

    # Ours: invariant.
    assert compute_K_snr_normalized(scaled, f_scaled) == pytest.approx(
        compute_K_snr_normalized(base, f_base), rel=1e-4
    )


# ==========================================================================
# The tiers
# ==========================================================================


def test_very_short_window_fails_authorize_but_may_clear_retune():
    """The tiers must actually separate, or having two is theatre. Since the
    RETUNE tier also requires tau identified, the regime (30 samples) is one where
    both of its criteria hold."""
    rls = identify(n=30, amplitude=5.0, noise=3e-2)
    fopdt = rls.get_fopdt_params(1.0)
    stat = compute_K_snr_normalized(rls, fopdt)
    assert stat is not None
    assert RETUNE_MIN_K_SNR <= stat < AUTHORIZE_MIN_K_SNR, (
        f"pick a regime that separates the tiers; got {stat}"
    )
    assert not passes_plant_id_gate(
        rls, fopdt, pv_hi=PV_HI, pv_lo=PV_LO, u_max=U_MAX, tier=GateTier.AUTHORIZE
    )[0]
    assert passes_plant_id_gate(
        rls, fopdt, pv_hi=PV_HI, pv_lo=PV_LO, u_max=U_MAX, tier=GateTier.RETUNE,
        gain_clamps_active=True, slew_limits_active=True,
    )[0]
