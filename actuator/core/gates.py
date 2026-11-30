"""Plant-ID gate — the preflight that must pass before a controller may act.

Two tests, run as a preflight before any controller is allowed to act:

1. **SNR**  ``|K_hat| / sigma(K_hat) >= 3``
2. **Authority**  ``|K_hat| * u_max >= 0.5 * |pv_hi - pv_lo|``

and a third: **tau identified**,
``(1 - a1) / se(a1) >= 2`` (:func:`compute_tau_resolution`), because SIMC sets
``T_i = tau`` and ``K`` can be well determined while ``tau`` is not.

``sigma(K_hat)`` uses the FULL delta method over the RLS posterior. With
``K = b0 / (1 - a1)`` and ``g(a1, b0) = b0/(1-a1)``::

    Var(K) ~= (1/(1-a1))^2 * Var(b0)
            + (b0/(1-a1)^2)^2 * Var(a1)
            + 2 * (1/(1-a1)) * (b0/(1-a1)^2) * Cov(a1, b0)

The Var(a1) and cross terms are *not* optional: dropping them is
anti-conservative — at ``|K| = 2`` with ``Var(a1)/Var(b0) = 1`` the
dropped terms roughly DOUBLE sigma_K, letting weakly-identified plants slip
through.

A zero-width PV range is a hard failure: the actuator has no observable
authority, so authority is undefined and an inverted-or-equal calibration must
not sneak through via ``abs(pv_hi - pv_lo)``.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from enum import Enum
from typing import Any

from actuator.core.ident import RLSEstimator

__all__ = [
    "AUTHORIZE_MIN_K_SNR",
    "DEFAULT_MIN_K_SNR",
    "MIN_TAU_T",
    "RETUNE_MIN_K_SNR",
    "TIER_THRESHOLDS",
    "GateStatistic",
    "GateTier",
    "PlantIDGateResult",
    "compute_K_snr",
    "compute_K_snr_from_terms",
    "compute_K_snr_normalized",
    "compute_gate_statistic",
    "compute_tau_resolution",
    "passes_plant_id_gate",
]

AUTHORIZE_MIN_K_SNR = 3.0
"""Evidence bar for active mode."""

RETUNE_MIN_K_SNR = 1.0
"""Evidence bar for a gain update on an already-bounded loop. See
:func:`passes_plant_id_gate` for why this tier exists and what it requires."""

DEFAULT_MIN_K_SNR = AUTHORIZE_MIN_K_SNR

MIN_TAU_T = 2.0
"""Both tiers also need ``tau`` identified: ``1 - a1`` resolved at two standard
errors of ``a1``. See :func:`compute_tau_resolution`."""


class GateStatistic(Enum):
    UNNORMALIZED = "unnormalized"
    """``|K| / sqrt(Var_P(K))``. Not dimensionless; see
    :func:`compute_K_snr_normalized`."""

    NORMALIZED = "normalized"
    """``|K| / sqrt(sigma_e^2 * Var_P(K))`` — scale-invariant. The product default."""


class GateTier(Enum):
    RETUNE = "retune"
    AUTHORIZE = "authorize"


TIER_THRESHOLDS = {
    GateTier.RETUNE: RETUNE_MIN_K_SNR,
    GateTier.AUTHORIZE: AUTHORIZE_MIN_K_SNR,
}

PlantIDGateResult = tuple[bool, dict[str, Any]]


def compute_K_snr_from_terms(
    a1: float | None,
    b0: float | None,
    var_a1: float | None,
    var_b0: float | None,
    cov_a1_b0: float | None,
    *,
    valid: bool,
) -> float | None:
    """``|K_hat| / sigma(K_hat)`` via the full delta method, or None.

    Returns None when: the FOPDT estimate is not valid; point estimates or
    posterior covariance are unavailable; the covariance is degenerate
    (negative variance); the plant is near the unit root (``|1 - a1| < 1e-8``,
    where K is undefined in practice); or the expansion yields a non-positive
    variance from round-off.
    """
    if not valid:
        return None
    if a1 is None or b0 is None:
        return None
    if var_a1 is None or var_b0 is None or cov_a1_b0 is None:
        return None
    if var_a1 < 0.0 or var_b0 < 0.0:
        return None

    denom = 1.0 - a1
    if abs(denom) < 1e-8:
        return None

    d_b0 = 1.0 / denom
    d_a1 = b0 / (denom * denom)
    var_K = (
        (d_b0 * d_b0) * var_b0
        + (d_a1 * d_a1) * var_a1
        + 2.0 * d_b0 * d_a1 * cov_a1_b0
    )
    if var_K <= 0.0:
        return None

    sigma_K = math.sqrt(var_K)
    if sigma_K == 0.0:
        return None

    K_hat = b0 / denom
    return abs(K_hat) / sigma_K


def compute_K_snr(rls: RLSEstimator, fopdt: Mapping[str, Any]) -> float | None:
    """:func:`compute_K_snr_from_terms` bound to a live estimator + FOPDT snapshot."""
    theta = rls.theta
    var_a1, var_b0, cov = rls.covariance_terms
    return compute_K_snr_from_terms(
        a1=theta[0],
        b0=theta[1],
        var_a1=var_a1,
        var_b0=var_b0,
        cov_a1_b0=cov,
        valid=bool(fopdt.get("valid", False)),
    )


def compute_K_snr_normalized(
    rls: RLSEstimator, fopdt: Mapping[str, Any]
) -> float | None:
    """Scale-invariant plant-identification statistic. **Use this one.**

    :func:`compute_K_snr` is also exported, but it is not an SNR:

    ==========================  ================================  =====================
    sweep                        ``compute_K_snr``                 a true SNR would
    ==========================  ================================  =====================
    noise sigma up               **rises**                         fall
    PV unit scale x1000          exactly x1000                     be invariant
    samples N up                 saturates                         grow ~sqrt(N)
    ==========================  ================================  =====================

    The cause is upstream: ``RLSEstimator._P`` is the sigma-squared-free
    normalized inverse-information matrix, whereas standard RLS
    gives ``Cov(theta) = sigma_e^2 * P``. Without the ``sigma_e^2`` factor the units do
    not cancel, so "K_snr >= 3" is, as stated, a claim about the PV's unit choice:
    measure drift in nats rather than millinats and the same plant flips PASS/FAIL.

    The fix restores the missing factor using the estimator's own innovation variance::

        K_snr_normalized = |K_hat| / sqrt( sigma_e^2 * Var_P(K) )
                         = compute_K_snr(...) / sigma_e

    Check the three sweeps: ``sigma_e^2`` scales as ``c^2`` under a PV rescale while
    ``Var_P(K)`` is invariant and ``|K|`` scales as ``c``, so the ratio is invariant;
    it is also invariant under a knob rescale (``|K|`` and ``sqrt(Var_P(K))`` both scale
    as ``1/d``); it falls when noise rises; and it grows as ``sqrt(N)`` because
    ``Var_P(K)`` falls as ``1/N`` while ``sigma_e^2`` converges. It is, in short, the
    t-statistic on ``K_hat``.

    One residual caveat, stated because it is testable: exact invariance also requires
    the RLS prior ``initial_covariance * I`` to be diffuse relative to the accumulated
    information, since that prior is expressed in parameter units and does not rescale.
    With a diffuse prior the statistic is invariant to a PV rescale, and
    ``tests/plants/test_gate_tiers.py`` pins that (800 samples, ``initial_covariance=1e7``,
    within 1e-4 relative); with ``initial_covariance=1000`` over the same samples the
    invariance is only approximate.

    Returns None on every branch :func:`compute_K_snr` returns None on, plus when no
    innovation has been observed yet. Returns ``inf`` for a noiseless plant, which is
    the correct answer: a zero-residual model is perfectly identified.
    """
    base = compute_K_snr(rls, fopdt)
    if base is None:
        return None
    sigma2 = rls.residual_variance
    if sigma2 is None:
        return None
    if sigma2 <= 0.0:
        # Degenerate: no measured innovation variance. Zero base evidence must stay
        # zero (0/0 is evidence of nothing); only positive evidence may divide by
        # zero variance into "infinitely confident".
        return math.inf if base > 0.0 else 0.0
    return base / math.sqrt(sigma2)


def compute_tau_resolution(
    rls: RLSEstimator, fopdt: Mapping[str, Any]
) -> float | None:
    """How many standard errors of ``a1`` separate the identified pole from 1.

    ``tau = -h / ln(a1)`` is finite only for ``a1 < 1``, and a window that does not
    excite the plant drives the closed-loop estimate toward the unit root: in
    regulation ``y`` barely moves, ``y_t = y_{t-1}`` explains it, and ``a1 -> 1`` sends
    ``tau`` toward infinity while ``K = b0/(1-a1)`` can stay plausible.
    The K-SNR does not see this, because ``K`` is the well-determined ratio.

    The evidence that ``tau`` is identified is that ``1 - a1`` is resolved against
    the uncertainty of ``a1``. With the standard RLS posterior
    ``Cov(theta) = sigma_e^2 * P`` (the same normalisation as
    :func:`compute_K_snr_normalized`), ``se(a1) = sqrt(sigma_e^2 * P[0,0])`` and the
    statistic is ``(1 - a1) / se(a1)``. By the delta method
    ``sigma_tau / tau = se(a1) / (a1 * |ln a1|)``, which is ``se(a1) / (1 - a1)`` to
    first order near ``a1 = 1``, so requiring the statistic to reach ``k`` is
    requiring ``tau``'s relative uncertainty to be at most ``1/k``; ``k = 2``
    (:data:`MIN_TAU_T`) rejects the unit root at about two standard errors.
    This is the textbook rule of turning adaptation off when the regressor is not
    informative (Astrom & Wittenmark, *Adaptive Control*).

    Returns None for an invalid FOPDT estimate or when no innovation variance has
    been observed; ``inf`` for a noiseless, resolved estimate.
    """
    if not fopdt.get("valid", False):
        return None
    var_a1, _var_b0, _cov = rls.covariance_terms
    sigma2 = rls.residual_variance
    if var_a1 is None or var_a1 < 0.0 or sigma2 is None or sigma2 < 0.0:
        return None
    gap = 1.0 - float(rls.theta[0])
    se = math.sqrt(var_a1 * sigma2)
    if se == 0.0:
        return math.inf if gap > 0.0 else 0.0
    return gap / se


def compute_gate_statistic(
    rls: RLSEstimator,
    fopdt: Mapping[str, Any],
    statistic: GateStatistic = GateStatistic.NORMALIZED,
) -> float | None:
    if statistic is GateStatistic.UNNORMALIZED:
        return compute_K_snr(rls, fopdt)
    if statistic is GateStatistic.NORMALIZED:
        return compute_K_snr_normalized(rls, fopdt)
    raise ValueError(f"unknown gate statistic {statistic!r}")


def passes_plant_id_gate(
    rls: RLSEstimator,
    fopdt: Mapping[str, Any],
    *,
    pv_hi: float,
    pv_lo: float,
    u_max: float,
    tier: GateTier = GateTier.AUTHORIZE,
    statistic: GateStatistic = GateStatistic.NORMALIZED,
    min_k_snr: float | None = None,
    gain_clamps_active: bool = False,
    slew_limits_active: bool = False,
) -> PlantIDGateResult:
    """Run the gate's tests at a declared evidence tier. Returns ``(passed, diag)``.

    Two tiers, because the two things a plant model can authorize carry different
    consequences if the model is wrong:

    ``GateTier.AUTHORIZE`` (threshold 3.0)
        Required before a controller may run in **active** mode. A wrong model here
        means the product steers a run on a fiction, so the bar is the full one.

    ``GateTier.RETUNE`` (threshold 1.0)
        Permits a **gain update** on an already-running, already-bounded loop. A wrong
        model here is absorbed by machinery that is still in force — hence the two
        required arguments: SIMC gain clamps and output slew limits must both be
        active, or the tier is refused outright. This tier exists for what the
        AUTHORIZE bar cannot express: re-identifying a plant whose gain drifts during
        the run, where every individual estimate is provisional. The 1.0 threshold has
        not been validated by measurements with this control law.

    **Both tiers require ``tau`` identified**:
    :func:`compute_tau_resolution` >= :data:`MIN_TAU_T`. SIMC sets ``T_i = tau``, so
    gains computed on an unexcited window carry a guessed integral time; such a
    window is refused and the gains stay where they are. The requirement is on both
    tiers because AUTHORIZE must stay the stricter bar: required at RETUNE alone, it
    would let AUTHORIZE accept a window with ``tau`` unidentified that RETUNE refuses.
    ``tests/contract/test_preflight.py`` checks that AUTHORIZE authorizes strictly
    fewer retunes than RETUNE on the same run.

    ``pv_hi`` is the PV at ``u = u_max``, ``pv_lo`` the PV at ``u = 0``. Under the
    reverse-acting (K<0) convention the numeric relation is ``pv_lo > pv_hi``; the
    authority test uses the magnitude of the range, so calibration must be validated
    upstream (:meth:`actuator.core.setpoint.Setpoint.calibrated` refuses inverted
    endpoints).

    ``statistic`` defaults to the scale-invariant one. Pass
    ``GateStatistic.UNNORMALIZED`` for the unnormalized K statistic; the ``tau`` test
    applies under either statistic.
    """
    if not isinstance(tier, GateTier):
        raise TypeError(f"tier must be a GateTier, got {tier!r}")
    threshold = TIER_THRESHOLDS[tier] if min_k_snr is None else float(min_k_snr)

    pv_range = float(pv_hi) - float(pv_lo)
    diag: dict[str, Any] = {
        "K_snr": None,
        "K_hat": None,
        "authority": None,
        "pv_range": pv_range,
        "snr_passes": False,
        "authority_passes": False,
        "valid": False,
        "min_k_snr": threshold,
        "tier": tier.value,
        "statistic": statistic.value,
    }

    if tier is GateTier.RETUNE and not (gain_clamps_active and slew_limits_active):
        diag["reason"] = (
            "RETUNE tier requires both SIMC gain clamps and output slew limits to be "
            "active: it lowers the evidence bar only because a wrong model stays "
            "bounded. Got gain_clamps_active="
            f"{gain_clamps_active}, slew_limits_active={slew_limits_active}."
        )
        return False, diag

    if abs(pv_range) < 1e-8:
        diag["reason"] = "zero PV range in calibration — plant authority undefined"
        return False, diag

    tau_t = compute_tau_resolution(rls, fopdt)
    diag["tau_t"] = tau_t
    diag["min_tau_t"] = MIN_TAU_T
    diag["tau_passes"] = tau_t is not None and tau_t >= MIN_TAU_T

    K_snr = compute_gate_statistic(rls, fopdt, statistic)
    diag["K_snr"] = K_snr
    K_hat = float(fopdt.get("K", 0.0))
    diag["K_hat"] = K_hat
    diag["valid"] = bool(fopdt.get("valid", False))

    if K_snr is None:
        diag["reason"] = "K_snr unavailable — an uncharacterized plant is not trusted"
        return False, diag

    diag["snr_passes"] = K_snr >= threshold

    authority = abs(K_hat) * float(u_max)
    diag["authority"] = authority
    diag["authority_passes"] = authority >= 0.5 * abs(pv_range)

    passed = bool(diag["snr_passes"] and diag["authority_passes"])
    if not diag["tau_passes"]:
        unresolved = (
            "tau unavailable"
            if tau_t is None
            # Truncated, so a statistic below the requirement never prints equal to it.
            else f"1 - a1 is {math.floor(tau_t * 100) / 100:.2f} standard errors of a1"
        )
        diag["reason"] = (
            ("" if passed else f"below the {tier.value.upper()} evidence tier; ")
            + f"tau not identified ({unresolved}; {MIN_TAU_T:g} required): the "
            f"window did not excite the plant's dynamics, so SIMC's T_i = tau would "
            f"be a guess. The gains stay as they are; to retune, give the tuner an "
            f"excited window by declaring a PRBS exciter window on this knob"
        )
        return False, diag
    return passed, diag
