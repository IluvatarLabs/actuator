"""Plant identification: RLS with forgetting + FOPDT extraction.

Plant model (discrete first-order)::

    y(t) = a1 * y(t-1) + b0 * u(t-1) + e(t)

in the signals' deviations from an operating point ``(y0, u0)`` when one is measured: a fit of
deviations relates the signals' changes, so a reading's level at the idle knob is not left for
``a1`` to absorb (MathWorks' System Identification Toolbox, "Handling Offsets and Trends in Data",
"When to Detrend Data"). ``K`` and ``tau`` are the same in deviation variables.

References: Astrom & Wittenmark, *Adaptive Control* (2nd ed.), Ch. 3.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Sequence
from dataclasses import dataclass

__all__ = [
    "FOPDT_KEYS",
    "PlantTransition",
    "PredictionBacktest",
    "RLSEstimator",
    "RLSInitialization",
    "replay_backtest",
]

FOPDT_KEYS = ("K", "tau", "theta", "valid")


def _finite(name: str, value: float) -> float:
    value = float(value)
    if not math.isfinite(value):
        raise ValueError(f"{name} must be finite, got {value!r}")
    return value


@dataclass(frozen=True)
class PlantTransition:
    """One recorded ``(measurement, action, next-measurement)`` transition."""

    step: int
    y_prev: float
    u_prev: float
    y_next: float

    def __post_init__(self) -> None:
        if isinstance(self.step, bool) or self.step < 0:
            raise ValueError(f"step must be a non-negative integer, got {self.step!r}")
        for name in ("y_prev", "u_prev", "y_next"):
            _finite(name, getattr(self, name))


@dataclass(frozen=True)
class PredictionBacktest:
    """Replay verdict for one fixed ``y'=a1*y+b0*u`` plant model, around its operating point."""

    certified: bool
    checked: int
    tolerance: float
    max_abs_error: float
    first_breach_step: int | None
    errors: tuple[float, ...]

    def as_dict(self) -> dict[str, object]:
        return {
            "certified": self.certified,
            "checked": self.checked,
            "tolerance": self.tolerance,
            "max_abs_error": self.max_abs_error,
            "first_breach_step": self.first_breach_step,
            "errors": list(self.errors),
        }


def replay_backtest(
    *,
    a1: float,
    b0: float,
    transitions: Sequence[PlantTransition],
    tolerance: float,
    operating_point: tuple[float, float] = (0.0, 0.0),
) -> PredictionBacktest:
    """Replay every recorded transition; one breach voids certification.

    The transitions are the raw readings and knob values; ``operating_point`` ``(y0, u0)`` is
    the one the model was fitted around, so each prediction is made in the same deviations."""
    a1 = _finite("a1", a1)
    b0 = _finite("b0", b0)
    y0 = _finite("operating_point[0]", operating_point[0])
    u0 = _finite("operating_point[1]", operating_point[1])
    tolerance = _finite("tolerance", tolerance)
    if tolerance < 0.0:
        raise ValueError(f"tolerance must be >= 0, got {tolerance}")
    frozen = tuple(transitions)
    if not frozen:
        raise ValueError("a plant-model backtest needs at least one recorded transition")
    if any(not isinstance(item, PlantTransition) for item in frozen):
        raise TypeError("every backtest item must be PlantTransition")
    errors = tuple(
        abs((item.y_next - y0) - (a1 * (item.y_prev - y0) + b0 * (item.u_prev - u0)))
        for item in frozen
    )
    first = next(
        (item.step for item, error in zip(frozen, errors) if error > tolerance),
        None,
    )
    return PredictionBacktest(
        certified=first is None,
        checked=len(frozen),
        tolerance=tolerance,
        max_abs_error=max(errors),
        first_breach_step=first,
        errors=errors,
    )


@dataclass(frozen=True)
class RLSInitialization:
    """An explicit plant-response prior; never inferred from a scale law."""

    a1: float
    b0: float
    covariance: tuple[float, float, float, float]
    source: str

    def __post_init__(self) -> None:
        a1 = _finite("a1", self.a1)
        _finite("b0", self.b0)
        if not 0.0 <= a1 < 1.0:
            raise ValueError(f"a stable first-order prior needs 0 <= a1 < 1, got {a1}")
        if len(self.covariance) != 4:
            raise ValueError("covariance must be flat [p00, p01, p10, p11]")
        p00, p01, p10, p11 = (
            _finite(f"covariance[{index}]", value)
            for index, value in enumerate(self.covariance)
        )
        if p00 <= 0.0 or p11 <= 0.0:
            raise ValueError("covariance diagonal terms must be positive")
        if p01 != p10:
            raise ValueError("covariance must be symmetric (p01 == p10)")
        if p00 * p11 - p01 * p10 <= 0.0:
            raise ValueError("covariance must be positive definite")
        if not self.source.strip():
            raise ValueError("an RLS initialization must name its source")

    def apply(self, estimator: RLSEstimator) -> None:
        estimator.initialize(
            a1=self.a1,
            b0=self.b0,
            covariance=self.covariance,
            source=self.source,
        )


class RLSEstimator:
    """Recursive least squares for ``theta = [a1, b0]`` with exponential forgetting.

    ``lambda_f`` in (0, 1] sets the effective memory window ~``1/(1 - lambda_f)``
    samples (0.97 => ~33). ``cov_reset_threshold`` guards a non-stationary plant
    from covariance blow-up.
    """

    def __init__(
        self,
        forgetting_factor: float = 0.97,
        initial_covariance: float = 1000.0,
        cov_reset_threshold: float = 1e4,
        residual_forgetting: float = 0.99,
    ) -> None:
        if not (0.0 < forgetting_factor <= 1.0):
            raise ValueError(f"forgetting_factor must be in (0, 1], got {forgetting_factor}")
        if initial_covariance <= 0:
            raise ValueError(f"initial_covariance must be positive, got {initial_covariance}")
        if cov_reset_threshold <= 0:
            raise ValueError(f"cov_reset_threshold must be positive, got {cov_reset_threshold}")

        if not (0.0 < residual_forgetting <= 1.0):
            raise ValueError(
                f"residual_forgetting must be in (0, 1], got {residual_forgetting}"
            )

        self.forgetting_factor = forgetting_factor
        self.initial_covariance = initial_covariance
        self.cov_reset_threshold = cov_reset_threshold
        self.residual_forgetting = residual_forgetting

        self._theta: list[float] = [0.0, 0.0]
        # P as flat [p00, p01, p10, p11].
        self._P: list[float] = [initial_covariance, 0.0, 0.0, initial_covariance]
        self._n_updates: int = 0
        self._initialization_source: str | None = None

        # --- innovation-variance tracking -----------------------------------
        # ``_P`` is the sigma^2-free normalized inverse-information matrix, so
        # |K|/sqrt(P-terms) is NOT dimensionless (it rises with noise, scales with PV
        # units, saturates in N). Standard RLS has Cov(theta) = sigma^2 * P.
        # We track sigma^2 here so gates.py can form a genuinely scale-invariant
        # statistic, WITHOUT touching the theta/P recursion.
        self._residual_var: float = 0.0
        self._residual_weight: float = 0.0

    def initialize(
        self,
        *,
        a1: float,
        b0: float,
        covariance: Sequence[float],
        source: str,
    ) -> None:
        """Install an explicit plant prior before the first observed transition.

        The ordinary constructor gives the zero-mean diffuse
        prior.  This method is additive and refuses to rewrite evidence already
        learned by the estimator.
        """
        if self._n_updates:
            raise ValueError("an RLS prior may be applied only before its first update")
        prior = RLSInitialization(
            a1=a1,
            b0=b0,
            covariance=tuple(float(value) for value in covariance),  # type: ignore[arg-type]
            source=source,
        )
        self._theta = [prior.a1, prior.b0]
        self._P = list(prior.covariance)
        self._initialization_source = prior.source

    # -- one update ---------------------------------------------------------

    def update(self, y_new: float, y_prev: float, u_prev: float) -> dict[str, float]:
        """One RLS step. Returns ``{a1, b0, residual, cov_trace, was_reset}``."""
        a1, b0 = self._theta
        p00, p01, p10, p11 = self._P
        lf = self.forgetting_factor

        phi0 = y_prev
        phi1 = u_prev

        y_pred = a1 * phi0 + b0 * phi1
        epsilon = y_new - y_pred

        Pphi0 = p00 * phi0 + p01 * phi1
        Pphi1 = p10 * phi0 + p11 * phi1

        phiPphi = phi0 * Pphi0 + phi1 * Pphi1

        denom = lf + phiPphi

        was_reset = False
        if abs(denom) < 1e-15:
            self._track_residual(epsilon)
            # P collapsed; restore the prior rather than divide by ~0.
            self._P = [self.initial_covariance, 0.0, 0.0, self.initial_covariance]
            was_reset = True
            self._n_updates += 1
            return {
                "a1": self._theta[0],
                "b0": self._theta[1],
                "residual": epsilon,
                "cov_trace": 2.0 * self.initial_covariance,
                "was_reset": True,
            }

        k0 = Pphi0 / denom
        k1 = Pphi1 / denom

        self._theta[0] = a1 + k0 * epsilon
        self._theta[1] = b0 + k1 * epsilon

        inv_lf = 1.0 / lf
        kPphi00 = k0 * Pphi0
        kPphi01 = k0 * Pphi1
        kPphi10 = k1 * Pphi0
        kPphi11 = k1 * Pphi1

        new_p00 = inv_lf * (p00 - kPphi00)
        new_p01 = inv_lf * (p01 - kPphi01)
        new_p10 = inv_lf * (p10 - kPphi10)
        new_p11 = inv_lf * (p11 - kPphi11)

        # Numerical drift breaks symmetry; re-impose it.
        avg_off = 0.5 * (new_p01 + new_p10)
        new_p01 = avg_off
        new_p10 = avg_off

        self._P = [new_p00, new_p01, new_p10, new_p11]

        cov_trace = new_p00 + new_p11
        if cov_trace > self.cov_reset_threshold:
            self._P = [self.initial_covariance, 0.0, 0.0, self.initial_covariance]
            was_reset = True
            cov_trace = 2.0 * self.initial_covariance

        self._n_updates += 1
        self._track_residual(epsilon)

        return {
            "a1": self._theta[0],
            "b0": self._theta[1],
            "residual": epsilon,
            "cov_trace": cov_trace,
            "was_reset": was_reset,
        }

    def _track_residual(self, epsilon: float) -> None:
        """Exponentially-weighted innovation variance, bias-corrected.

        Runs after the theta/P recursion and touches none of its state.
        """
        if not math.isfinite(epsilon):
            return
        lf = self.residual_forgetting
        self._residual_var = lf * self._residual_var + (1.0 - lf) * (epsilon * epsilon)
        self._residual_weight = lf * self._residual_weight + (1.0 - lf)

    # -- FOPDT extraction ---------------------------------------------------

    def get_fopdt_params(self, sampling_period: float) -> dict[str, object]:
        """Convert the discrete estimate to continuous FOPDT ``K, tau, theta``.

        ``K = b0 / (1 - a1)``; ``tau = -T_s / ln(|a1|)`` clamped to
        ``[T_s, 1e4]``; ``theta = 1 * T_s`` (one sample of dead time).
        ``valid`` is False for ``|a1| >= 1`` (unstable), ``a1 <= 0``
        (oscillatory discrete dynamics with no first-order continuous
        equivalent for a non-negative PV) or ``|1 - a1| < 1e-6`` (infinite gain).
        """
        if sampling_period <= 0:
            raise ValueError(f"sampling_period must be positive, got {sampling_period}")

        a1 = self._theta[0]
        b0 = self._theta[1]

        valid = True

        if abs(a1) >= 1.0:
            valid = False

        if a1 <= 0:
            valid = False

        denom = 1.0 - a1
        if abs(denom) < 1e-6:
            valid = False
            K = 0.0
        else:
            K = b0 / denom

        abs_a1 = abs(a1)
        if abs_a1 < 1e-6:
            tau = sampling_period
        elif abs_a1 >= 1.0:
            tau = 1e4
        else:
            tau = -sampling_period / math.log(abs_a1)

        tau = max(sampling_period, min(1e4, tau))

        theta_d = 1.0 * sampling_period

        return {"K": K, "tau": tau, "theta": theta_d, "valid": valid}

    # -- accessors ----------------------------------------------------------

    @property
    def n_updates(self) -> int:
        return self._n_updates

    @property
    def theta(self) -> list[float]:
        """Current parameter estimates ``[a1, b0]``."""
        return list(self._theta)

    @property
    def residual_variance(self) -> float | None:
        """Bias-corrected EW estimate of the innovation variance, or None.

        This is the ``sigma^2`` that the normalized covariance ``P`` leaves out. Units: PV
        squared.
        """
        if self._residual_weight <= 0.0:
            return None
        return self._residual_var / self._residual_weight

    @property
    def covariance(self) -> list[float]:
        """Posterior covariance as flat ``[p00, p01, p10, p11]``.

        Public because the plant-ID gate needs ``Var(a1)``, ``Var(b0)`` and
        ``Cov(a1, b0)``.
        """
        return list(self._P)

    @property
    def initialization_source(self) -> str | None:
        return self._initialization_source

    @property
    def covariance_terms(self) -> tuple[float | None, float | None, float | None]:
        """``(Var(a1), Var(b0), Cov(a1, b0))`` = ``(P[0,0], P[1,1], P[0,1])``.

        Returns ``(None, None, None)`` for a malformed covariance rather than raising:
        the gate then fails CLOSED (``compute_K_snr`` returns None on a None term)
        instead of the caller seeing an IndexError. Unreachable with a real estimator;
        reachable with a mock estimator.
        """
        p = self._P
        if not isinstance(p, (list, tuple)) or len(p) < 4:
            return (None, None, None)
        try:
            return (float(p[0]), float(p[3]), float(p[1]))
        except (TypeError, ValueError):
            return (None, None, None)

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict:
        return {
            "forgetting_factor": self.forgetting_factor,
            "initial_covariance": self.initial_covariance,
            "cov_reset_threshold": self.cov_reset_threshold,
            "theta": list(self._theta),
            "P": list(self._P),
            "n_updates": self._n_updates,
            "residual_forgetting": self.residual_forgetting,
            "residual_var": self._residual_var,
            "residual_weight": self._residual_weight,
            "initialization_source": self._initialization_source,
        }

    def load_state_dict(self, state: dict) -> None:
        self.forgetting_factor = state["forgetting_factor"]
        self.initial_covariance = state["initial_covariance"]
        self.cov_reset_threshold = state["cov_reset_threshold"]
        self._theta = list(state["theta"])
        self._P = list(state["P"])
        self._n_updates = state["n_updates"]
        self.residual_forgetting = state.get("residual_forgetting", self.residual_forgetting)
        self._residual_var = state.get("residual_var", 0.0)
        self._residual_weight = state.get("residual_weight", 0.0)
        self._initialization_source = state.get("initialization_source")
