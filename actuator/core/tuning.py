"""SIMC gain synthesis from an identified FOPDT model.

PI only — no derivative term is synthesised (a first-order identification
cannot place a D term honestly).

SIMC (Skogestad, *J. Process Control* 13(4), 2003)::

    tau_c = tau_c_multiplier * max(tau, theta)
    K_c   = tau / (K * (tau_c + theta))
    T_i   = min(tau, 4 * (tau_c + theta))
    k_p   = K_c
    k_i   = K_c / T_i

``tau``, ``theta`` and ``T_i`` are in the identification's time unit, so ``k_i``
is per unit time. The PI law (``pi.py``) adds ``k_i*e`` once per tick, so
:class:`~actuator.core.graph.TunerStage` installs ``k_i * h`` with ``h`` the
sampling period (Astrom & Hagglund 2006, Table 13.1: ``K*h/T_i``); at the shipped
``h = 1`` the numbers are these.

Stdlib only.
"""

from __future__ import annotations

__all__ = ["SIMCTuner"]


class SIMCTuner:
    """Compute PI gains from FOPDT parameters, with clamps."""

    def __init__(
        self,
        tau_c_multiplier: float = 2.0,
        k_p_min: float = 0.01,
        k_p_max: float = 5.0,
        k_i_min: float = 0.001,
        k_i_max: float = 2.0,
    ) -> None:
        if tau_c_multiplier <= 0:
            raise ValueError(f"tau_c_multiplier must be positive, got {tau_c_multiplier}")
        if k_p_min < 0 or k_p_max < 0 or k_p_min > k_p_max:
            raise ValueError(f"Invalid k_p bounds: [{k_p_min}, {k_p_max}]")
        if k_i_min < 0 or k_i_max < 0 or k_i_min > k_i_max:
            raise ValueError(f"Invalid k_i bounds: [{k_i_min}, {k_i_max}]")

        self.tau_c_multiplier = tau_c_multiplier
        self.k_p_min = k_p_min
        self.k_p_max = k_p_max
        self.k_i_min = k_i_min
        self.k_i_max = k_i_max

    def compute_gains(self, K: float, tau: float, theta: float) -> dict[str, float]:
        """SIMC PI gains for an FOPDT plant.

        For reverse-acting plants (K < 0) ``abs(K)`` is used: the controller's
        ``error = measurement - setpoint`` convention already supplies the
        compensating sign flip (Seborg et al., Ch. 12). ``K == 0`` and a
        degenerate denominator both return conservative defaults flagged
        ``was_clamped``.
        """
        if K == 0:
            return {
                "k_p": 0.5,
                "k_i": 0.15,
                "tau_c": 0.0,
                "K_c": 0.0,
                "T_i": 0.0,
                "was_clamped": True,
            }

        K = abs(K)

        if tau <= 0:
            tau = 1.0
        if theta <= 0:
            theta = 1.0

        tau_c = self.tau_c_multiplier * max(tau, theta)

        denom = K * (tau_c + theta)
        if abs(denom) < 1e-15:
            return {
                "k_p": 0.5,
                "k_i": 0.15,
                "tau_c": tau_c,
                "K_c": 0.0,
                "T_i": 0.0,
                "was_clamped": True,
            }
        K_c = tau / denom

        T_i = min(tau, 4.0 * (tau_c + theta))

        k_p_raw = K_c
        if abs(T_i) < 1e-15:
            k_i_raw = self.k_i_max
        else:
            k_i_raw = K_c / T_i

        was_clamped = False

        k_p = k_p_raw
        if k_p < self.k_p_min:
            k_p = self.k_p_min
            was_clamped = True
        elif k_p > self.k_p_max:
            k_p = self.k_p_max
            was_clamped = True

        k_i = k_i_raw
        if k_i < self.k_i_min:
            k_i = self.k_i_min
            was_clamped = True
        elif k_i > self.k_i_max:
            k_i = self.k_i_max
            was_clamped = True

        return {
            "k_p": k_p,
            "k_i": k_i,
            "tau_c": tau_c,
            "K_c": K_c,
            "T_i": T_i,
            "was_clamped": was_clamped,
        }
