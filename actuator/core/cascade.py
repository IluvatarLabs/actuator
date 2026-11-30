"""CascadeNode — outer setpoint governor for an inner PI loop.

The outer loop adjusts the *inner* loop's setpoint from a slower downstream
measurement.

Its gain is proportional only (the inner PI already integrates, so a second
integrator would make a Type-2 loop), but the arithmetic is not P-only: every
``update_interval`` ticks it adds a clipped proportional step to an accumulated
adjustment, so the inner setpoint moves by the running sum of those steps —
integral action on the setpoint, rate-limited by ``max_adjustment`` and clamped
to the inner-setpoint band. What that does to the combined loop has not been
analysed; the question stays open.

Sign convention::

    error      = outer_setpoint - outer_measurement
    step       = clip(-(k_p_outer * error), +-max_adjustment)
    adjustment = adjustment + step

so a degrading outer measurement (error > 0) *lowers* the inner setpoint, which
makes the inner PI push harder.

The inner node does its own bumpless transfer
(:meth:`actuator.core.pi.PINode.retarget`): under the velocity-form law the
transfer is ``error_{t-1} <- error_t``, so nothing outside the controller edits
its private state when the cascade moves the target.

Stdlib only.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from actuator.core.config import strict_kwargs
from actuator.core.setpoint import (
    ResolvedSetpoint,
    Setpoint,
    SetpointAlreadyResolvedError,
    coerce_resolved,
)

logger = logging.getLogger(__name__)

__all__ = ["CascadeConfig", "CascadeNode", "CascadeResult"]


@strict_kwargs
@dataclass
class CascadeConfig:
    """Configuration for :class:`CascadeNode`."""

    enabled: bool = False
    """Master switch. When False, update() never computes an adjustment."""

    outer_setpoint_beta: float = 0.95
    """``setpoint = beta * mean(warm measurements)``; allows a tolerated
    degradation band before the outer loop intervenes."""

    k_p_outer: float = 0.1
    """Outer proportional gain."""

    inner_setpoint_min: float = 0.005
    """Floor for the effective inner setpoint. Prevents zero-setpoint collapse,
    which would leave the inner PI without a reference and saturate its output."""

    inner_setpoint_max_multiplier: float = 2.0
    """Ceiling = multiplier * base. Prevents the outer loop from pushing the
    inner setpoint so high that the inner PI disengages."""

    max_adjustment: float = 0.003
    """Per-update slew limit on the adjustment."""

    update_interval: int = 60
    """The outer loop acts every N ticks (cascade rule of thumb: outer period
    >= 5x inner period)."""

    warmup_measurements: int = 3
    """Minimum ticks before the outer loop may act."""

    def __post_init__(self) -> None:
        if not (0.0 < self.outer_setpoint_beta <= 1.0):
            raise ValueError(
                f"outer_setpoint_beta must be in (0, 1], got {self.outer_setpoint_beta}"
            )
        if self.update_interval < 1:
            raise ValueError(f"update_interval must be >= 1, got {self.update_interval}")
        if self.warmup_measurements < 0:
            raise ValueError(
                f"warmup_measurements must be >= 0, got {self.warmup_measurements}"
            )
        if self.max_adjustment < 0:
            raise ValueError(f"max_adjustment must be >= 0, got {self.max_adjustment}")


@dataclass
class CascadeResult:
    """Result of one cascade tick."""

    inner_setpoint_adjustment: float
    outer_error: float
    p_term: float
    was_active: bool
    outer_measurement: float
    outer_setpoint: float


class CascadeNode:
    """Accumulating setpoint governor for the inner loop (see the module docstring)."""

    id_default = "cascade"
    version = "1.0"

    def __init__(
        self,
        config: CascadeConfig,
        inner_setpoint_base: float | Setpoint | ResolvedSetpoint,
        *,
        outer_setpoint: Setpoint | ResolvedSetpoint | None = None,
        node_id: str | None = None,
    ) -> None:
        # The config is copied, never aliased: a recipe loader that builds two nodes from
        # one template must not have a calibration on one silently move the other.
        self.config = dataclasses.replace(config)
        if isinstance(inner_setpoint_base, (Setpoint, ResolvedSetpoint)):
            self.inner_setpoint_base = float(coerce_resolved(inner_setpoint_base).display)
        else:
            self.inner_setpoint_base = float(inner_setpoint_base)
        self._outer_setpoint: ResolvedSetpoint | None = (
            coerce_resolved(outer_setpoint) if outer_setpoint is not None else None
        )
        self._accumulated_adjustment: float = 0.0
        self._counter: int = 0
        self.node_id = node_id or self.id_default

    # -- setpoint (resolve-once) --------------------------------------------

    @property
    def outer_setpoint(self) -> ResolvedSetpoint | None:
        """The frozen outer target, or None before calibration.

        Read-only on purpose. As a public config field that `calibrate_from_warm()`
        overwrote on every call, it would let a host re-running WARM after a rollback
        silently retarget the outer loop with no refusal, no provenance and no audit
        event.
        """
        return self._outer_setpoint

    @property
    def outer_setpoint_value(self) -> float:
        """The numeric target, or the sentinel 0.0 before calibration."""
        return 0.0 if self._outer_setpoint is None else float(self._outer_setpoint.display)

    def calibrate_from_warm(self, measurements: Sequence[float]) -> ResolvedSetpoint:
        """Resolve the outer setpoint, exactly once, from WARM measurements.

        `setpoint = beta * mean(finite measurements)` is precisely
        `Setpoint.relative(beta).resolve(reference=mean_warm)`, so it is expressed
        that way and inherits resolve-once for free. Non-finite samples are filtered,
        an empty or all-NaN input is an error, and the product is `beta * mean` in that
        order.

        Raises:
            SetpointAlreadyResolvedError: on a second calibration. Use
                :meth:`retarget_outer` for a deliberate, audited move.
        """
        if self._outer_setpoint is not None:
            raise SetpointAlreadyResolvedError(
                f"cascade {self.node_id!r} outer setpoint was already resolved to "
                f"{self.outer_setpoint_value!r}. Re-running WARM must not silently "
                f"retarget the outer loop; call retarget_outer() to move it deliberately."
            )
        if not measurements:
            raise ValueError(
                "calibrate_from_warm() requires at least one measurement, got an empty sequence."
            )
        valid = [m for m in measurements if math.isfinite(m)]
        if not valid:
            raise ValueError("calibrate_from_warm(): all measurements are NaN/Inf")
        mean_value = sum(valid) / len(valid)
        resolved = Setpoint.relative(self.config.outer_setpoint_beta).resolve(
            reference=mean_value
        )
        self._outer_setpoint = resolved
        logger.info(
            "Cascade calibrated: mean_warm=%.6f, beta=%.3f, outer_setpoint=%.6f",
            mean_value,
            self.config.outer_setpoint_beta,
            resolved.display,
        )
        return resolved

    def retarget_outer(
        self, setpoint: Setpoint | ResolvedSetpoint
    ) -> dict[str, object]:
        """Deliberately move the outer target. Returns an audit record.

        The sanctioned alternative to re-calibration: a caller must construct a new
        Setpoint and hand it over, so the move is explicit, provenanced and loggable.
        """
        old = self.outer_setpoint_value if self._outer_setpoint is not None else None
        self._outer_setpoint = coerce_resolved(setpoint)
        record = {
            "node": self.node_id,
            "old": old,
            "new": self.outer_setpoint_value,
            "provenance": dict(self._outer_setpoint.provenance),
        }
        logger.info("Cascade %s retargeted: %r -> %r", self.node_id, old, record["new"])
        return record

    @property
    def calibrated(self) -> bool:
        return self._outer_setpoint is not None

    # -- one tick -----------------------------------------------------------

    def update(self, outer_measurement: float) -> CascadeResult:
        """One outer-loop tick. Call once per inner evaluation."""
        # NaN guard: never corrupt the accumulator.
        if not math.isfinite(outer_measurement):
            logger.warning(
                "CascadeNode.update(): non-finite outer_measurement=%r, returning cached state.",
                outer_measurement,
            )
            return CascadeResult(
                inner_setpoint_adjustment=self._accumulated_adjustment,
                outer_error=float("nan"),
                p_term=0.0,
                was_active=False,
                outer_measurement=outer_measurement,
                outer_setpoint=self.outer_setpoint_value,
            )

        self._counter += 1

        should_activate = (
            self.config.enabled
            and self.calibrated
            and self._counter >= self.config.warmup_measurements
            and self._counter % self.config.update_interval == 0
        )

        if not should_activate:
            return CascadeResult(
                inner_setpoint_adjustment=self._accumulated_adjustment,
                outer_error=self.outer_setpoint_value - outer_measurement,
                p_term=0.0,
                was_active=False,
                outer_measurement=outer_measurement,
                outer_setpoint=self.outer_setpoint_value,
            )

        error = self.outer_setpoint_value - outer_measurement
        p_term = -(self.config.k_p_outer * error)

        clamped_delta = max(-self.config.max_adjustment, min(self.config.max_adjustment, p_term))

        self._accumulated_adjustment += clamped_delta

        inner_max = self.config.inner_setpoint_max_multiplier * self.inner_setpoint_base
        effective = self.inner_setpoint_base + self._accumulated_adjustment

        if effective < self.config.inner_setpoint_min:
            self._accumulated_adjustment = (
                self.config.inner_setpoint_min - self.inner_setpoint_base
            )
        elif effective > inner_max:
            self._accumulated_adjustment = inner_max - self.inner_setpoint_base

        return CascadeResult(
            inner_setpoint_adjustment=self._accumulated_adjustment,
            outer_error=error,
            p_term=p_term,
            was_active=True,
            outer_measurement=outer_measurement,
            outer_setpoint=self.outer_setpoint_value,
        )

    # -- output -------------------------------------------------------------

    def effective_inner_setpoint(self) -> float:
        """``base + accumulated_adjustment``, always within the clamp band."""
        return self.inner_setpoint_base + self._accumulated_adjustment

    def to_setpoint(self) -> ResolvedSetpoint:
        """The outer loop's output as a setpoint edge for the inner node.

        The graph carries a typed setpoint edge and the inner node does its own
        bumpless transfer, so the host neither ferries this float nor edits the inner
        node's integral.
        """
        return ResolvedSetpoint(
            kind="absolute",
            value=self.effective_inner_setpoint(),
            provenance={
                "source": self.node_id,
                "base": self.inner_setpoint_base,
                "adjustment": self._accumulated_adjustment,
            },
        )

    def reset(self) -> None:
        self._counter = 0
        self._accumulated_adjustment = 0.0

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "accumulated_adjustment": self._accumulated_adjustment,
            "counter": self._counter,
            "calibrated": self.calibrated,
            "outer_setpoint": self.outer_setpoint_value,
            "outer_setpoint_resolved": (
                None if self._outer_setpoint is None else self._outer_setpoint.as_dict()
            ),
            "inner_setpoint_base": self.inner_setpoint_base,
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        # Restoring a checkpoint is not a re-resolution: it reinstates the resolution the
        # run already made, so it bypasses the resolve-once guard by construction.
        self._accumulated_adjustment = d["accumulated_adjustment"]
        self._counter = d["counter"]
        self.inner_setpoint_base = d["inner_setpoint_base"]
        resolved = d.get("outer_setpoint_resolved")
        if resolved is not None:
            self._outer_setpoint = ResolvedSetpoint.from_dict(resolved)
        elif d.get("calibrated"):
            self._outer_setpoint = ResolvedSetpoint(
                kind="absolute",
                value=float(d["outer_setpoint"]),
                provenance={"restored_from_checkpoint": True},
            )
        else:
            self._outer_setpoint = None
