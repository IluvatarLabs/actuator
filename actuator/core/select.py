"""OverrideSelector — N-way max/min select with hysteresis.

Industrial override / selective control: one actuator, several objectives; the
tighter constraint wins at every instant, and a hysteresis band prevents
chattering at the switchover boundary (Shinskey 1970; Seborg et al. Ch. 16).

It has max-select with hysteresis, NaN guards and delegated child state.

**No tracking back-calculation.** The children run the velocity-form PI, whose
integrator is the knob itself: every child is stepped from the same applied
output each tick, so a deselected child cannot wind up and there is nothing to
back-calculate.

Deliberately:

1. **N children, ``mode: max|min``**, not a hard-wired (drift, entropy) pair.
2. **The selector never computes a child's error** or reaches into a child's
   state: that would bake a PI-form assumption into the selector, and under the
   velocity law there is no integral state to reach into.
3. **The entropy-floor headroom convention lives on the child.** Rather than the
   selector computing ``entropy_floor - entropy`` and feeding it to a child whose
   target is 0, the same arithmetic is ``PIConfig(action="reverse")`` plus
   ``Setpoint.relative(alpha=entropy_floor_beta)`` resolved against the warm
   entropy: ``error = floor - entropy``.

Stdlib only.
"""

from __future__ import annotations

import dataclasses
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.core.config import strict_kwargs
from actuator.core.pi import PINode, ResetScope

logger = logging.getLogger(__name__)

__all__ = ["OverrideResult", "OverrideSelectConfig", "OverrideSelector"]


@strict_kwargs
@dataclass
class OverrideSelectConfig:
    """Configuration for :class:`OverrideSelector`."""

    enabled: bool = False
    """Master switch. When False, update() passes the current output through."""

    mode: str = "max"
    """``max`` (tighter = higher output) or ``min`` (tighter = lower output)."""

    hysteresis_band: float = 0.05
    """Absolute output units. A challenger must beat the incumbent by at least
    this much before switchover. Prevents chattering."""

    def __post_init__(self) -> None:
        if self.mode not in ("max", "min"):
            raise ValueError(f"mode must be 'max' or 'min', got {self.mode!r}")
        if self.hysteresis_band < 0:
            raise ValueError(f"hysteresis_band must be >= 0, got {self.hysteresis_band}")


@dataclass
class OverrideResult:
    """Result of one selector tick."""

    output_selected: float
    active_child: str
    child_outputs: dict[str, float] = field(default_factory=dict)
    child_decisions: dict[str, dict] = field(default_factory=dict)
    switched: bool = False


class OverrideSelector:
    """Max/min selector over N child controller nodes."""

    id_default = "selector"
    version = "2.0"
    """The state-format version, which includes the children's velocity-law state."""

    def __init__(
        self,
        config: OverrideSelectConfig,
        children: Mapping[str, PINode],
        *,
        node_id: str | None = None,
    ) -> None:
        if not children:
            raise ValueError("OverrideSelector requires at least one child")
        self.config = dataclasses.replace(config)
        self.children: dict[str, PINode] = dict(children)
        self._order: tuple[str, ...] = tuple(self.children)
        self._active: str = self._order[0]
        # Constructed calibrated: every child already carries a resolved setpoint, and
        # setpoint.py refuses an unresolved relative one, so the pre-calibration case
        # is structurally impossible at construction. reset() re-opens it.
        self._calibrated: bool = True
        self.node_id = node_id or self.id_default

    # -- introspection ------------------------------------------------------

    @property
    def active_child(self) -> str:
        return self._active

    @property
    def child_names(self) -> tuple[str, ...]:
        return self._order

    @property
    def calibrated(self) -> bool:
        return self._calibrated

    # -- one tick -----------------------------------------------------------

    def update(
        self,
        measurements: Mapping[str, float],
        output_current: float,
    ) -> OverrideResult:
        """Evaluate every child on ``output_current`` and select one.

        Every child is stepped from the *same* base output, ``output_current``,
        not the previously-selected value.
        """
        missing = [n for n in self._order if n not in measurements]
        if missing:
            raise KeyError(f"selector missing measurement(s) for child(ren) {missing}")

        # NaN guard: do not corrupt any child's state.
        bad = [n for n in self._order if not math.isfinite(float(measurements[n]))]
        if bad:
            logger.warning(
                "OverrideSelector.update(): non-finite measurement(s) for %s; "
                "returning output_current unchanged.",
                bad,
            )
            return OverrideResult(
                output_selected=output_current,
                active_child=self._active,
                child_outputs={n: output_current for n in self._order},
                child_decisions={n: {"nan_detected": True} for n in self._order},
            )

        if not self.config.enabled or not self._calibrated:
            # Both flags gate here, and the primary child is reported rather than the
            # live one: after reset() the knob passes through until the host
            # re-calibrates. Gating on ``enabled`` alone would let a de-calibrated
            # selector step its children and move the knob.
            return OverrideResult(
                output_selected=output_current,
                active_child=self._order[0],
                child_outputs={n: output_current for n in self._order},
                child_decisions={n: {} for n in self._order},
            )

        outputs: dict[str, float] = {}
        decisions: dict[str, dict] = {}
        for name in self._order:
            out, dec = self.children[name].update(float(measurements[name]), output_current)
            outputs[name] = out
            decisions[name] = dec

        previous = self._active
        self._active = self._select(outputs)
        switched = self._active != previous
        selected = outputs[self._active]

        return OverrideResult(
            output_selected=selected,
            active_child=self._active,
            child_outputs=outputs,
            child_decisions=decisions,
            switched=switched,
        )

    def _select(self, outputs: Mapping[str, float]) -> str:
        """Max/min select with a hysteresis band favouring the incumbent."""
        h = self.config.hysteresis_band
        incumbent = self._active
        incumbent_out = outputs[incumbent]
        challenger: str | None = None
        challenger_out = 0.0
        for name in self._order:
            if name == incumbent:
                continue
            out = outputs[name]
            if self.config.mode == "max":
                if not (out > incumbent_out + h):
                    continue
                better = challenger is None or out > challenger_out
            else:
                if not (out < incumbent_out - h):
                    continue
                better = challenger is None or out < challenger_out
            if better:
                challenger = name
                challenger_out = out
        return challenger if challenger is not None else incumbent

    # -- composition hooks --------------------------------------------------

    def reset(self, scope: str = ResetScope.ALL) -> None:
        """Reset children and de-calibrate.

        The default scope is ALL (not INTEGRAL), so each child's previous error, EMA
        *and* history lists clear, and ``_calibrated`` drops to False so ``update()``
        passes the knob through untouched until the host re-calibrates.
        """
        for child in self.children.values():
            child.reset(scope)
        self._active = self._order[0]
        self._calibrated = False

    def reset_integral(self) -> None:
        """Reset every child's memory (previous error, EMA); keep the calibration
        and the selection.

        This is the reset a promotion into ``active`` runs
        (``SelectorStage.reset_on_promotion``). A
        promotion resets the controller's memory, not its calibration: :meth:`reset`,
        the rollback reset, de-calibrates, and nothing re-arms a selector, so a
        selector promoted through it would pass the knob through for the rest of the
        run.
        """
        for child in self.children.values():
            child.reset(ResetScope.INTEGRAL)

    def recalibrate(self) -> None:
        """Re-arm the selector after a reset.

        Each child owns its own setpoint, so the host retargets the children it
        needs to and then re-arms the selector.
        """
        self._calibrated = True

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "active": self._active,
            "calibrated": self._calibrated,
            "order": list(self._order),
            "children": {name: node.state_dict() for name, node in self.children.items()},
        }

    def load_state_dict(self, d: dict[str, Any]) -> None:
        self._active = d["active"]
        self._calibrated = d.get("calibrated", True)
        order: Sequence[str] = d.get("order", self._order)
        unknown = sorted(set(order) - set(self.children))
        if unknown:
            raise ValueError(f"checkpoint declares unknown selector children {unknown}")
        self._order = tuple(order)
        for name, child_state in d["children"].items():
            if name not in self.children:
                raise ValueError(f"checkpoint declares unknown selector child {name!r}")
            self.children[name].load_state_dict(child_state)
