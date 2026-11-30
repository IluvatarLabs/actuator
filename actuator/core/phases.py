"""PhaseSchedule — one data-driven named-phase machine.

Phase boundaries come from fractions of the run, by one of two conventions:

* cumulative end fractions, boundaries at ``int(total_steps * cumulative_fraction)``;
* per-phase widths, boundaries accumulated as a *sum of separately-floored widths*.

The two are not the same arithmetic — ``int(T*0.15) + int(T*0.10) != int(T*0.25)``
in general — so both are explicit :class:`BoundaryMode` options rather than
silently unified.

Boundary semantics: ``step < boundary`` means "in the phase". Step math comes from
a :class:`~actuator.core.budget.StepBudget`, never a raw int.

The machine has no domain helpers: per-phase capability flags are declared in the
recipe. :meth:`record_phase_measurement` records a measurement taken at a phase.

Stdlib only. No torch — not even an unused import.
"""

from __future__ import annotations

from collections.abc import Callable, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.core.budget import StepBudget

__all__ = ["BoundaryMode", "Phase", "PhaseSchedule"]


class BoundaryMode:
    """How ``(name, fraction)`` pairs become step boundaries."""

    END_FRACTION = "end_fraction"
    """``boundary_i = int(total * fraction_i)``; fractions are cumulative and
    must be non-decreasing."""

    WIDTH_FRACTION = "width_fraction"
    """``boundary_i = boundary_{i-1} + int(total * fraction_i)``; fractions are
    per-phase widths."""


@dataclass(frozen=True)
class Phase:
    name: str
    end_step: int
    fraction: float


class PhaseSchedule:
    """An ordered list of named phases with step boundaries.

    The final phase is always the fallback: its boundary is the full step
    budget and its declared fraction is informational.
    """

    def __init__(
        self,
        phases: Sequence[tuple[str, float]],
        budget: StepBudget,
        *,
        boundary_mode: str = BoundaryMode.END_FRACTION,
        on_transition: Callable[[str, str, int], None] | None = None,
    ) -> None:
        if not isinstance(budget, StepBudget):
            raise TypeError(
                f"phases take a StepBudget, not a raw step count; "
                f"got {type(budget).__name__}"
            )
        if len(phases) < 1:
            raise ValueError("PhaseSchedule requires at least one phase")
        if boundary_mode not in (BoundaryMode.END_FRACTION, BoundaryMode.WIDTH_FRACTION):
            raise ValueError(f"unknown boundary_mode {boundary_mode!r}")

        names = [str(name) for name, _ in phases]
        if len(set(names)) != len(names):
            raise ValueError(f"phase names must be unique, got {names}")
        fractions = []
        for _, frac in phases:
            if not isinstance(frac, (int, float)) or isinstance(frac, bool):
                raise TypeError(f"phase fraction must be a real number, got {frac!r}")
            f = float(frac)
            if not (0.0 <= f <= 1.0):
                raise ValueError(f"phase fraction must be in [0, 1], got {f}")
            fractions.append(f)

        total = budget.total_optimizer_steps
        boundaries: list[int] = []
        if boundary_mode == BoundaryMode.END_FRACTION:
            for i in range(1, len(fractions)):
                if fractions[i] < fractions[i - 1]:
                    raise ValueError(
                        f"end fractions must be non-decreasing, got {fractions} "
                        f"({names[i - 1]!r} -> {names[i]!r})"
                    )
            boundaries = [int(total * f) for f in fractions]
        else:
            running = 0
            for f in fractions:
                running += int(total * f)
                boundaries.append(running)

        # The last phase is the fallback and owns the remainder of the run.
        boundaries[-1] = total

        self.budget = budget
        self.boundary_mode = boundary_mode
        self.on_transition = on_transition
        self._phases: tuple[Phase, ...] = tuple(
            Phase(name=n, end_step=b, fraction=f)
            for n, b, f in zip(names, boundaries, fractions)
        )
        self._current: str = self._phases[0].name
        self._history: list[dict[str, Any]] = []
        self._measurements: dict[str, dict[str, float]] = {}

    # -- introspection ------------------------------------------------------

    @property
    def phases(self) -> tuple[Phase, ...]:
        return self._phases

    @property
    def names(self) -> tuple[str, ...]:
        return tuple(p.name for p in self._phases)

    @property
    def current_phase(self) -> str:
        return self._current

    @property
    def history(self) -> list[dict[str, Any]]:
        return list(self._history)

    def boundary(self, name: str) -> int:
        for p in self._phases:
            if p.name == name:
                return p.end_step
        raise KeyError(f"unknown phase {name!r}; have {self.names}")

    def boundaries(self) -> dict[str, int]:
        return {p.name: p.end_step for p in self._phases}

    # -- lookup + stepping --------------------------------------------------

    def phase_at_step(self, step: int) -> str:
        """Which phase a step falls in. ``step < boundary`` => in that phase."""
        for p in self._phases[:-1]:
            if step < p.end_step:
                return p.name
        return self._phases[-1].name

    def step(self, step: int) -> str:
        """Advance to ``step``, firing ``on_transition`` if the phase changed."""
        new_phase = self.phase_at_step(step)
        if new_phase != self._current:
            old_phase = self._current
            self._history.append({"from": old_phase, "to": new_phase, "step": step})
            self._current = new_phase
            if self.on_transition is not None:
                self.on_transition(old_phase, new_phase, step)
        return self._current

    # -- phase-scoped measurements -----------------------------------------

    def record_phase_measurement(self, phase: str, name: str, value: float) -> None:
        """Record a measurement taken at/for a phase.

        These values are what ``Setpoint.relative`` resolves against.
        """
        if phase not in self.names:
            raise KeyError(f"unknown phase {phase!r}; have {self.names}")
        self._measurements.setdefault(phase, {})[name] = float(value)

    def get_phase_measurement(self, phase: str, name: str) -> float | None:
        return self._measurements.get(phase, {}).get(name)

    # -- persistence --------------------------------------------------------

    def state_dict(self) -> dict[str, Any]:
        return {
            "current_phase": self._current,
            "history": list(self._history),
            "measurements": {k: dict(v) for k, v in self._measurements.items()},
            "boundaries": self.boundaries(),
            "boundary_mode": self.boundary_mode,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self._current = state["current_phase"]
        self._history = list(state.get("history", []))
        self._measurements = {k: dict(v) for k, v in state.get("measurements", {}).items()}
        boundaries = state.get("boundaries")
        if boundaries:
            by_name = {p.name: p for p in self._phases}
            missing = sorted(set(boundaries) - set(by_name))
            if missing:
                raise ValueError(f"checkpoint declares unknown phases {missing}")
            self._phases = tuple(
                Phase(name=p.name, end_step=int(boundaries.get(p.name, p.end_step)),
                      fraction=p.fraction)
                for p in self._phases
            )
