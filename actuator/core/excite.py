"""PRBSExciter — deterministic two-level persistent excitation.

Determinism is load-bearing: accidental non-determinism would silently break
plant-ID reproducibility, so ``seed`` is required and the RNG is a private
``random.Random`` instance (never the module-level RNG).

Stdlib only.
"""

from __future__ import annotations

import random
from dataclasses import dataclass, field

__all__ = ["PRBSExciter"]


@dataclass
class PRBSExciter:
    """Emits ``level_lo`` or ``level_hi``, holding each for a random integer in
    ``[min_hold_steps, max_hold_steps]`` (inclusive) before flipping."""

    level_lo: float
    level_hi: float
    min_hold_steps: int
    max_hold_steps: int
    seed: int
    start_high: bool = False

    _rng: random.Random = field(init=False, repr=False)
    _current_level: float = field(init=False, repr=False)
    _steps_remaining: int = field(init=False, repr=False)
    _flips: int = field(default=0, init=False, repr=False)

    def __post_init__(self) -> None:
        if self.level_lo > self.level_hi:
            raise ValueError(
                f"level_lo ({self.level_lo}) must be <= level_hi ({self.level_hi})"
            )
        if self.min_hold_steps < 1:
            raise ValueError(f"min_hold_steps must be >= 1, got {self.min_hold_steps}")
        if self.min_hold_steps > self.max_hold_steps:
            raise ValueError(
                f"min_hold_steps ({self.min_hold_steps}) must be <= "
                f"max_hold_steps ({self.max_hold_steps})"
            )

        self._rng = random.Random(self.seed)
        self._current_level = self.level_hi if self.start_high else self.level_lo
        # Draw the first hold from the same distribution the post-flip holds
        # use, so segment 0 is statistically identical to every other segment.
        self._steps_remaining = self._rng.randint(self.min_hold_steps, self.max_hold_steps)

    def step(self) -> float:
        """Return this step's output, then advance the hold budget."""
        out = self._current_level
        self._steps_remaining -= 1
        if self._steps_remaining <= 0:
            if self._current_level == self.level_lo:
                self._current_level = self.level_hi
            else:
                self._current_level = self.level_lo
            self._flips += 1
            self._steps_remaining = self._rng.randint(self.min_hold_steps, self.max_hold_steps)
        return out

    @staticmethod
    def is_active(step: int, window_end_step: int, window_frac: float = 0.2) -> bool:
        """True iff ``step`` falls in the last ``window_frac`` of
        ``[0, window_end_step)`` — the persistent-excitation window."""
        if not (0.0 < window_frac <= 1.0):
            raise ValueError(f"window_frac must be in (0, 1], got {window_frac}")
        if window_end_step <= 0:
            return False
        window_start = int((1.0 - window_frac) * window_end_step)
        return window_start <= step < window_end_step

    @property
    def flips(self) -> int:
        return self._flips

    @property
    def current_level(self) -> float:
        return self._current_level

    def state_dict(self) -> dict:
        return {
            "rng_state": self._rng.getstate(),
            "current_level": self._current_level,
            "steps_remaining": self._steps_remaining,
            "flips": self._flips,
        }

    def load_state_dict(self, d: dict) -> None:
        state = d["rng_state"]
        # JSON round-trips tuples to lists; random.setstate needs the tuple form.
        if isinstance(state, list):
            state = (state[0], tuple(state[1]), state[2])
        self._rng.setstate(state)
        self._current_level = d["current_level"]
        self._steps_remaining = d["steps_remaining"]
        self._flips = d["flips"]
