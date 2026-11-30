"""RollbackPolicy — rollback response declared in objective terms.

One config key such as ``lambda_reduction_on_rollback`` can stand for two opposite
arithmetic operations:

* **multiply** — ``restored_lambda * factor`` — where lambda drives *intervention
  pressure*: a rollback means the intervention hurt, so back off;
* **divide** — ``lambda / factor`` — where lambda drives *teacher preservation*: a
  rollback means quality broke, so push harder.

Both are correct for their plant. The key name lies in one of them.

So this type declares the *objective* (``tighten`` = more control effort toward the
quality objective, ``relax`` = less) and derives the arithmetic from **two** declared
signs — the channel's plant gain sign AND its action (does the objective want the PV
lower or higher?). Keying off the gain sign alone is right only for direct-acting
channels; on a reverse-acting one, such as an entropy floor, it inverts. Both are
required arguments, so the wrong answer is not reachable by omission. The ambiguous
key hard-errors on sight.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Iterable, Mapping
from dataclasses import dataclass
from enum import Enum
from typing import Any

from actuator.core.config import check_action

__all__ = [
    "AmbiguousRollbackKeyError",
    "RollbackDirection",
    "RollbackPolicy",
    "reject_ambiguous_rollback_keys",
]

AMBIGUOUS_ROLLBACK_KEYS = ("lambda_reduction_on_rollback",)

_AMBIGUOUS_MESSAGE = (
    "config key {key!r} is refused: it is polarity-ambiguous. The SAME key can mean "
    "opposite arithmetic: a training script that MULTIPLIES lambda by it (lambda drives "
    "intervention pressure there, so a rollback should relax) and one that "
    "DIVIDES by it (lambda drives teacher preservation "
    "there, so a rollback should tighten) read one key two ways; the name lies in one "
    "of the two.\n"
    "Declare the objective, not the arithmetic —\n"
    "    RollbackPolicy(direction='tighten', factor=2.0)   # more effort toward quality\n"
    "    RollbackPolicy(direction='relax',   factor=2.0)   # less effort\n"
    "The runtime derives the arithmetic from the actuated channel's gain sign and action, "
    "so one recipe is correct on both K>0 and K<0 plants."
)


class AmbiguousRollbackKeyError(ValueError):
    """A config carried the polarity-ambiguous rollback key."""


class RollbackDirection(Enum):
    TIGHTEN = "tighten"
    RELAX = "relax"


@dataclass(frozen=True)
class RollbackPolicy:
    """How an actuation channel responds to a rollback.

    ``direction`` is an objective, ``factor`` is a magnitude (> 1), and the
    multiply-or-divide decision is made from the channel's gain sign at
    application time.
    """

    direction: RollbackDirection
    factor: float
    cooldown_ticks: int = 0

    def __init__(
        self,
        direction: RollbackDirection | str,
        factor: float,
        cooldown_ticks: int = 0,
    ) -> None:
        if isinstance(direction, str):
            try:
                direction = RollbackDirection(direction)
            except ValueError as exc:
                valid = tuple(d.value for d in RollbackDirection)
                raise ValueError(
                    f"unknown rollback direction {direction!r}; expected one of {valid}. "
                    f"Directions are objectives ('tighten' = more control effort toward the "
                    f"quality objective), never arithmetic ('reduce'/'increase' are exactly "
                    f"the ambiguity this type removes)."
                ) from exc
        if not isinstance(direction, RollbackDirection):
            raise TypeError(f"direction must be a RollbackDirection, got {direction!r}")
        if not isinstance(factor, (int, float)) or not math.isfinite(float(factor)):
            raise ValueError(f"factor must be finite, got {factor!r}")
        if float(factor) <= 1.0:
            raise ValueError(
                f"factor must be > 1 (it is a magnitude; the direction carries the sign), "
                f"got {factor}"
            )
        if isinstance(cooldown_ticks, bool) or not isinstance(cooldown_ticks, int):
            raise TypeError(f"cooldown_ticks must be an int, got {cooldown_ticks!r}")
        if cooldown_ticks < 0:
            raise ValueError(f"cooldown_ticks must be >= 0, got {cooldown_ticks}")
        object.__setattr__(self, "direction", direction)
        object.__setattr__(self, "factor", float(factor))
        object.__setattr__(self, "cooldown_ticks", int(cooldown_ticks))

    # -- polarity -----------------------------------------------------------

    def multiplier(self, gain_sign: float, action: str) -> float:
        """Multiplier for the channel value, from the gain sign AND the channel action.

        Polarity needs **two** signs, not one: the plant gain sign (does raising the knob
        raise or lower the PV?) and the objective sense (is a higher PV better or worse?).
        ``action`` carries the second one — the same declaration
        :class:`~actuator.core.pi.PIConfig` already consumes. It is **required**: a
        default would make the direct-acting answer reachable by omission on a
        reverse-acting channel, which is the trap this type exists to close.

        "Tighten" means *increase regulation pressure*: move the knob in the direction
        this channel's own control law moves it to correct a violation.

        ===========  =========  ===========================  ==================
        action       gain sign  loop shape                   tighten multiplier
        ===========  =========  ===========================  ==================
        ``direct``   K < 0      stable; PV is a badness      ``x factor``
        ``direct``   K > 0      **inconsistent**             ``/ factor``
        ``reverse``  K > 0      stable; PV held above floor  ``x factor``
        ``reverse``  K < 0      **inconsistent**             ``/ factor``
        ===========  =========  ===========================  ==================

        The two stable rows are what a working loop looks like: direct action needs K<0
        and reverse action needs K>0 for negative feedback, and in **both** cases
        tightening raises the knob. Keying off the gain sign alone is correct only for
        direct-acting channels — on the entropy floor (reverse-acting, K>0) it would
        return ``1/factor``, halving lambda after a mode-collapse rollback and pushing
        entropy further below its floor.

        The two **inconsistent** rows are positive-feedback wirings: the declared action
        and the identified gain disagree, so raising the knob makes the objective worse
        and the policy lowers it instead. Treat that as a wiring alarm, not a design
        point — :meth:`describe` reports ``consistent=False`` for exactly those two.
        """
        if not isinstance(gain_sign, (int, float)) or not math.isfinite(float(gain_sign)):
            raise ValueError(f"gain sign must be finite, got {gain_sign!r}")
        s = float(gain_sign)
        if s == 0.0:
            raise ValueError(
                "gain sign must be non-zero: a channel with no identified authority over the "
                "PV cannot have a rollback polarity (run the plant-ID gate first)."
            )
        check_action(action)
        raise_knob = (s < 0.0) != (action == "reverse")
        if self.direction is RollbackDirection.RELAX:
            raise_knob = not raise_knob
        return self.factor if raise_knob else 1.0 / self.factor

    def describe(self, gain_sign: float, action: str) -> dict:
        """Audit record for one polarity decision, including loop consistency."""
        m = self.multiplier(gain_sign, action)
        s = float(gain_sign)
        return {
            "direction": self.direction.value,
            "factor": self.factor,
            "gain_sign": s,
            "action": action,
            "multiplier": m,
            "knob_moves": "up" if m > 1.0 else "down",
            "consistent": (s < 0.0) != (action == "reverse"),
        }

    def apply(
        self,
        value: float,
        gain_sign: float,
        action: str,
        bounds: tuple[float, float] | None = None,
    ) -> float:
        """Apply the policy to a channel value, clamped to ``bounds``."""
        out = float(value) * self.multiplier(gain_sign, action)
        if bounds is not None:
            lo, hi = bounds
            out = max(float(lo), min(float(hi), out))
        return out

    # -- config -------------------------------------------------------------

    @classmethod
    def from_config(cls, cfg: Mapping[str, Any]) -> RollbackPolicy:
        reject_ambiguous_rollback_keys(cfg)
        unknown = sorted(set(cfg) - {"direction", "factor", "cooldown_ticks"})
        if unknown:
            raise ValueError(f"unknown RollbackPolicy config key(s): {unknown}")
        if "direction" not in cfg or "factor" not in cfg:
            raise ValueError("RollbackPolicy config requires 'direction' and 'factor'")
        return cls(
            direction=cfg["direction"],
            factor=cfg["factor"],
            cooldown_ticks=int(cfg.get("cooldown_ticks", 0)),
        )

    def as_dict(self) -> dict:
        return {
            "direction": self.direction.value,
            "factor": self.factor,
            "cooldown_ticks": self.cooldown_ticks,
        }


def reject_ambiguous_rollback_keys(cfg: Mapping[str, Any] | Iterable[str]) -> None:
    """Hard-error if a config carries a polarity-ambiguous rollback key."""
    keys = set(cfg.keys()) if isinstance(cfg, Mapping) else set(cfg)
    for ambiguous in AMBIGUOUS_ROLLBACK_KEYS:
        if ambiguous in keys:
            raise AmbiguousRollbackKeyError(_AMBIGUOUS_MESSAGE.format(key=ambiguous))
