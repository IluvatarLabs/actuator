"""The cost ceiling a recipe may declare — default-deny.

**Nothing in this tree spends.** Compute is local (the recipe's ``compute`` takes only
``local``), so nothing here rents a machine and nothing calls :func:`require_ceiling`.
This module is the definition of a ceiling: the recipe grammar validates
``cost_ceiling:`` against it, the derived numbers are computed here, and the compiled
recipe carries them. A caller that does spend passes through :func:`require_ceiling`
and :meth:`CostCeiling.refuse_if_over` first.

**No default value, and that is the whole design.** A default such as
``max_hourly_usd: float = 40.0`` would hand a caller who never thought about money a
$40/hr authorisation nobody granted. Here the
fields are required, :func:`require_ceiling` refuses when there is no ceiling at all,
and every refusal names the recipe key that would supply one. Absence is not
"unlimited" and it is not "some sensible default" — it is *no authority*, which is
what default-deny means.

**Two numbers, one derivation.** An operator declares what the work may cost
(``max_usd``) and how long it may run (``max_hours``); the hourly price cap
(:attr:`CostCeiling.max_hourly_usd`) and the minutes after which a rented machine
shuts down (:attr:`CostCeiling.shutdown_minutes`) are both **derived** from that pair, and the
compiled recipe carries all four (:meth:`CostCeiling.as_dict`). Declared as two
independent numbers, an hourly cap and a timer would be the two-derivations trap in
the domain where it costs actual money: a cap of $40/hr beside a 48-hour timer
authorises $1,920 while looking like two safety rails. Here, a machine rented at
exactly the cap for the full ``max_hours`` costs exactly ``max_usd``, by construction.

**Stdlib, and used as the recipe's field type directly.** ``actuator.recipes.
schema`` validates ``cost_ceiling:`` against *this* class rather than restating
its shape in a pydantic model, so there is one definition of what a ceiling is and
``actuator/cloud`` needs no pydantic to read one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = ["CostCeiling", "CostRefusal", "require_ceiling"]


class CostRefusal(ActuatorRefusal, ValueError):
    """A spend-shaped action with no ceiling behind it, or one that breaches it."""


@dataclass(frozen=True)
class CostCeiling:
    """What a spawned piece of work is authorized to cost, and for how long.

    Declared in a recipe as::

        cost_ceiling:
          max_usd: 25.0
          max_hours: 2.0

    Both are required. A ceiling with only a price is a job that can hang forever
    under it; a ceiling with only a duration is a duration at an unbounded rate.
    """

    max_usd: float
    max_hours: float

    def __post_init__(self) -> None:
        for name, value in (("max_usd", self.max_usd), ("max_hours", self.max_hours)):
            # isfinite, not merely not-NaN: `.inf` is one YAML token away, an
            # infinite max_usd makes the derived cap $inf/hr (refuse_if_over never
            # fires — the default-deny bypassed through the recipe surface), and an
            # infinite max_hours overflows shutdown_minutes. A bool is refused too:
            # `max_usd: true` is int-shaped by inheritance and a ceiling of
            # "yes" is not a number anyone declared.
            if (
                isinstance(value, bool)
                or not isinstance(value, (int, float))
                or not math.isfinite(float(value))
            ):
                raise CostRefusal(
                    f"cost_ceiling.{name} must be a finite number, got {value!r}. A "
                    f"ceiling that cannot be compared against a price authorizes "
                    f"everything."
                )
            if value <= 0:
                raise CostRefusal(
                    f"cost_ceiling.{name} is {value}, which authorizes nothing and "
                    f"refuses everything. A ceiling of zero is not a safety setting, "
                    f"it is a recipe that cannot run; leave the key out to refuse "
                    f"spend, or declare what the work may cost."
                )

    @property
    def max_hourly_usd(self) -> float:
        """The hourly price cap — **derived**, never declared.

        An instance held at exactly this rate for exactly :attr:`max_hours` bills
        exactly :attr:`max_usd`, so the hourly cap and the shutdown timer cannot
        disagree about what was authorized.
        """
        return self.max_usd / self.max_hours

    @property
    def shutdown_minutes(self) -> int:
        """A ``shutdown -h +N`` timer's argument, from the same pair.

        ``shutdown -h +N`` takes whole minutes and rounding down would kill the job
        early; rounding up by less than a minute cannot breach a ceiling stated in
        hours. At least 1, because ``shutdown -h +0`` is *now*.
        """
        return max(1, int(self.max_hours * 60 + 0.5))

    def refuse_if_over(self, hourly_usd: float, *, what: str) -> None:
        """Refuse a price above the cap. Strict ``>``: at the cap is authorized."""
        if hourly_usd > self.max_hourly_usd:
            raise CostRefusal(
                f"{what} is ${hourly_usd:.4f}/hr, over the ceiling's derived cap of "
                f"${self.max_hourly_usd:.4f}/hr (cost_ceiling.max_usd "
                f"${self.max_usd:.2f} over cost_ceiling.max_hours {self.max_hours}). "
                f"Nothing was launched. Raise the ceiling deliberately, shorten the "
                f"run, or pick a cheaper instance — the cap is not advisory and "
                f"there is no flag that skips it."
            )

    def as_dict(self) -> dict[str, Any]:
        return {
            "max_usd": self.max_usd,
            "max_hours": self.max_hours,
            "max_hourly_usd": self.max_hourly_usd,
            "shutdown_minutes": self.shutdown_minutes,
        }

    @classmethod
    def from_document(cls, raw: Any) -> CostCeiling:
        """One ceiling from one raw document mapping — THE document boundary.

        The recipe schema's document surface coerces through ``float()`` before
        ``__post_init__`` can see a bool, so ``max_usd: true`` would silently become a
        $1 ceiling nobody declared. The bool check has to happen on the RAW value, and it happens
        here, once, for every path that reads a ceiling out of a document.
        """
        if not isinstance(raw, Mapping):
            raise CostRefusal(
                f"cost_ceiling must be a mapping of max_usd and max_hours, got "
                f"{type(raw).__name__}."
            )
        missing = [k for k in ("max_usd", "max_hours") if k not in raw]
        if missing:
            raise CostRefusal(
                f"cost_ceiling is missing {missing}; a ceiling is the pair "
                f"(max_usd, max_hours) and half of one authorizes nothing."
            )
        unknown = sorted(set(raw) - {"max_usd", "max_hours"})
        if unknown:
            raise CostRefusal(
                f"cost_ceiling has unknown key(s) {unknown}. The derived numbers "
                f"(max_hourly_usd, shutdown_minutes) are computed, never declared "
                f"— declaring one would be a second copy that can disagree."
            )
        for name in ("max_usd", "max_hours"):
            if isinstance(raw[name], bool):
                raise CostRefusal(
                    f"cost_ceiling.{name} is {raw[name]!r} — a yes/no where a "
                    f"number goes. A ceiling of 'true' would coerce to $1, which "
                    f"is a value nobody declared."
                )
        try:
            return cls(max_usd=float(raw["max_usd"]), max_hours=float(raw["max_hours"]))
        except (TypeError, ValueError) as exc:
            if isinstance(exc, CostRefusal):
                raise
            raise CostRefusal(f"cost_ceiling does not parse: {exc}") from None


def require_ceiling(ceiling: CostCeiling | None, *, action: str) -> CostCeiling:
    """Return the ceiling, or refuse the action. **The default-deny gate.**

    The gate for a caller that spends; nothing in this tree calls it. It takes
    ``CostCeiling | None`` rather than defaulting one precisely so that a caller who
    forgot is refused instead of authorized.
    """
    if ceiling is None:
        raise CostRefusal(
            f"{action} would spend money and no cost ceiling is in force. Ceilings "
            f"are default-deny — 'no spend without an explicit ceiling' — "
            f"so the absence of one is a refusal rather than an unlimited budget. "
            f"Declare it in the recipe:\n"
            f"    cost_ceiling:\n"
            f"      max_usd: <what this work may cost>\n"
            f"      max_hours: <how long it may run>\n"
            f"Nothing was launched and nothing was charged."
        )
    return ceiling
