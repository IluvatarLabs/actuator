"""StepBudget — THE single, world-size-aware step derivation.

A step budget derived in more than one place can be derived with more than one
formula: one that omits ``world_size`` and one that includes it differ by a factor
of the process count, so two components built from the two disagree by that factor
about what "the run" is.

The fix is a type, not a convention: one frozen object, constructed once by the
host adapter, consumed by every component that needs step math. Core components
take a ``StepBudget``; they never take a raw ``total_steps`` int.

Stdlib only.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass

__all__ = ["BudgetMismatchError", "StepBudget", "require_same_budget"]


class BudgetMismatchError(ValueError):
    """Two components in one graph disagree about the run's step accounting."""


def _positive_int(name: str, value: object) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        raise TypeError(f"{name} must be an int, got {value!r}")
    if value <= 0:
        raise ValueError(f"{name} must be > 0, got {value}")
    return value


@dataclass(frozen=True)
class StepBudget:
    """Frozen accounting of a run, in optimizer steps.

    ``total_optimizer_steps`` is authoritative: it is what the host reports as
    ``global_step`` and what every phase boundary, schedule and cadence is
    expressed against. The token fields are optional bookkeeping used by
    :meth:`from_tokens` and by recipes that budget in tokens.
    """

    total_optimizer_steps: int
    world_size: int = 1
    grad_accum: int = 1
    micro_batch: int = 1
    seq_len: int | None = None

    def __post_init__(self) -> None:
        _positive_int("total_optimizer_steps", self.total_optimizer_steps)
        _positive_int("world_size", self.world_size)
        _positive_int("grad_accum", self.grad_accum)
        _positive_int("micro_batch", self.micro_batch)
        if self.seq_len is not None:
            _positive_int("seq_len", self.seq_len)

    # -- token accounting (optional) ----------------------------------------

    @property
    def tokens_per_optimizer_step(self) -> int | None:
        """``micro_batch * grad_accum * world_size * seq_len``, or None.

        The one tokens-per-step formula, ``world_size`` included. It lives here
        once.
        """
        if self.seq_len is None:
            return None
        return self.micro_batch * self.grad_accum * self.world_size * self.seq_len

    @property
    def total_tokens(self) -> int | None:
        tps = self.tokens_per_optimizer_step
        if tps is None:
            return None
        return self.total_optimizer_steps * tps

    @classmethod
    def from_tokens(
        cls,
        *,
        total_tokens: int,
        micro_batch: int,
        grad_accum: int,
        world_size: int,
        seq_len: int,
    ) -> StepBudget:
        """Derive the optimizer-step count from a token budget.

        ``total_optimizer_steps = max(1, total_tokens // tokens_per_step)``,
        with ``tokens_per_step`` including ``world_size``.
        """
        _positive_int("total_tokens", total_tokens)
        _positive_int("micro_batch", micro_batch)
        _positive_int("grad_accum", grad_accum)
        _positive_int("world_size", world_size)
        _positive_int("seq_len", seq_len)
        tokens_per_step = micro_batch * grad_accum * world_size * seq_len
        steps = max(1, total_tokens // tokens_per_step)
        return cls(
            total_optimizer_steps=steps,
            world_size=world_size,
            grad_accum=grad_accum,
            micro_batch=micro_batch,
            seq_len=seq_len,
        )

    # -- step math ----------------------------------------------------------

    def at_fraction(self, fraction: float) -> int:
        """Step index at a fraction of the run (truncating)."""
        if not isinstance(fraction, (int, float)) or not math.isfinite(float(fraction)):
            raise ValueError(f"fraction must be finite, got {fraction!r}")
        f = float(fraction)
        if not (0.0 <= f <= 1.0):
            raise ValueError(f"fraction must be in [0, 1], got {f}")
        return int(self.total_optimizer_steps * f)

    def fraction_at_step(self, step: int) -> float:
        """Fraction of the run elapsed at ``step``."""
        return float(step) / float(self.total_optimizer_steps)

    def as_dict(self) -> dict:
        return {
            "total_optimizer_steps": self.total_optimizer_steps,
            "world_size": self.world_size,
            "grad_accum": self.grad_accum,
            "micro_batch": self.micro_batch,
            "seq_len": self.seq_len,
            "tokens_per_optimizer_step": self.tokens_per_optimizer_step,
            "total_tokens": self.total_tokens,
        }


def require_same_budget(budgets: Mapping[str, StepBudget | None]) -> StepBudget | None:
    """Assert every named component shares one budget; return it.

    Called at graph assembly. Equal-by-value budgets from distinct objects are
    accepted (a host may legitimately hand out copies); differing values are a
    hard error naming both owners, because two step accountings in one run is
    exactly the failure this type exists to prevent.
    """
    named = [(name, b) for name, b in budgets.items() if b is not None]
    if not named:
        return None
    ref_name, ref = named[0]
    for name, b in named[1:]:
        if b != ref:
            raise BudgetMismatchError(
                f"step-budget mismatch at graph assembly: {ref_name!r} declares "
                f"{ref.as_dict()} but {name!r} declares {b.as_dict()}. One run has one "
                f"step budget; construct it once in the host "
                f"adapter and pass the same object to every node."
            )
    return ref
