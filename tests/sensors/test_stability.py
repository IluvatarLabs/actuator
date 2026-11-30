"""Grad-norm EMA z-score (ZClip, reimplemented) and NaN/Inf predicates.

Two tests carry weight beyond their assertions:

* :func:`test_statistics_update_with_the_clipped_value_not_the_raw_one` is the
  requirement to sense the post-actuation plant where it matters (ZClip updates
  its statistics with the clipped value). Update with the raw norm and one spike
  poisons the mean it is supposed to be detected against.
* :func:`test_non_finite_resets_strikes_but_never_clears_a_latch` pins the
  latch convention, which is the part of this module that is *not* from the
  paper.

Synthetic scalars and tensors only; nothing here loads a model.
"""

from __future__ import annotations

import math

import pytest
import torch

from actuator.sensors.stability import (
    GradNormTracker,
    GradNormTrackerConfig,
    walk_gradients,
)


def _warmed(
    warmup: int = 5, value: float = 1.0, jitter: float = 0.01, **overrides: object
) -> GradNormTracker:
    """A tracker past warm-up, seeded on a near-constant series."""
    config = GradNormTrackerConfig(warmup_steps=warmup, **overrides)  # type: ignore[arg-type]
    tracker = GradNormTracker(config)
    for i in range(warmup):
        tracker.update(value + jitter * (1 if i % 2 else -1))
    return tracker


def _seeded(values: list[float], **overrides: object) -> GradNormTracker:
    """A tracker seeded from exactly these warm-up values, so mean and variance
    are known in closed form and the EMA arithmetic can be asserted exactly."""
    config = GradNormTrackerConfig(warmup_steps=len(values), **overrides)  # type: ignore[arg-type]
    tracker = GradNormTracker(config)
    for value in values:
        tracker.update(value)
    return tracker


# ---------------------------------------------------------------------------
# EMA behaviour
# ---------------------------------------------------------------------------


def test_degenerate_variance_defers_arming_instead_of_clipping() -> None:
    """The guarded path: no arming, no clipping, and it says so."""
    tracker = _seeded([1.0, 1.0, 1.0])
    assert tracker.armed is False

    result = tracker.update(5.0)
    assert result.degenerate_variance is True
    assert result.armed is False
    assert result.fired is False
    assert result.clipped_norm == pytest.approx(5.0)  # untouched, not clipped
    assert math.isnan(result.z)


# ---------------------------------------------------------------------------
# Spike detection
# ---------------------------------------------------------------------------


def test_statistics_update_with_the_clipped_value_not_the_raw_one() -> None:
    """Update with the raw norm and the spike poisons its own detector."""
    spike = 100.0

    clipped_tracker = _warmed()
    mean_before = clipped_tracker.mean
    clipped_tracker.update(spike)
    mean_after_clipped = clipped_tracker.mean

    # What the mean would have been had the raw value been folded in instead.
    alpha_new = clipped_tracker.config.alpha_new
    mean_if_raw = (1.0 - alpha_new) * mean_before + alpha_new * spike

    assert mean_after_clipped < mean_if_raw
    assert mean_after_clipped > mean_before  # it still moves; it is not skipped


# ---------------------------------------------------------------------------
# The latch conventions (not from the paper)
# ---------------------------------------------------------------------------


def test_non_finite_resets_strikes_but_never_clears_a_latch() -> None:
    """A non-finite reading resets the strike counter and never clears the latch.

    The paper is silent on NaN/Inf, so this behaviour is Actuator's, not the paper's.
    """
    tracker = _warmed(halt_consecutive=2)
    tracker.update(80.0)
    assert tracker.consecutive_strikes == 1

    result = tracker.update(float("nan"))
    assert result.non_finite is True
    assert tracker.consecutive_strikes == 0
    assert tracker.latched is False

    # Now latch, then confirm a non-finite reading cannot clear it.
    tracker.update(80.0)
    tracker.update(80.0)
    assert tracker.latched is True
    tracker.update(float("inf"))
    assert tracker.latched is True
    assert tracker.consecutive_strikes == 0


# ---------------------------------------------------------------------------
# The fused gradient walk
# ---------------------------------------------------------------------------


def _params(*grads: torch.Tensor | None) -> list[torch.nn.Parameter]:
    """Parameters carrying exactly these gradients (``None`` = never backwarded)."""
    out = []
    for g in grads:
        shape = (2,) if g is None else tuple(g.shape)
        p = torch.nn.Parameter(torch.ones(*shape))
        p.grad = g
        out.append(p)
    return out


def test_the_walk_reproduces_torchs_own_global_norm() -> None:
    """The number this returns must be the number HF's clip would have bounded.

    ``clip_grad_norm_`` computes the 2-norm of the per-tensor 2-norms; anything
    else here would make ``last_raw_norm`` and the applied bound describe two
    different quantities.
    """
    grads = [torch.tensor([3.0, 4.0]), torch.tensor([12.0])]
    walk = walk_gradients(grads=grads)
    reference = torch.linalg.vector_norm(
        torch.stack([torch.linalg.vector_norm(g, 2.0) for g in grads]), 2.0
    )
    assert walk.grad_norm == pytest.approx(float(reference), rel=1e-12)
    assert walk.non_finite is False
    assert walk.n_tensors == 2


def test_a_single_nan_gradient_makes_the_whole_norm_non_finite() -> None:
    """A NaN in one tensor makes the global norm NaN, never a partial norm.

    A walk that *skips* non-finite tensors while accumulating hands the sensors a
    finite partial norm over the survivors when the true global norm is NaN, and
    the z-score computed from it carries no diagnostic. A guardrail watching only
    ``stability/grad_zscore`` (which is
    exactly what ``two_tier_restart`` watches) would then either see nothing wrong
    or halt against a cause that was not what happened.
    """
    params = _params(torch.tensor([3.0, 4.0]), torch.tensor([float("nan"), 1.0]))
    walk = walk_gradients(params)
    assert math.isnan(walk.grad_norm), "a partial norm over the survivors is a lie"
    assert walk.non_finite is True
    assert walk.n_non_finite == 1
    assert walk.n_tensors == 2
    assert "partial norm" in walk.cause
