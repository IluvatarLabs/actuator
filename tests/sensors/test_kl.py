"""The single sanctioned masked-KL kernel.

The load-bearing test in this file is
:func:`test_masked_positions_do_not_contribute`. Masked-KL kernels that disagree
about *which positions count* do so silently unless something asserts that a
masked position is genuinely inert. Perturbing logits only at masked positions
and demanding the value not move is that assertion.

Everything here runs on synthetic tensors. No model is loaded, so nothing in this
file is marked ``trl`` and it all belongs to the fast suite.
"""

from __future__ import annotations

import math

import pytest
import torch

from actuator.sensors.kl import (
    MaskPolicy,
    PaddingSide,
    ProbeKLContext,
    ProbeKLSensor,
    masked_kl,
)

IGNORE_INDEX = -100


def _logits(*shape: int, seed: int = 0) -> torch.Tensor:
    generator = torch.Generator().manual_seed(seed)
    return torch.randn(*shape, generator=generator)


def _right_padded_mask() -> torch.Tensor:
    return torch.tensor([[1, 1, 1, 0], [1, 1, 0, 0]])


# ---------------------------------------------------------------------------
# Masked positions are inert
# ---------------------------------------------------------------------------


@pytest.mark.parametrize(
    "policy",
    [
        MaskPolicy.SHIFTED_ATTENTION,
        MaskPolicy.LABELS_IGNORE_INDEX,
        MaskPolicy.FLAT_ATTENTION_UNSHIFTED,
        MaskPolicy.LAST_REAL_TOKEN,
    ],
)
def test_masked_positions_do_not_contribute(policy: MaskPolicy) -> None:
    """Change logits *only* where the mask is 0; the value must not move."""
    batch, seq, vocab = 2, 4, 6
    attention_mask = _right_padded_mask()
    labels = torch.where(attention_mask.bool(), torch.zeros_like(attention_mask), IGNORE_INDEX)

    ref = _logits(batch, seq, vocab, seed=3)
    pol = _logits(batch, seq, vocab, seed=4)

    kwargs = {
        "mask_policy": policy,
        "t_squared": False,
        "attention_mask": attention_mask,
        "labels": labels,
        "padding_side": PaddingSide.RIGHT,
    }
    before = masked_kl(ref, pol, **kwargs)

    # Which positions this policy is entitled to ignore.
    dead = _dead_positions(policy, attention_mask, labels)
    pol_perturbed = pol.clone()
    pol_perturbed[dead] += 25.0
    ref_perturbed = ref.clone()
    ref_perturbed[dead] -= 25.0

    after = masked_kl(ref_perturbed, pol_perturbed, **kwargs)
    assert after.item() == pytest.approx(before.item(), abs=0.0, rel=0.0)


def _dead_positions(
    policy: MaskPolicy, attention_mask: torch.Tensor, labels: torch.Tensor
) -> torch.Tensor:
    """Boolean (batch, seq) selecting positions the policy must ignore."""
    if policy is MaskPolicy.SHIFTED_ATTENTION:
        # logits[:, :-1] pair with mask[:, 1:]; position t is dead when
        # mask[t + 1] == 0, and the final position is dropped outright.
        dead = torch.zeros_like(attention_mask, dtype=torch.bool)
        dead[:, :-1] = attention_mask[:, 1:] == 0
        dead[:, -1] = True
        return dead
    if policy is MaskPolicy.LABELS_IGNORE_INDEX:
        return labels == IGNORE_INDEX
    if policy is MaskPolicy.FLAT_ATTENTION_UNSHIFTED:
        return attention_mask == 0
    if policy is MaskPolicy.LAST_REAL_TOKEN:
        keep = torch.zeros_like(attention_mask, dtype=torch.bool)
        last = attention_mask.shape[-1] - 1 - attention_mask.flip(dims=[-1]).argmax(dim=-1)
        keep[torch.arange(attention_mask.shape[0]), last] = True
        return ~keep
    raise AssertionError(f"no dead-position rule for {policy}")


# ---------------------------------------------------------------------------
# Sensor protocol
# ---------------------------------------------------------------------------


def test_sensor_reports_non_finite_without_substituting_zero() -> None:
    sensor = ProbeKLSensor(mask_policy=MaskPolicy.NONE, t_squared=False)
    bad = _logits(2, 3, 5, seed=42)
    bad[0, 0, 0] = float("nan")
    ctx = ProbeKLContext(reference_logits=bad, policy_logits=_logits(2, 3, 5, seed=43))

    measurement = sensor.measure(ctx, step=3)
    assert measurement.meta["non_finite"] is True
    assert measurement.value != 0.0
    assert math.isnan(measurement.value)
