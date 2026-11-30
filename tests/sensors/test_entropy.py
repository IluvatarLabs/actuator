"""Policy/generation entropy from logits.

The analytic anchor here (``ln(V)`` for a uniform distribution) is worth more than
a golden value: it pins the *units* and the *normalization* rather than one
particular tensor.

Synthetic tensors only; nothing here loads a model.
"""

from __future__ import annotations

import math

import pytest
import torch

from actuator.sensors.entropy import (
    EntropyContext,
    EntropyReduction,
    PolicyEntropySensor,
    policy_entropy,
)
from actuator.sensors.kl import PaddingSide


def _uniform_logits(batch: int, seq: int, vocab: int) -> torch.Tensor:
    return torch.zeros(batch, seq, vocab)


def _full_mask(batch: int, seq: int) -> torch.Tensor:
    return torch.ones(batch, seq, dtype=torch.long)


# ---------------------------------------------------------------------------
# Units and analytic anchors
# ---------------------------------------------------------------------------


@pytest.mark.parametrize("vocab", [2, 7, 50, 1000])
def test_uniform_distribution_has_entropy_ln_vocab(vocab: int) -> None:
    logits = _uniform_logits(2, 3, vocab)
    value = policy_entropy(
        logits,
        attention_mask=_full_mask(2, 3),
        reduction=EntropyReduction.MASKED_ALL_TOKENS,
    )
    assert value.item() == pytest.approx(math.log(vocab), abs=1e-5)


# ---------------------------------------------------------------------------
# Last-real-token extraction
# ---------------------------------------------------------------------------


def test_last_real_token_picks_the_right_index_under_left_padding() -> None:
    """The left-padding case, which ``mask.sum(1) - 1`` gets wrong.

    Row 0 is padded with two leading zeros, row 1 with three. Under left padding
    both sequences end at the final position, so the selected index is 4 for both
    — whereas a right-pad extractor would return 2 and 1, landing on pad.
    """
    batch, seq, vocab = 2, 5, 8
    attention_mask = torch.tensor([[0, 0, 1, 1, 1], [0, 0, 0, 1, 1]])

    # Give every position a distinct entropy by varying how peaked it is.
    logits = torch.zeros(batch, seq, vocab)
    for t in range(seq):
        logits[:, t, 0] = float(t)

    sensor = PolicyEntropySensor(
        reduction=EntropyReduction.LAST_REAL_TOKEN, padding_side=PaddingSide.LEFT
    )
    measurement = sensor.measure(
        EntropyContext(logits=logits, attention_mask=attention_mask), step=0
    )

    assert measurement.meta["selected_index"] == (4, 4)

    expected = policy_entropy(
        logits[:, 4:5, :],
        attention_mask=torch.ones(batch, 1, dtype=torch.long),
        reduction=EntropyReduction.MASKED_ALL_TOKENS,
    )
    assert measurement.value == pytest.approx(expected.item(), rel=1e-6)


# ---------------------------------------------------------------------------
# The NaN policy: never 0.0
# ---------------------------------------------------------------------------


def test_non_finite_logits_yield_a_non_finite_measurement_not_zero() -> None:
    """A non-finite entropy is reported rather than substituted.

    The guard sits at the sensor boundary, so every consumer inherits it.
    """
    logits = torch.zeros(2, 3, 8)
    logits[0, 0, 0] = float("nan")

    sensor = PolicyEntropySensor(reduction=EntropyReduction.MASKED_ALL_TOKENS)
    measurement = sensor.measure(
        EntropyContext(logits=logits, attention_mask=_full_mask(2, 3)), step=6
    )

    assert measurement.meta["non_finite"] is True
    assert measurement.value != 0.0
    assert math.isnan(measurement.value)
    assert "cause" in measurement.meta
