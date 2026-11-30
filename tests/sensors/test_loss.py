"""The model's own next-token loss on the frozen probes.

Synthetic tensors only; nothing here loads a model.
"""

from __future__ import annotations

import pytest
import torch
from transformers.loss.loss_utils import ForCausalLMLoss

from actuator.sensors.loss import ProbeLossContext, ProbeLossSensor


def test_the_reading_is_transformers_own_causal_lm_loss_on_the_same_probes() -> None:
    """Consumer: a controller and the qualification gate steering on ``probe.loss``. Failure: a
    reading that is not the loss the model itself reports for these probes (a target off by one
    position, a padded token scored, a mean of per-probe means, the softmax taken in bfloat16),
    so a setpoint resolved against the original model's loss means something else mid-run.

    One probe left-padded and one right-padded, since the probe batch takes the training
    tokenizer's side; bfloat16 logits, as a bfloat16 forward returns them."""
    torch.manual_seed(0)
    vocab = 50
    input_ids = torch.randint(0, vocab, (2, 7))
    attention_mask = torch.tensor([[0, 0, 1, 1, 1, 1, 1], [1, 1, 1, 1, 0, 0, 0]])
    logits = torch.randn(2, 7, vocab).to(torch.bfloat16)

    reading = ProbeLossSensor().measure(
        ProbeLossContext(logits=logits, input_ids=input_ids, attention_mask=attention_mask),
        step=3,
    )
    labels = input_ids.masked_fill(attention_mask == 0, -100)
    expected = ForCausalLMLoss(logits, labels, vocab_size=vocab)

    assert reading.value == pytest.approx(expected.item(), rel=1e-6)
