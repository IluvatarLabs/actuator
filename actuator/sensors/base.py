"""Shared sensor substrate: the ``Sensor`` protocol and the extraction primitives.

The pack interface is ``class Sensor(Protocol)``, which produces a ``Measurement``
(value + as_of_step + reduce mode). This module is that protocol plus the two
tensor primitives every sensor in the pack shares, kept in **one** place for the
same reason there is one masked-KL kernel: copies of an extraction drift apart,
and a contradiction between copies is silent.

Torch lives here. :mod:`actuator.sensors.qualify` deliberately does not import
this module — it is stdlib and sits on the fast path.
"""

from __future__ import annotations

import torch

from actuator.packs.runtime import Measurement, Sensor

__all__ = [
    "Measurement",
    "Sensor",
    "last_real_token_index",
    "masked_token_mean",
]

def last_real_token_index(attention_mask: torch.Tensor) -> torch.Tensor:
    """Index of the last non-pad token per row. **The left-padding fix.**

    The formula::

        last_token_idx = (
            batch_mask.shape[-1] - 1
            - batch_mask.flip(dims=[-1]).argmax(dim=-1)
        )

    ``argmax`` on a 0/1 tensor returns the *first* maximal index, so on the
    flipped mask it is the count of trailing pads; ``L - 1 - that`` maps back to
    the original index. Works for left padding (the DPO probe convention), right
    padding, and any trailing-pad layout. An extractor that computes
    ``seq_lengths - 1`` instead selects a **pad** position under left padding.

    Returns a ``(batch,)`` long tensor.
    """
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be (batch, seq), got shape {tuple(attention_mask.shape)}"
        )
    length = attention_mask.shape[-1]
    return length - 1 - attention_mask.flip(dims=[-1]).argmax(dim=-1)


def masked_token_mean(per_token: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    """``(per_token * mask).sum() / mask.sum().clamp_min(1)`` — one global mean.

    The probe-KL reduction. It is a *global token mean over the whole batch*, not a
    mean of per-sequence means; long sequences therefore weigh more. Changing the
    reduction changes the PV, so a gain identified against one reduction does not
    carry over to another.
    """
    mask = mask.to(per_token.dtype)
    denominator = mask.sum().clamp_min(1.0)
    return (per_token * mask).sum() / denominator
