"""Policy/generation entropy from logits — the override-select input.

The kernel::

    log_probs = F.log_softmax(last_logits.float(), dim=-1)
    probs = log_probs.exp()
    entropy = -(probs * log_probs).sum(-1).mean().item()

**Load-bearing details, and why each one is.**

* **Nats, not bits.** ``F.log_softmax`` is a natural log. An entropy in bits is
  the same quantity scaled by ``1 / ln(2)`` — plausible-looking, and it silently
  rescales every entropy-floor threshold calibrated against it.
* **Full vocabulary, no top-k.** Truncating the sum caps the achievable entropy
  below ``ln(V)`` and turns a mode-collapse floor into a moving target.
* **``.float()`` upcast** before the softmax.
* **``probs = log_probs.exp()``, not a second ``softmax`` call.** This is not a
  micro-optimization to undo: deriving ``p`` from the same ``log p`` guarantees
  the two are mutually consistent. Calling ``softmax`` separately recomputes the
  normalizer and lets ``p`` and ``log p`` disagree in the last bits, which turns
  ``-(p * log p)`` into a sum of slightly inconsistent terms. Keep it.
* **Last-real-token by default**, via the one shared flip+argmax extractor in
  :mod:`actuator.sensors.base`.
* **Unweighted mean over the first 16 probes.** The count is explicit config
  (:attr:`PolicyEntropySensor.max_probes`, default 16) rather than a literal.
* **Which probe pool.** An entropy and an anchor loss can read different probe
  pools and produce same-looking scalars, so
  :attr:`PolicyEntropySensor.probe_pool` records which pool produced a reading.

**The NaN policy: a boundary guard at the sensor.** A non-finite entropy is
reported as a non-finite :class:`~actuator.sensors.base.Measurement` with
``meta["non_finite"] = True``, never as ``0.0``. WHY, same as
:mod:`actuator.sensors.drift`: an entropy of 0.0 is the signature of *total mode
collapse*, so substituting zero for "could not measure" would fire the entropy
floor exactly when the sensor is broken. Reporting non-finite lets the graph's
own ``actuator.core.graph.NonFinitePolicy.HOLD`` hold the stage and record it at
the stage boundary. Guarding at the sensor rather than downstream also means every
consumer inherits the guard instead of each re-deriving one.
"""

from __future__ import annotations

import math
from collections.abc import Mapping
from dataclasses import dataclass, field
from enum import Enum
from typing import Any

import torch
import torch.nn.functional as F

from actuator.sensors.base import Measurement, last_real_token_index, masked_token_mean
from actuator.sensors.kl import PaddingSide, validate_padding_side

__all__ = [
    "EntropyContext",
    "EntropyReduction",
    "PolicyEntropySensor",
    "policy_entropy",
    "token_entropy",
]


class EntropyReduction(str, Enum):
    """Which positions the entropy is averaged over. Chosen explicitly."""

    LAST_REAL_TOKEN = "last_real_token"
    """One position per sequence."""

    MASKED_ALL_TOKENS = "masked_all_tokens"
    """Every unpadded position, via the shared masked token mean."""


@dataclass(frozen=True)
class EntropyContext:
    """What :class:`PolicyEntropySensor` reads."""

    logits: torch.Tensor
    attention_mask: torch.Tensor


def token_entropy(logits: torch.Tensor, *, cast_fp32: bool = True) -> torch.Tensor:
    """Shannon entropy in **nats** at every position. Shape ``(...,)``.

    ``probs`` is derived from ``log_probs`` deliberately; see the module docstring.
    """
    values = logits.float() if cast_fp32 else logits
    log_probs = F.log_softmax(values, dim=-1)
    probs = log_probs.exp()
    return -(probs * log_probs).sum(-1)


def policy_entropy(
    logits: torch.Tensor,
    *,
    attention_mask: torch.Tensor,
    reduction: EntropyReduction,
    padding_side: PaddingSide | None = None,
    max_probes: int | None = None,
    cast_fp32: bool = True,
) -> torch.Tensor:
    """Mean policy entropy in nats over the selected positions.

    Differentiable, and non-finite values **propagate** — the boundary guard
    lives in :class:`PolicyEntropySensor`, not here, so a loss term built on this
    kernel is never handed a substituted number.

    Args:
        logits: ``(batch, seq, vocab)``.
        attention_mask: ``(batch, seq)``.
        reduction: :class:`EntropyReduction`. No default — an implicit
            last-real-token convention is exactly the sort of unstated choice
            this package exists to make visible.
        padding_side: required by ``LAST_REAL_TOKEN``; validated, never inferred.
        max_probes: keep only the first N rows of the batch before reducing.
            ``None`` keeps all.
        cast_fp32: upcast before the softmax.

    Raises:
        ValueError: on bad shapes, a missing padding side, or a declared padding
            side the mask contradicts.
    """
    if logits.dim() != 3:
        raise ValueError(f"expected (batch, seq, vocab) logits, got {tuple(logits.shape)}")
    if attention_mask.dim() != 2:
        raise ValueError(
            f"attention_mask must be (batch, seq), got {tuple(attention_mask.shape)}"
        )
    if logits.shape[:2] != attention_mask.shape:
        raise ValueError(
            f"logits {tuple(logits.shape[:2])} and attention_mask "
            f"{tuple(attention_mask.shape)} disagree on (batch, seq)"
        )

    if max_probes is not None:
        if max_probes < 1:
            raise ValueError(f"max_probes must be >= 1 or None, got {max_probes}")
        logits = logits[:max_probes]
        attention_mask = attention_mask[:max_probes]

    if reduction is EntropyReduction.LAST_REAL_TOKEN:
        if padding_side is None:
            raise ValueError(
                "EntropyReduction.LAST_REAL_TOKEN needs an explicit padding_side=; it "
                "is never inferred from the data (see the MaskPolicy docstring in "
                "actuator.sensors.kl)"
            )
        validate_padding_side(attention_mask, padding_side)
        idx = last_real_token_index(attention_mask)
        rows = torch.arange(attention_mask.shape[0], device=logits.device)
        selected = logits[rows, idx]
        return token_entropy(selected, cast_fp32=cast_fp32).mean()

    per_token = token_entropy(logits, cast_fp32=cast_fp32)
    return masked_token_mean(per_token, attention_mask)


@dataclass
class PolicyEntropySensor:
    """Policy entropy as a :class:`~actuator.sensors.base.Sensor`.

    Reports a **non-finite** ``Measurement`` when the entropy is not finite; it
    never substitutes ``0.0``. See the module docstring for the NaN policy and WHY.
    """

    reduction: EntropyReduction
    padding_side: PaddingSide | None = None
    max_probes: int | None = 16
    """How many probes the mean covers: the first N rows of the batch."""

    probe_pool: str = "monitoring"
    """Which probe pool produced this reading; recording it keeps readings from
    different pools separable."""

    name: str = "entropy"
    reduce: str = "mean"
    cast_fp32: bool = True
    meta_extra: Mapping[str, Any] = field(default_factory=dict)

    def measure(self, ctx: EntropyContext, step: int) -> Measurement:
        with torch.no_grad():
            value = float(
                policy_entropy(
                    ctx.logits,
                    attention_mask=ctx.attention_mask,
                    reduction=self.reduction,
                    padding_side=self.padding_side,
                    max_probes=self.max_probes,
                    cast_fp32=self.cast_fp32,
                ).item()
            )
            n_used = ctx.attention_mask.shape[0]
            if self.max_probes is not None:
                n_used = min(n_used, self.max_probes)

            selected: tuple[int, ...] = ()
            if self.reduction is EntropyReduction.LAST_REAL_TOKEN:
                idx = last_real_token_index(ctx.attention_mask[:n_used])
                selected = tuple(int(i) for i in idx.tolist())

        meta: dict[str, Any] = {
            "reduction": self.reduction.value,
            "units": "nats",
            "n_probes_used": int(n_used),
            "probe_pool": self.probe_pool,
            "padding_side": None if self.padding_side is None else self.padding_side.value,
            **dict(self.meta_extra),
        }
        if selected:
            meta["selected_index"] = selected
        if not math.isfinite(value):
            meta["non_finite"] = True
            meta["cause"] = (
                "non-finite logits or entropy; reported rather than replaced with "
                "0.0, which would be indistinguishable from total mode collapse"
            )
            value = float("nan")

        return Measurement(
            name=self.name,
            value=value,
            as_of_step=int(step),
            reduce=self.reduce,
            meta=meta,
        )
