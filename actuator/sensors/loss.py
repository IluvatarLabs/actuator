"""The model's own next-token loss on the frozen probes, from the logits of the probe forward.

The kernel::

    labels = input_ids.masked_fill(attention_mask == 0, -100)
    loss = F.cross_entropy(
        logits[:, :-1].float().reshape(-1, vocab), labels[:, 1:].reshape(-1), ignore_index=-100
    )

which is transformers' own causal language-model loss for those labels (``ForCausalLMLoss``,
``transformers/loss/loss_utils.py:49-71`` at 5.15.1, through ``fixed_cross_entropy``,
``:32-46``): the logits upcast to float32, each position scored against the token after it, a
padded token never a target, one mean over every target token of the batch.

**Load-bearing details, and why each one is.**

* **Nats.** ``F.cross_entropy`` takes a natural log, as transformers' loss does; a setpoint
  resolved against this reading is in the same unit as the loss a user reads in a trainer's log.
* **``.float()`` upcast** before the softmax, as ``ForCausalLMLoss`` does first.
* **Real tokens only, by the attention mask.** A padded token is never a target. Under left
  padding the first real token of a probe is scored from the position before it, exactly as
  transformers' own loss scores labels with padding ignored.
* **One mean over the batch's target tokens**, transformers' ``"mean"`` reduction, not a mean
  of per-probe means, so a longer probe weighs more. Changing the reduction changes the PV, and
  gains identified against one do not carry to another.

**The NaN policy, as** :mod:`actuator.sensors.entropy` **has it.** A non-finite loss is
reported as a non-finite :class:`~actuator.sensors.base.Measurement` with
``meta["non_finite"] = True``, never as a number. A batch with no target token (every probe
one token long) has no loss, and is reported the same way: ``0.0`` would read as a model that
predicts every probe token with certainty, which is the reading a capability loop would trust
most.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Any

import torch
import torch.nn.functional as F

from actuator.sensors.base import Measurement

__all__ = ["ProbeLossContext", "ProbeLossSensor"]

_IGNORE = -100
"""transformers' and torch's ``ignore_index``: a label that is never a target."""


@dataclass(frozen=True)
class ProbeLossContext:
    """What :class:`ProbeLossSensor` reads: the frozen probes' tokens and the logits the model
    being trained gives on them."""

    logits: torch.Tensor
    input_ids: torch.Tensor
    attention_mask: torch.Tensor


@dataclass
class ProbeLossSensor:
    """The model's own next-token loss on the frozen probes, as a
    :class:`~actuator.sensors.base.Sensor`: mean cross-entropy over the probes' real tokens.

    Reports a **non-finite** ``Measurement`` when the loss is not finite or there is no token to
    score; it never substitutes a number. See the module docstring for the kernel and WHY."""

    name: str = "loss"

    def measure(self, ctx: ProbeLossContext, step: int) -> Measurement:
        logits, input_ids, mask = ctx.logits, ctx.input_ids, ctx.attention_mask
        if logits.dim() != 3 or input_ids.dim() != 2 or logits.shape[:2] != input_ids.shape:
            raise ValueError(
                f"expected (batch, seq, vocab) logits over (batch, seq) input_ids, got "
                f"{tuple(logits.shape)} and {tuple(input_ids.shape)}"
            )
        if mask.shape != input_ids.shape:
            raise ValueError(
                f"attention_mask {tuple(mask.shape)} and input_ids {tuple(input_ids.shape)} "
                f"disagree"
            )
        with torch.no_grad():
            labels = input_ids.masked_fill(mask == 0, _IGNORE)[:, 1:].to(logits.device)
            targets = int((labels != _IGNORE).sum().item())
            value = float(
                F.cross_entropy(
                    logits[:, :-1].float().reshape(-1, logits.shape[-1]),
                    labels.reshape(-1),
                    ignore_index=_IGNORE,
                ).item()
            )

        meta: dict[str, Any] = {
            "units": "nats",
            "n_probes_used": int(input_ids.shape[0]),
            "n_target_tokens": targets,
        }
        if not targets or not math.isfinite(value):
            meta["non_finite"] = True
            meta["cause"] = (
                "no probe has a token after its first, so there is no next token to score; "
                "reported rather than replaced with 0.0, which would read as a perfect model"
                if not targets
                else "non-finite logits or loss; reported rather than replaced with a number"
            )
            value = float("nan")

        return Measurement(name=self.name, value=value, as_of_step=int(step), meta=meta)
