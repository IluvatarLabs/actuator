"""The single sanctioned masked-KL kernel.

One masked-KL kernel with an explicit ``MaskPolicy``, instead of divergent
implementations. This module is that kernel.

**WHY one kernel.** The hazard is not a KL bug but a KL *ambiguity*: several
functions all named some variant of "probe KL" can compute different numbers from
the same inputs, with nothing in the code saying which one a given result came
from.

The collapse is not "pick the right one" — every convention below is correct for
*some* caller. It is "make the choice explicit and auditable", which is why
:class:`MaskPolicy` is a required argument with no default.

**The T² divergence.** A probe-KL kernel may or may not multiply its result by
``T**2``, and both kinds get called "probe KL". They agree only at ``T == 1``, so
with the temperature at its default of ``1.0`` the difference stays latent until
someone changes the temperature. It is the explicit ``t_squared`` switch here.

**The second divergence, which is arguably the larger one.** Two probe-KL kernels
can also disagree about *which positions count*: one masks on
``attention_mask[..., 1:]``, another on ``labels != ignore_index``. Unlike the T² one,
this bites at any temperature the moment labels are masked for a reason other
than padding — prompt masking being the ordinary case. Here they are
:attr:`MaskPolicy.SHIFTED_ATTENTION` and :attr:`MaskPolicy.LABELS_IGNORE_INDEX`,
which cannot be confused for one another.

**Direction.** ``F.kl_div(log_s, log_t, log_target=True)`` computes
``KL(target || input)`` = ``KL(teacher || student)`` = **KL(reference ‖ policy)**.
It is the default here, and it is named: the arguments are ``reference_logits`` and
``policy_logits``, not ``teacher``/``student``, because Actuator is not only a
distillation system — the same kernel serves a frozen-reference anchor, a
trainer-vs-inference mismatch probe, and a distillation loss.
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

__all__ = [
    "IGNORE_INDEX",
    "KLDirection",
    "MaskPolicy",
    "PaddingSide",
    "ProbeKLContext",
    "ProbeKLSensor",
    "masked_kl",
    "validate_padding_side",
]

IGNORE_INDEX = -100
"""The label-mask sentinel, which is also the Hugging Face default."""


class MaskPolicy(str, Enum):
    """Which positions count. Exactly six, one per convention."""

    SHIFTED_ATTENTION = "shifted_attention"
    """``attention_mask[..., 1:]`` paired with ``logits[..., :-1, :]``.

    The next-token convention.
    """

    LABELS_IGNORE_INDEX = "labels_ignore_index"
    """``labels != IGNORE_INDEX``, applied to whatever frame the caller passes.

    This policy chooses the mask **source** (labels, not attention). It does not
    choose the **frame**, and labels-masked kernels disagree about the frame — so
    read this before assuming which number you are getting.

    * One kind masks the labels it is given, unshifted: **the caller pre-shifts**.
    * Another kind **shifts internally**::

          s_logits = out_s.logits[..., :-1, :].contiguous()
          t_logits = out_t.logits[..., :-1, :].contiguous()
          shift_labels = labels[..., 1:].contiguous()

      and masks the shifted labels.

    This policy is the first kind. **To match an internally shifting kernel you must
    pre-shift**: pass ``logits[..., :-1, :]`` and ``labels[..., 1:]``. Handing this
    policy raw logits and raw labels does not match it and does not error — it
    returns a different number, over a frame that includes the last position, which
    has no label to predict. The sign and size of the error depend on the batch —
    which is worse than a fixed bias, not better. With the pre-shift this policy
    counts the same positions as the internally shifting kind.
    """

    FLAT_ATTENTION_UNSHIFTED = "flat_attention_unshifted"
    """``attention_mask.reshape(-1)``, no shift. Differs from
    :attr:`SHIFTED_ATTENTION` by one position of alignment, which is exactly the
    kind of difference that is invisible in a scalar and changes the number.
    """

    NONE = "none"
    """Every ``B*T`` position counts, padding included.

    The convention of a KL averaged over padding. It is an explicit opt-in, since on
    a heavily padded batch it mostly measures pad.
    """

    LAST_REAL_TOKEN = "last_real_token"
    """One position per sequence, via :func:`~actuator.sensors.base.last_real_token_index`.

    **Takes an explicit padding side and never infers one.** There are two
    incompatible last-real-token extractors: ``mask.sum(dim=1)`` (right-pad only —
    under left padding it selects a *pad* position) and flip+argmax, which is
    correct for both. The flip+argmax form is the one in ``base.py`` and the one
    used here; the declared side is *validated* against the mask so a caller who
    believes something false about their batch is told so, rather than quietly
    getting the other convention's answer.
    """

    MEAN_POOL_LOGITS = "mean_pool_logits"
    """Pool logits under the mask **before** softmax.

    Pooling before vs. after the softmax are different numbers, not different
    spellings: the softmax is not linear, so ``softmax(mean(x)) != mean(softmax(x))``.

    **Two limits.** :func:`masked_kl` requires the two sides to be the same shape
    and pools both under the single ``attention_mask``, which is correct for the
    probe/anchor case (one batch through two models) and cannot express ragged
    student/teacher lengths (two masks) at all. And this module uses the log-target
    form of ``F.kl_div`` throughout: a kernel that calls ``F.kl_div(log_probs,
    probs)`` without ``log_target=True`` computes the same divergence
    mathematically, not bit-identically.
    """


class KLDirection(str, Enum):
    """Which way the divergence runs. Asymmetric, so this is not cosmetic."""

    REFERENCE_TO_POLICY = "reference_to_policy"
    """``KL(reference ‖ policy)``. The default."""

    POLICY_TO_REFERENCE = "policy_to_reference"
    """``KL(policy ‖ reference)``. Mode-seeking rather than mass-covering."""


class PaddingSide(str, Enum):
    LEFT = "left"
    RIGHT = "right"


@dataclass(frozen=True)
class ProbeKLContext:
    """What :class:`ProbeKLSensor` reads.

    A typed context rather than a loose mapping: the contract types the pull
    closure's argument as ``Any`` (``SignalSpec.fn`` in ``actuator/contract/signals.py``)
    and nothing in the repo establishes a shape, so this declares one explicitly
    instead of guessing at a host's attribute names.
    """

    reference_logits: torch.Tensor
    policy_logits: torch.Tensor
    attention_mask: torch.Tensor | None = None
    labels: torch.Tensor | None = None


# ---------------------------------------------------------------------------
# Validation helpers
# ---------------------------------------------------------------------------


def _require(value: torch.Tensor | None, what: str, policy: MaskPolicy) -> torch.Tensor:
    if value is None:
        raise ValueError(f"MaskPolicy.{policy.name} needs {what}=, which was not supplied")
    return value


def validate_padding_side(attention_mask: torch.Tensor, side: PaddingSide) -> None:
    """Check the pads really are where the caller says they are.

    WHY validate rather than infer: an unstated padding side is how two
    incompatible extractors come about. A declaration that is never checked is a
    comment; a declaration that is checked is a contract. Interior gaps
    (``1 0 1``) fail both sides, which is correct — neither convention is
    meaningful on them.
    """
    m = attention_mask.to(torch.int64)
    if side is PaddingSide.LEFT:
        # zeros then ones: non-decreasing along the sequence.
        ok = bool((m[:, 1:] >= m[:, :-1]).all())
    else:
        # ones then zeros: non-increasing along the sequence.
        ok = bool((m[:, 1:] <= m[:, :-1]).all())
    if not ok:
        raise ValueError(
            f"padding_side={side.value!r} was declared, but the attention_mask is not "
            f"padded on that side. Actuator validates the declaration instead of "
            f"inferring it: a right-pad and a left-pad last-real-token extractor "
            f"select different positions, and the contradiction is silent."
        )


# ---------------------------------------------------------------------------
# Position selection
# ---------------------------------------------------------------------------


def _select(
    reference: torch.Tensor,
    policy: torch.Tensor,
    *,
    mask_policy: MaskPolicy,
    attention_mask: torch.Tensor | None,
    labels: torch.Tensor | None,
    padding_side: PaddingSide | None,
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    """Reduce to ``(reference (N, V), policy (N, V), mask (N,))``.

    Every policy funnels into the same masked mean afterwards, so the only thing
    that varies between conventions is what lands in ``N`` — which is precisely
    the thing to keep explicit.
    """
    vocab = reference.shape[-1]

    if mask_policy is MaskPolicy.SHIFTED_ATTENTION:
        am = _require(attention_mask, "attention_mask", mask_policy)
        ref = reference[..., :-1, :].contiguous().reshape(-1, vocab)
        pol = policy[..., :-1, :].contiguous().reshape(-1, vocab)
        mask = am[..., 1:].contiguous().reshape(-1)
        return ref, pol, mask

    if mask_policy is MaskPolicy.LABELS_IGNORE_INDEX:
        lb = _require(labels, "labels", mask_policy)
        ref = reference.reshape(-1, vocab)
        pol = policy.reshape(-1, vocab)
        mask = (lb.reshape(-1) != IGNORE_INDEX)
        return ref, pol, mask

    if mask_policy is MaskPolicy.FLAT_ATTENTION_UNSHIFTED:
        am = _require(attention_mask, "attention_mask", mask_policy)
        return reference.reshape(-1, vocab), policy.reshape(-1, vocab), am.reshape(-1)

    if mask_policy is MaskPolicy.NONE:
        ref = reference.reshape(-1, vocab)
        pol = policy.reshape(-1, vocab)
        return ref, pol, torch.ones(ref.shape[0], device=ref.device)

    if mask_policy is MaskPolicy.LAST_REAL_TOKEN:
        am = _require(attention_mask, "attention_mask", mask_policy)
        if padding_side is None:
            raise ValueError(
                "MaskPolicy.LAST_REAL_TOKEN needs an explicit padding_side=; it is "
                "never inferred from the data (see the MaskPolicy docstring)"
            )
        validate_padding_side(am, padding_side)
        idx = last_real_token_index(am)
        rows = torch.arange(am.shape[0], device=reference.device)
        ref = reference[rows, idx]
        pol = policy[rows, idx]
        return ref, pol, torch.ones(ref.shape[0], device=ref.device)

    if mask_policy is MaskPolicy.MEAN_POOL_LOGITS:
        am = _require(attention_mask, "attention_mask", mask_policy)
        m = am.unsqueeze(-1).to(reference.dtype)
        denominator = m.sum(dim=1).clamp(min=1)
        ref = (reference * m).sum(dim=1) / denominator
        pol = (policy * m).sum(dim=1) / denominator
        return ref, pol, torch.ones(ref.shape[0], device=ref.device)

    raise ValueError(f"unhandled MaskPolicy {mask_policy!r}")


def _divergence(
    log_reference: torch.Tensor,
    log_policy: torch.Tensor,
    *,
    direction: KLDirection,
    symmetric: bool,
) -> torch.Tensor:
    """Per-position KL, summed over the vocabulary.

    ``F.kl_div(input, target, log_target=True)`` is ``exp(target) * (target - input)``
    pointwise (the formula torch 2.13.0 documents for ``KLDivLoss``,
    ``nn/modules/loss.py:488``). With ``target = log q`` and ``input = log p``, summed
    over the vocabulary, that is ``sum(q * (log q - log p))`` = ``KL(q ‖ p)``. So
    ``kl_div(log_policy, log_reference)`` is ``KL(reference ‖ policy)``: the direction
    follows from that definition, not from the argument names, which are the easiest
    thing in torch to get backwards.
    """
    forward = F.kl_div(log_policy, log_reference, log_target=True, reduction="none").sum(-1)
    if symmetric:
        reverse = F.kl_div(log_reference, log_policy, log_target=True, reduction="none").sum(-1)
        return 0.5 * (forward + reverse)
    if direction is KLDirection.REFERENCE_TO_POLICY:
        return forward
    return F.kl_div(log_reference, log_policy, log_target=True, reduction="none").sum(-1)


def masked_kl(
    reference_logits: torch.Tensor,
    policy_logits: torch.Tensor,
    *,
    mask_policy: MaskPolicy,
    t_squared: bool,
    attention_mask: torch.Tensor | None = None,
    labels: torch.Tensor | None = None,
    padding_side: PaddingSide | None = None,
    temperature: float = 1.0,
    symmetric: bool = False,
    cast_fp32: bool = True,
    direction: KLDirection = KLDirection.REFERENCE_TO_POLICY,
) -> torch.Tensor:
    """Masked KL divergence between a reference and a policy distribution.

    Returns a differentiable scalar tensor. Gradients reach ``policy_logits``;
    detach ``reference_logits`` at the call site if the reference is frozen (this
    kernel deliberately does not detach for you — an anchor loss that silently
    stopped the gradient would be the same class of lie as a silent zero).

    ``t_squared`` has **no default on purpose.** It is the T² divergence
    documented in the module docstring, and a default would let a caller get one
    of the two disagreeing conventions without ever choosing which.

    Args:
        reference_logits: ``(batch, seq, vocab)``. The distribution being matched.
        policy_logits: same shape. The distribution being trained.
        mask_policy: which positions count. See :class:`MaskPolicy`.
        t_squared: multiply the result by ``temperature ** 2``. Required.
        attention_mask: ``(batch, seq)``. Needed by every policy except
            ``LABELS_IGNORE_INDEX`` and ``NONE``.
        labels: ``(batch, seq)``. Needed by ``LABELS_IGNORE_INDEX``.
        padding_side: required by ``LAST_REAL_TOKEN``; validated, never inferred.
        temperature: softmax temperature ``T``. Must be > 0.
        symmetric: return ``0.5 * (KL(p‖q) + KL(q‖p))``.
        cast_fp32: upcast before the softmax (``.float()``); keeping it a switch
            makes the bf16 path expressible rather than silently unavailable.
        direction: which way the divergence runs when ``symmetric`` is False.

    Raises:
        ValueError: on shape mismatch, non-positive temperature, a missing tensor
            the policy requires, or a padding side that the mask contradicts.
    """
    if reference_logits.shape != policy_logits.shape:
        raise ValueError(
            f"reference_logits and policy_logits must have the same shape, got "
            f"{tuple(reference_logits.shape)} and {tuple(policy_logits.shape)}"
        )
    if reference_logits.dim() != 3:
        raise ValueError(
            f"expected (batch, seq, vocab) logits, got {tuple(reference_logits.shape)}"
        )
    if not temperature > 0:
        raise ValueError(f"temperature must be > 0, got {temperature}")

    reference = reference_logits.float() if cast_fp32 else reference_logits
    policy = policy_logits.float() if cast_fp32 else policy_logits

    ref, pol, mask = _select(
        reference,
        policy,
        mask_policy=mask_policy,
        attention_mask=attention_mask,
        labels=labels,
        padding_side=padding_side,
    )

    t = float(temperature)
    log_reference = F.log_softmax(ref / t, dim=-1)
    log_policy = F.log_softmax(pol / t, dim=-1)
    per_position = _divergence(
        log_reference, log_policy, direction=direction, symmetric=symmetric
    )

    value = masked_token_mean(per_position, mask)
    if t_squared:
        value = value * (t * t)
    return value


@dataclass
class ProbeKLSensor:
    """KL(reference‖policy) on a frozen probe batch, as a :class:`~actuator.sensors.base.Sensor`.

    The detached twin of :func:`masked_kl`. Two methods, each with its own copy of
    the arithmetic, can drift apart; here there is one kernel and two entry points,
    so they cannot.
    """

    mask_policy: MaskPolicy
    t_squared: bool
    name: str = "probe.kl"
    temperature: float = 1.0
    symmetric: bool = False
    cast_fp32: bool = True
    direction: KLDirection = KLDirection.REFERENCE_TO_POLICY
    padding_side: PaddingSide | None = None
    reduce: str = "mean"
    meta_extra: Mapping[str, Any] = field(default_factory=dict)

    def measure(self, ctx: ProbeKLContext, step: int) -> Measurement:
        """Compute the probe KL under ``no_grad`` and stamp it with ``step``."""
        with torch.no_grad():
            value = masked_kl(
                ctx.reference_logits,
                ctx.policy_logits,
                mask_policy=self.mask_policy,
                t_squared=self.t_squared,
                attention_mask=ctx.attention_mask,
                labels=ctx.labels,
                padding_side=self.padding_side,
                temperature=self.temperature,
                symmetric=self.symmetric,
                cast_fp32=self.cast_fp32,
                direction=self.direction,
            )
        return self.measurement_of(value, step)

    def measurement_of(self, value: torch.Tensor | float, step: int) -> Measurement:
        """Stamp an **already-computed** KL as this sensor's Measurement.

        The entry point for a caller that needs the *differentiable* value in a
        loss and the *detached* value on a frame — which is every anchored
        trainer. Computing the same divergence twice would be two derivations of
        one number: they would agree today, and the module docstring catalogues
        pairs of kernels that agreed until they did not.
        ``measure`` is this method with a ``no_grad`` computation in front of
        it, so the meta, the direction record and the non-finite policy have one
        home.
        """
        scalar = float(value.item()) if isinstance(value, torch.Tensor) else float(value)
        meta: dict[str, Any] = {
            "mask_policy": self.mask_policy.value,
            "direction": self.direction.value,
            "temperature": self.temperature,
            "t_squared": self.t_squared,
            "symmetric": self.symmetric,
            **dict(self.meta_extra),
        }
        # No substitution: a non-finite KL is reported as itself and flagged, so
        # the graph's NonFinitePolicy.HOLD is what decides what happens next.
        if not math.isfinite(scalar):
            meta["non_finite"] = True
            meta["cause"] = "non-finite logits or divergence"
        return Measurement(
            name=self.name,
            value=scalar,
            as_of_step=int(step),
            reduce=self.reduce,
            meta=meta,
        )

