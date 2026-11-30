"""The anchor tier: ``lambda * L_anchor`` folded into TRL's own loss tensor.

The callback tier (:mod:`actuator.adapters.trl.callback`) can do everything except
this. There is **no callback event between ``compute_loss`` and
``accelerator.backward``** — verified against the installed transformers 5.15.0,
where ``training_step`` is called at ``trainer.py:1759`` and the single
``self.accelerator.backward(loss)`` is the only consumer of the tensor it returns —
so an additive, *differentiated* term cannot be introduced from a callback at all.
It needs a subclass, and the subclass is deliberately thin. There is one
implementation, :class:`AnchorTier`, put in front of two of TRL's trainers the way
Axolotl composes its trainer mixins onto TRL's classes: :class:`ActuatorDPOTrainer`
on ``DPOTrainer`` and :class:`ActuatorSFTTrainer` on ``SFTTrainer``.

**Seams, read directly out of the installed TRL 1.14.2**
(every line number below was produced by a tool run against TRL 1.14.2's
``site-packages/trl/trainer/``):

* ``DPOTrainer.compute_loss(model, inputs, return_outputs=False,
  num_items_in_batch=None)`` — ``dpo_trainer.py:1783``. A dispatcher: under liger
  (``:1785-1795``) or not (``:1796``), the same eager ``_compute_loss``.
* ``_compute_loss`` — ``:1341``; its composition loop accumulates
  ``loss += per_sequence_loss.mean() * loss_weight`` (``:1632``) and returns
  ``(loss, outputs) if return_outputs else loss`` (``:1713``).
* ``SFTTrainer.compute_loss``, the same signature — ``sft_trainer.py:1795``; it
  returns ``(loss, outputs) if return_outputs else loss`` (``:1927``).

This module composes around the **public** ``compute_loss`` and never touches
``_compute_loss``. That is not fastidiousness: the 1.x rewrite deleted
``get_batch_loss_metrics`` and ``concatenated_forward`` outright, so private seams
here have a measured half-life.

**Why fold instead of a second backward.** transformers runs exactly one
``accelerator.backward`` per micro-batch, so a term added to the returned tensor
gets one *combined* backward: no DeepSpeed double-backward assertion, and
gradient-accumulation scaling is the trainer's (DPO sets
``model_accepts_loss_kwargs = False`` at ``dpo_trainer.py:960``, which hands
scaling to the parent: transformers divides the returned loss by the accumulation
steps, ``trainer.py:1951-1954``). SFT's loss is scaled by the model instead, over
the step's labelled tokens (``num_items_in_batch``), and transformers then does not
divide it (the same lines); there the term is divided by the accumulation steps
itself, so that on either trainer an optimizer step's loss carries
``lambda * drift`` once (:meth:`AnchorTier.compute_loss`). The dual *forward* stays;
the dual *backward* disappears.
A ``torch.autograd.grad`` + pre-seeded ``param.grad`` pattern is only needed when the
anchor gradients must be produced *outside* ``compute_loss``, and under ZeRO the sharded
grads make pre-seeding fragile — so it is not used here, and a test counts one backward
per optimizer step.

**Why the probe forward goes through the passed-in ``model``.** Under ZeRO-3/FSDP
the parameter-gather hooks live on the wrapper; calling an unwrapped module would
read sharded parameters. TRL documents this exact trap around its own liger
``_forward_redirection`` (``dpo_trainer.py:1786-1794``). The ``model`` argument the
trainer hands ``compute_loss`` is already the right object, so the anchor uses it.

**Where the frozen reference comes from.** A trainer holding a frozen reference model
(DPO's ``ref_model``, which TRL prepares at ``dpo_trainer.py:976``) is snapshotted on
it when the trainer is built. A LoRA (PEFT) model with no reference model is its own
reference with the adapter disabled, TRL's rule for exactly that case
(``dpo_trainer.py:919-925``; the forward at ``:1302-1312``, through
``trl/trainer/utils.py:1393-1395``, ``model.disable_adapter()``). The base weights of
such a model never train, so that forward is the untrained model at any step,
resumed runs included, and it runs through the same model the readings do: the same
device, autocast and kernels (Liger's, where the run applies them before training).
It is therefore snapshotted at the first measurement, once those are in place, and
kept for the run. It is taken without gradients, as TRL takes its reference; a part
that picks its kernel by whether a gradient is needed (bitsandbytes' 4-bit product,
the engine's fused LoRA functions) may compute the policy's probe forward with
another kernel than the reference's while lambda is not zero, which TRL's DPO
reference shares.

**What is *not* claimed.** This module is plumbing. Whether a capability anchor
preserves a capability is a question about a model that has one; this module's tests
(``tests/adapters/test_trl_trainers.py``) run on a 2.4M-parameter fixture, make no claim
about capability preservation, and say so.

Two choices this module makes, recorded with their WHY:

* **``measure_when_idle=True`` by default.** Skipping the probe forward entirely
  at ``lambda == 0`` would mean DeepSpeed never sees two graph shapes alternate.
  But a controller that cannot observe drift can never decide to
  *raise* lambda from zero, which is the entire adoption path: shadow, then guard,
  then active. So the default keeps measuring — under ``torch.no_grad``, so no
  graph is built and nothing alternates in the *backward* — and the
  skipping variant is one keyword away.
* **All hidden-state layers by default.** No particular layer selection has
  verifiable provenance, and inventing one would be a citation nobody
  ran a tool against. ``anchor_layers=`` takes a subset when a recipe wants one.
"""

from __future__ import annotations

import contextlib
import copy
import logging
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

import torch
from accelerate.utils import is_peft_model
from trl import DPOTrainer, SFTTrainer

from actuator.sensors.base import last_real_token_index
from actuator.sensors.drift import (
    DriftContext,
    DriftMetric,
    HiddenStateDriftSensor,
    ReferenceCache,
    hidden_state_drift,
)
from actuator.sensors.entropy import (
    EntropyContext,
    EntropyReduction,
    PolicyEntropySensor,
)
from actuator.sensors.loss import ProbeLossContext, ProbeLossSensor

logger = logging.getLogger(__name__)

__all__ = [
    "ActuatorDPOTrainer",
    "ActuatorSFTTrainer",
    "AnchorProbes",
    "AnchorState",
    "AnchorTier",
    "anchor_drift_signal",
    "anchor_entropy_signal",
    "anchor_loss_signal",
    "as_probe_major",
    "build_reference_cache",
    "eval_mode",
    "last_real_token_index",
    "probe_last_token_hidden",
    "probe_last_token_hidden_and_logits",
    "probe_logits",
]


@dataclass(frozen=True)
class AnchorProbes:
    """The frozen probe set. **Order is part of the contract.**

    :class:`~actuator.sensors.drift.ReferenceCache` indexes positionally — see that
    module. The consequence is what matters at this
    layer: a reordered probe set produces a plausible mean over wrong pairings with
    no error and no warning. ``ids`` exists for the audit record only; it never
    participates in lookup.
    """

    input_ids: torch.Tensor
    attention_mask: torch.Tensor
    ids: tuple[str, ...]

    def __post_init__(self) -> None:
        if self.input_ids.shape[:2] != self.attention_mask.shape[:2]:
            raise ValueError(
                f"input_ids {tuple(self.input_ids.shape)} and attention_mask "
                f"{tuple(self.attention_mask.shape)} disagree on (batch, seq)"
            )
        if len(self.ids) != int(self.input_ids.shape[0]):
            raise ValueError(
                f"{len(self.ids)} probe ids for {int(self.input_ids.shape[0])} probes; "
                f"indexing is positional and the two must line up"
            )

    @classmethod
    def from_texts(
        cls,
        texts: Sequence[str],
        tokenizer: Any,
        *,
        max_length: int = 64,
        ids: Sequence[str] | None = None,
    ) -> AnchorProbes:
        """Tokenize a fixed probe set. Padding side does not matter.

        :func:`~actuator.sensors.base.last_real_token_index` is flip+argmax, which
        is correct for left padding (the DPO probe convention), right padding, and
        any trailing-pad layout — so this does not force a padding side on a
        tokenizer that a run is also using for training.
        """
        texts = list(texts)
        if not texts:
            raise ValueError("an anchor needs at least one probe")
        # On a copy: a fast tokenizer keeps this call's truncation and padding on its
        # backend (transformers 5.15.1 `tokenization_utils_tokenizers.py:850-923`), and
        # the run's tokenizer is the one its export saves as `tokenizer.json`.
        enc = copy.deepcopy(tokenizer)(
            texts,
            return_tensors="pt",
            padding=True,
            truncation=True,
            max_length=max_length,
        )
        return cls(
            input_ids=enc["input_ids"],
            attention_mask=enc["attention_mask"],
            ids=tuple(ids) if ids is not None else tuple(texts),
        )

    def to(self, device: torch.device | str) -> AnchorProbes:
        return AnchorProbes(
            input_ids=self.input_ids.to(device),
            attention_mask=self.attention_mask.to(device),
            ids=self.ids,
        )

    def __len__(self) -> int:
        return int(self.input_ids.shape[0])


@dataclass
class AnchorState:
    """The live adapter state the ``anchor.lambda`` knob writes.

    :meth:`TRLHost._accessors <actuator.adapters.trl.host.TRLHost._accessors>` binds
    ``anchor.lambda`` to :attr:`lam` on this object, so a staged, slew-limited,
    ownership-checked write from the kernel lands here and the *next* forward reads
    it. Everything else on this dataclass is telemetry the receipt quotes.
    """

    lam: float = 0.0
    """The bound knob. Written by the contract at the control point."""

    lam_in_force: float = 0.0
    """The lambda the most recent forward actually used.

    Distinct from :attr:`lam` on purpose: the control point runs at
    ``on_step_end``, *after* the forward, so between the two they legitimately
    differ. Reporting :attr:`lam` as "what the loss used" would be off by one step
    in exactly the direction that makes a control loop look tighter than it is.
    """

    last_drift: float = float("nan")
    """The measured drift. ``nan`` until the first measurement — never ``0.0``,
    which is the signature of a *perfectly preserved* model."""

    last_entropy: float = float("nan")
    """Policy entropy in nats over the same probe forward the drift came from.

    Entropy is an override-select input (a mode-collapse floor), and the
    ``entropy_floor`` preset consumes it. Measured here
    rather than in a second forward because ``probe_last_token_hidden`` already
    asks the model for one and the logits come back from the same call — two
    sensors, one forward, which is the reason both
    readings can honestly carry the same ``as_of_step``.

    ``nan`` until measured, on the same principle as :attr:`last_drift`: a policy
    whose entropy has not been read is not a policy with zero entropy, and zero is
    exactly what a collapse looks like."""

    last_loss: float = float("nan")
    """The model's own loss on the frozen probes, from the same probe forward. ``nan`` until
    measured, on the same principle as :attr:`last_entropy`."""

    last_contribution: float = float("nan")
    last_per_probe: tuple[float, ...] = ()
    last_step: int = -1
    probe_forwards: int = 0
    """Forwards that built a graph (``lambda != 0``)."""

    measurements: int = 0
    reference_source: str = ""
    non_finite: bool = False

    def as_dict(self) -> dict[str, Any]:
        return {
            "lam": self.lam,
            "lam_in_force": self.lam_in_force,
            "last_drift": self.last_drift,
            "last_entropy": self.last_entropy,
            "last_loss": self.last_loss,
            "last_contribution": self.last_contribution,
            "last_per_probe": list(self.last_per_probe),
            "last_step": self.last_step,
            "probe_forwards": self.probe_forwards,
            "measurements": self.measurements,
            "reference_source": self.reference_source,
            "non_finite": self.non_finite,
        }


@contextlib.contextmanager
def eval_mode(module: Any):
    """Run a block with ``module`` in ``eval()``, restoring the previous flag.

    Every probe forward in this module runs inside it, so the reference snapshot
    and the per-step measurement are taken in the same mode.

    ``model.train(was_training)`` rather than ``model.train()`` because a probe
    taken during evaluation must not leave the model in training mode.
    """
    was_training = bool(module.training)
    module.eval()
    try:
        yield
    finally:
        module.train(was_training)


def probe_last_token_hidden(
    model: Any, probes: AnchorProbes, *, layers: Sequence[int] | None = None
) -> tuple[torch.Tensor, ...]:
    """Hidden states at each probe's last real token, **layer-major**.

    Returns one ``(n_probes, hidden)`` tensor per selected layer — the layout
    :class:`~actuator.sensors.drift.ReferenceCache` stores. The call goes through
    ``model.__call__`` rather than an inner module so ZeRO-3/FSDP gather hooks fire.

    **The caller is responsible for the mode**, and every caller in this module
    wraps it in :func:`eval_mode`. See :meth:`AnchorTier._anchor_term` for
    why that is mandatory.

    The last-real-token index comes from
    :func:`actuator.sensors.base.last_real_token_index` and is not reimplemented
    here: one extraction, so no copy of it can silently contradict another.

    **One mitigation is deliberately not used, recorded so its absence is a
    decision rather than an omission:** disabling gradient checkpointing around
    the probe forward and re-enabling it in a ``finally``, so the probe forward
    cannot conflict with the DPO forward's checkpointed graph. That hazard belongs
    to **reentrant** checkpointing;
    ``use_reentrant=False`` is the transformers default and does not have it.
    Reproducing the toggle would mean mutating a user's checkpointing config from
    inside a loss function on every step, which is a larger risk than the one it
    avoids on the default configuration. **Not measured under
    ``use_reentrant=True``.**
    """
    out = model(
        input_ids=probes.input_ids,
        attention_mask=probes.attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = out.hidden_states
    if hidden is None:  # pragma: no cover - configuration error, not a code path
        raise ValueError(
            "the model returned no hidden_states. The anchor measures hidden-state "
            "drift, so a model configured not to return them cannot be anchored."
        )
    chosen = tuple(range(len(hidden))) if layers is None else tuple(layers)
    device = hidden[0].device
    index = last_real_token_index(probes.attention_mask).to(device)
    rows = torch.arange(int(probes.input_ids.shape[0]), device=device)
    return tuple(hidden[i][rows, index] for i in chosen)


def as_probe_major(per_layer: Sequence[torch.Tensor]) -> list[list[torch.Tensor]]:
    """Layer-major ``(P, H)`` -> ``probe_hidden[probe][layer]`` of ``(1, H)``.

    The transpose :class:`~actuator.sensors.drift.DriftContext` documents as its
    input layout, taken from the Python type, which is the citation that cannot go stale.
    """
    n_probes = int(per_layer[0].shape[0])
    return [[layer[p : p + 1] for layer in per_layer] for p in range(n_probes)]


def build_reference_cache(
    model: Any,
    probes: AnchorProbes,
    *,
    layers: Sequence[int] | None = None,
    capture_hidden: bool = True,
    capture_logits: bool = False,
) -> ReferenceCache:
    """Snapshot the frozen reference on the probes, onto CPU. **The one snapshot.**

    ``ReferenceCache.from_hidden_states`` detaches and moves; this adds the two
    things a caller gets wrong: ``eval()`` around the forward (so dropout does not
    make the reference a sample rather than a snapshot) and restoring the module's
    previous training flag afterwards. Both live in :func:`eval_mode`, which the
    per-step measurement shares — two forwards in *different* modes would be a
    defect, and one helper is how they stay in the same one.

    **One builder for both kinds of reference, deliberately.**
    The distillation tier's reference is the frozen teacher's logits on the
    same frozen probes; every property that makes this snapshot trustworthy —
    ``eval()``, ``no_grad``, detached, CPU-resident, positional against
    ``probes.ids``, and a source named honestly by the caller — is identical, and
    a second builder would be a second place for them to be stated. So the
    axis is a pair of flags:

    * ``capture_hidden`` — the anchor's per-layer last-real-token states;
    * ``capture_logits`` — the full ``(probes, seq, vocab)`` logits.

    ``capture_hidden=False`` is not an optimisation detail: on a full vocabulary
    ``output_hidden_states=True`` is a real allocation, and a tier that never
    reads hidden states should not pay for them or carry them in its record.
    """
    if not capture_hidden and not capture_logits:
        raise ValueError(
            "build_reference_cache was asked to capture nothing. A snapshot with no "
            "tensors is a reference no sensor can read."
        )
    with eval_mode(model), torch.no_grad():
        if capture_hidden:
            per_layer, logits = probe_last_token_hidden_and_logits(
                model, probes, layers=layers
            )
        else:
            per_layer = ()
            logits = probe_logits(model, probes)
    return ReferenceCache.from_hidden_states(
        per_layer,
        probe_ids=probes.ids,
        logits=logits.detach() if capture_logits else None,
    )


def probe_logits(model: Any, probes: AnchorProbes) -> torch.Tensor:
    """The frozen probe batch's logits, with **no** hidden states requested.

    The distillation tier's probe forward. Kept beside
    :func:`probe_last_token_hidden_and_logits` rather than folded into it because
    the two ask the model for different things: that one needs
    ``output_hidden_states=True`` because drift *is* the hidden states, and this
    one must not, because on a 150k-token vocabulary the hidden-state tuple is an
    allocation nobody reads. Same probes, same mode discipline.
    """
    out = model(
        input_ids=probes.input_ids,
        attention_mask=probes.attention_mask,
        use_cache=False,
    )
    return out.logits


def probe_last_token_hidden_and_logits(
    model: Any, probes: AnchorProbes, *, layers: Sequence[int] | None = None
) -> tuple[tuple[torch.Tensor, ...], torch.Tensor]:
    """:func:`probe_last_token_hidden`, plus the logits from the **same** call.

    The forward already computes them — ``output_hidden_states=True`` does not
    suppress the LM head — so entropy costs a softmax rather than a second pass
    through the model. Returning them from one function is what keeps the two
    readings taken under the same mode, the same probes and the same step; two
    call sites drifting apart on any of those is how a "policy entropy" number
    ends up describing a different forward than the drift beside it.
    """
    out = model(
        input_ids=probes.input_ids,
        attention_mask=probes.attention_mask,
        output_hidden_states=True,
        use_cache=False,
    )
    hidden = out.hidden_states
    if hidden is None:  # pragma: no cover - configuration error, not a code path
        raise ValueError(
            "the model returned no hidden_states. The anchor measures hidden-state "
            "drift, so a model configured not to return them cannot be anchored."
        )
    chosen = tuple(range(len(hidden))) if layers is None else tuple(layers)
    device = hidden[0].device
    index = last_real_token_index(probes.attention_mask).to(device)
    rows = torch.arange(int(probes.input_ids.shape[0]), device=device)
    return tuple(hidden[i][rows, index] for i in chosen), out.logits


def anchor_entropy_signal(trainer: Any):
    """The host-signal reading for ``policy/entropy`` on an anchored trainer."""

    def fn(host: Any, step: int) -> float:
        return float(trainer.actuator_anchor.last_entropy)

    return fn


def anchor_loss_signal(trainer: Any):
    """The host-signal reading for ``probe/loss`` on an anchored trainer."""

    def fn(host: Any, step: int) -> float:
        return float(trainer.actuator_anchor.last_loss)

    return fn


def anchor_drift_signal(trainer: Any):
    """The host-signal reading for an anchored trainer's ``probe/drift``.

    The measurement happens inside ``compute_loss``, which is where the hidden
    states exist; this hands the value to the frame built at ``on_step_end`` in the
    same optimizer step, so nothing is stamped with a step it was not measured at.
    """

    def fn(host: Any, step: int) -> float:
        return float(trainer.actuator_anchor.last_drift)

    return fn


class AnchorTier:
    """``lambda * L_anchor`` on a TRL trainer: the one implementation both anchored
    trainers share, put in front of the trainer's class (``class
    ActuatorSFTTrainer(AnchorTier, SFTTrainer)``).

    Overrides exactly one method of the trainer, ``compute_loss``. Every other
    capability — the control law, the sensing, the guardrails, the audit — lives in
    the callback and the kernel, so this class stays small enough to re-verify
    against a TRL release by reading it. It reads what transformers' ``Trainer``
    holds: ``args``, ``model``, ``state``, ``accelerator``,
    ``model_accepts_loss_kwargs``, ``compute_loss_func`` and, in training,
    ``current_gradient_accumulation_steps``.

    Args:
        anchor_probes: the frozen probe set. Order is load-bearing
            (:class:`AnchorProbes`).
        anchor_lambda: the starting lambda. The contract owns it after that.
        anchor_metric: ``"mse"`` (default) or ``"cosine"`` — the two members of
            :class:`~actuator.sensors.drift.DriftMetric`, which is also where the
            provenance of the ``mse``-not-``l2`` naming lives.
        anchor_layers: which hidden-state layers to compare. ``None`` (default) is
            all of them, including the embedding output at index 0.
        anchor_measure_when_idle: keep measuring drift while ``lambda == 0``. See
            the module docstring for the trade.
        anchor_reference: ``"auto"`` (the frozen ``ref_model`` when the trainer has
            one; else, on a PEFT model, the same model with its adapter disabled; else
            the policy as it stands at construction), ``"ref_model"`` or
            ``"policy"``. The source is recorded in
            :attr:`AnchorState.reference_source` so a receipt never has to guess.
    """

    def __init__(
        self,
        *args: Any,
        anchor_probes: AnchorProbes,
        anchor_lambda: float = 0.0,
        anchor_metric: DriftMetric | str = DriftMetric.MSE,
        anchor_layers: Sequence[int] | None = None,
        anchor_measure_when_idle: bool = True,
        anchor_reference: str = "auto",
        anchor_signal_name: str = "probe/drift",
        measure_entropy: bool = False,
        measure_loss: bool = False,
        **kwargs: Any,
    ) -> None:
        super().__init__(*args, **kwargs)
        if anchor_reference not in ("auto", "ref_model", "policy"):
            raise ValueError(
                f"anchor_reference must be 'auto', 'ref_model' or 'policy', got "
                f"{anchor_reference!r}"
            )
        source_model, source_name = self._anchor_reference_model(anchor_reference)
        if source_model is not None and self.args.use_liger_kernel:
            raise ValueError(
                "use_liger_kernel=True with the anchor tier: its reference is snapshotted "
                "on stock kernels here, while transformers applies Liger inside train() "
                "(trainer.py:1391-1392), so every drift reading would compare Liger's "
                "kernels with stock ones, a floor at step 0 where the tier requires zero"
            )
        self.anchor_metric = DriftMetric(anchor_metric)
        self.anchor_measure_when_idle = bool(anchor_measure_when_idle)
        self.anchor_layers = None if anchor_layers is None else tuple(anchor_layers)
        self.anchor_signal_name = anchor_signal_name

        device = next((self.model if source_model is None else source_model).parameters()).device
        self.anchor_probes = anchor_probes.to(device)
        # Set by `_arm`: here from the reference model, or at the first measurement from the
        # model with its adapter disabled (`_anchor_reference_model`).
        self.anchor_reference: ReferenceCache | None = None
        self.anchor_sensor: HiddenStateDriftSensor | None = None
        # `policy/entropy` rides the anchor's own forward when a recipe asked for
        # it, and costs nothing when it did not -- so the sensor is constructed
        # only on request rather than measured-and-discarded.
        #
        # MASKED_ALL_TOKENS, not LAST_REAL_TOKEN, and the reason is a
        # property of THIS probe set: `AnchorProbes.from_texts` deliberately does
        # not force a padding side ("padding side does not matter" -- its own
        # docstring, because `last_real_token_index` is flip+argmax and handles
        # either), and it shares the run's training tokenizer, whose side the
        # trainer owns. `policy_entropy` REFUSES to infer a padding side for
        # LAST_REAL_TOKEN, correctly, so declaring one here would be this adapter
        # guessing on the sensor's behalf about a tokenizer it does not control. The
        # masked mean needs no such declaration: it reads every unpadded position,
        # which is well defined under either side.
        self.anchor_entropy_sensor = (
            PolicyEntropySensor(
                reduction=EntropyReduction.MASKED_ALL_TOKENS,
                max_probes=None,
                probe_pool="anchor",
                name="policy/entropy",
            )
            if measure_entropy
            else None
        )
        # `probe/loss` the same way: the model's own next-token loss on the probes, read off the
        # logits of the same forward, constructed only when the recipe declared it.
        self.anchor_loss_sensor = ProbeLossSensor(name="probe/loss") if measure_loss else None
        self.actuator_anchor = AnchorState(
            lam=float(anchor_lambda), reference_source=source_name
        )
        if source_model is not None:
            self._arm(
                build_reference_cache(source_model, self.anchor_probes, layers=self.anchor_layers)
            )

    def _anchor_reference_model(self, requested: str) -> tuple[Any, str]:
        """Which frozen model the cache is snapshotted from, named honestly; ``None`` for
        the model itself with its adapter disabled, snapshotted at the first measurement.

        ``precompute_ref_log_probs`` and the PEFT adapter-disable path leave
        ``ref_model is None`` (``dpo_trainer.py:920-925``), and ``SFTTrainer`` has none.
        On a PEFT model the reference is then that model with its adapter disabled,
        TRL's own rule (the module documentation). Otherwise, at construction the
        policy has not been stepped, so it *is* the reference — but that is only
        true here, and calling it ``ref_model`` in the record would be a lie a
        resumed run would inherit.
        """
        ref = getattr(self, "ref_model", None)
        if requested == "ref_model":
            if ref is None:
                raise ValueError(
                    "anchor_reference='ref_model' but this trainer has none: DPO skips "
                    "it for PEFT and for precompute_ref_log_probs "
                    "(dpo_trainer.py:920-925). Use anchor_reference='policy' to "
                    "snapshot the untrained policy instead, and know that that is what "
                    "the record will say."
                )
            return ref, "ref_model"
        if requested == "auto" and ref is None and is_peft_model(self.model):
            return None, "policy@adapter-disabled"
        if requested == "policy" or ref is None:
            return self.model, "policy@init"
        return ref, "ref_model"

    def _arm(self, reference: ReferenceCache) -> None:
        """Hold ``reference`` and build the drift sensor on it: once per trainer."""
        self.anchor_reference = reference
        if self.anchor_layers is None:
            self.anchor_layers = tuple(range(reference.n_layers))
        source = self.actuator_anchor.reference_source
        self.anchor_sensor = HiddenStateDriftSensor(
            reference=reference,
            metric=self.anchor_metric,
            name=self.anchor_signal_name,
            meta_extra={"reference_source": source},
        )
        logger.info(
            "anchor tier armed: %d probes x %d layers, metric=%s, reference=%s",
            reference.n_probes,
            reference.n_layers,
            self.anchor_metric.value,
            source,
        )

    def _reference_with_adapter_disabled(self, model: Any) -> ReferenceCache:
        """The reference snapshot from ``model`` (the one ``compute_loss`` is handed, so
        its wrappers, autocast and kernels are the readings') with its PEFT adapter
        disabled, as TRL computes a PEFT model's reference (``dpo_trainer.py:1302-1312``,
        ``model.disable_adapter()`` on the unwrapped model). :func:`build_reference_cache`
        supplies ``eval()`` and ``no_grad``."""
        with self.accelerator.unwrap_model(model).disable_adapter():
            return build_reference_cache(
                model, self._probes_for(model), layers=self.anchor_layers
            )

    # -- the seam -----------------------------------------------------------

    def compute_loss(  # type: ignore[override]
        self,
        model: Any,
        inputs: Mapping[str, Any],
        return_outputs: bool = False,
        num_items_in_batch: Any = None,
    ) -> Any:
        """The trainer's own ``compute_loss`` (``DPOTrainer``'s at ``dpo_trainer.py:1783``,
        ``SFTTrainer``'s at ``sft_trainer.py:1795``) plus the anchor.

        The term is added to the tensor before it is returned, so it reaches the
        trainer's one ``accelerator.backward`` in the same graph as the method's
        loss. Where transformers divides that loss by the accumulation steps (a model
        that takes no loss arguments, DPO's included, and no ``compute_loss_func``:
        ``trainer.py:1951-1954``), the term is divided with it. Where it does not, the
        loss being already scaled over the step's labelled tokens (SFT's,
        ``num_items_in_batch``), the term is divided by the step's micro-batch count
        here, by that same condition, so a step's micro-batches, which share one set of
        weights and so one drift, add ``lambda * drift`` once, as on DPO.
        :attr:`AnchorState.last_contribution` records that per-step term.
        """
        out = super().compute_loss(
            model,
            inputs,
            return_outputs=return_outputs,
            num_items_in_batch=num_items_in_batch,
        )
        loss, extras = (out[0], out[1:]) if isinstance(out, tuple) else (out, ())
        term = self._anchor_term(model)
        if term is not None:
            trainer_divides = (
                not self.model_accepts_loss_kwargs or num_items_in_batch is None
            ) and self.compute_loss_func is None
            if not trainer_divides:
                term = term / self.current_gradient_accumulation_steps
            loss = loss + term
        return (loss, *extras) if extras else loss

    def _probes_for(self, model: Any) -> AnchorProbes:
        """The probes, on whatever device the model is on *now*.

        ``__init__`` places them beside the reference model, but ``accelerate``
        moves the policy during ``train()`` and a resumed or device-mapped run can
        land somewhere else again. Re-checking costs one iterator step; getting it
        wrong costs a device-mismatch traceback from inside the loss.
        """
        device = next(model.parameters()).device
        if self.anchor_probes.input_ids.device != device:
            self.anchor_probes = self.anchor_probes.to(device)
        return self.anchor_probes

    def _anchor_term(self, model: Any) -> torch.Tensor | None:
        """Measure drift, and return ``lambda * drift`` when there is one to add.

        Returns ``None`` — rather than a zero tensor — when nothing should be
        added. A ``0.0 * drift`` term would still build the probe graph and would
        still be indistinguishable, in the record, from a perfectly preserved
        model.

        **The probe forward runs under ``eval()``**, restoring the previous flag
        (:func:`eval_mode`). The reference cache is snapshotted under ``eval()``
        for a reason its own docstring states — *"so dropout does not make the
        reference a sample rather than a snapshot"* — so the per-step measurement
        is too. A measurement taken in **train** mode against it would look right on
        the test fixture (tiny-Qwen2 ships ``attention_dropout: 0.0`` and zero
        ``Dropout`` modules), and on any model with dropout turned on for
        fine-tuning it would be a silent correctness defect:

        * at step 0 the policy **is** the reference, so drift must be zero. Under
          dropout it is instead a stochastic **noise floor**, and
          ``test_the_anchor_term_is_exactly_lambda_times_the_drift_it_measured``'s
          invariant would fire pointing at the cache, which is not what is
          wrong;
        * the PI in ``examples/anchored_dpo.py`` and ``_anchor_recipe`` targets
          ``setpoint = 1e-4``. A floor above that is **unreachable**, so the
          integrator winds up and lambda saturates at ``bounds[1] = 5.0``: a large
          constant preservation penalty that no amount of preservation can
          relieve;
        * ``k_p = 40.0`` then amplifies dropout noise straight into the loss
          weight, and the PV a controller regulates is a random variable whose
          variance nobody declared.

        **One forward for the gradient and the sensor, deliberately.** This module
        takes **one** forward and uses it for both the differentiable anchor term
        and the drift sensor, so it cannot run the first in train mode and the
        second in ``eval()`` — and the sensor convention wins, because the
        alternative is a measurement whose reference and observation were taken
        under different noise models. What is lost is
        the gradient through the dropout-active graph; what is gained is that
        ``drift == 0`` at step 0 means the policy has not moved, which is the only
        reading the control loop can act on.
        """
        anchor = self.actuator_anchor
        if not self.model.training:
            # ``compute_loss`` is also the evaluation path (``dpo_trainer.py:1824-1831``;
            # transformers' ``prediction_step``, ``trainer.py:2998-3002``, for SFT). An
            # anchor folded into an eval loss would give two different quantities the
            # same name.
            return None

        lam = float(anchor.lam)
        anchor.lam_in_force = lam
        anchor.last_step = int(self.state.global_step)
        differentiable = lam != 0.0
        if not differentiable and not self.anchor_measure_when_idle:
            anchor.last_contribution = 0.0
            return None

        if self.anchor_reference is None:
            # The model with its adapter disabled, snapshotted once, here, where the
            # readings' wrappers, autocast and kernels are in place (the module
            # documentation, "Where the frozen reference comes from").
            self._arm(self._reference_with_adapter_disabled(model))

        grad_context = contextlib.nullcontext() if differentiable else torch.no_grad()
        # ``eval_mode`` around BOTH uses of this forward, matching the mode the
        # reference cache was snapshotted in. See the method docstring.
        with eval_mode(model), grad_context:
            probes = self._probes_for(model)
            per_layer, logits = probe_last_token_hidden_and_logits(
                model, probes, layers=self.anchor_layers
            )
            probe_major = as_probe_major(per_layer)

            measurement = self.anchor_sensor.measure(
                DriftContext(
                    probe_hidden=[[t.detach() for t in probe] for probe in probe_major]
                ),
                anchor.last_step,
            )
            # Second sensor, same forward. `entropy_sensor` is None unless the
            # recipe declared `policy/entropy`, so a run that does not consume it
            # does not pay the softmax -- and one that does gets a reading taken
            # under the same mode, on the same probes, at the same step as the
            # drift beside it.
            if self.anchor_entropy_sensor is not None:
                anchor.last_entropy = float(
                    self.anchor_entropy_sensor.measure(
                        EntropyContext(
                            logits=logits.detach(),
                            attention_mask=probes.attention_mask,
                        ),
                        anchor.last_step,
                    ).value
                )
            # Third sensor, same forward, the same way: kept as it is read, a non-finite loss
            # included, since substituting a number would hide a broken model from the loop.
            if self.anchor_loss_sensor is not None:
                anchor.last_loss = float(
                    self.anchor_loss_sensor.measure(
                        ProbeLossContext(
                            logits=logits.detach(),
                            input_ids=probes.input_ids,
                            attention_mask=probes.attention_mask,
                        ),
                        anchor.last_step,
                    ).value
                )
        anchor.last_drift = float(measurement.value)
        anchor.last_per_probe = tuple(measurement.meta.get("per_probe", ()))
        anchor.non_finite = bool(measurement.meta.get("non_finite", False))
        anchor.measurements += 1

        if not differentiable:
            anchor.last_contribution = 0.0
            return None

        # The differentiable path recomputes from the *same* hidden states rather
        # than reusing the sensor's number: the sensor's job is a detached
        # Measurement with its per-probe attribution, and reading a float back into
        # a graph is not possible. The arithmetic is elementwise on ``(1, hidden)``
        # tensors, so the second pass costs nothing next to the forward.
        #
        # Non-finite values propagate here, deliberately. ``hidden_state_drift``
        # documents that policy; the reason
        # it binds at this layer too is that substituting 0.0 on a *preservation*
        # loss makes a broken sensor and a flawless run produce byte-identical
        # records.
        result = hidden_state_drift(
            probe_major, self.anchor_reference, metric=self.anchor_metric
        )
        term = result.value * lam
        anchor.last_contribution = float(term.detach())
        anchor.probe_forwards += 1
        return term


class ActuatorDPOTrainer(AnchorTier, DPOTrainer):
    """``DPOTrainer`` plus ``lambda * L_anchor`` (:class:`AnchorTier`), and nothing else.

    The appliance builds it on full weights with the frozen reference model it loads
    (``appliance._dpo``), so its reference is snapshotted on that model when it is
    built."""


class ActuatorSFTTrainer(AnchorTier, SFTTrainer):
    """``SFTTrainer`` plus ``lambda * L_anchor`` (:class:`AnchorTier`), and nothing else.

    ``SFTTrainer`` holds no reference model, so on the LoRA adapter the appliance
    builds it with (``appliance._sft``) the reference is the same model with its
    adapter disabled, snapshotted at the first measurement (the module
    documentation); on full weights it would be the policy as it stands when built
    (``policy@init``)."""
