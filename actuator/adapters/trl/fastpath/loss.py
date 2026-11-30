"""SFT's cross-entropy with the hidden states' gradient computed in the forward (the ``fused_loss`` part).

TRL 1.14.2's ``SFTTrainer`` computes SFT's default loss, ``loss_type="chunked_nll"``, in a forward
it puts on the causal LM when the trainer is built (``trl/trainer/sft_trainer.py:236-388``,
``:1340-1361``): it runs the decoder stack, gathers the positions whose label is not -100, and
projects them through the output head 256 at a time, each chunk under gradient checkpointing, so
the backward computes every chunk's logits again before the head's backward product
(``:122-233``). :func:`install` replaces that forward, on the same object, with one that runs the
decoder stack the same way and computes the same loss with the gradient with respect to the hidden
states made in the forward; the backward only scales that gradient. The head is read twice per
chunk, once for the logits and once for the gradient, with no recompute, and no chunk's logits are
kept for the backward.

**The arithmetic.** With hidden states ``h_t``, the head ``W`` (V x H, frozen), target ``y_t``
(the label of the next position) and ``N`` the labelled targets of the whole optimizer step,

    z_t = h_t W^T,   L = (1 / N) sum_{t : y_t != -100} (logsumexp(z_t) - z_t[y_t]),
    dL/dz_t = (softmax(z_t) - onehot(y_t)) / N for a labelled t, 0 otherwise,   dL/dh_t = (dL/dz_t) W.

Every position goes through both products, a position with no target getting a zero gradient,
so no shape depends on the labels and nothing is read on the host. The part's work is therefore
the same whatever share of the positions is labelled, while TRL's, which projects the labelled
positions rounded up to a whole chunk (``sft_trainer.py:205``), falls with that share: on a long
micro-batch of which few positions are labelled, TRL's loss takes less time than this part. The
positions are taken in chunks of equal size, each at most :data:`_ROW_BYTES` bytes per vocabulary
entry: 512 positions of 16-bit logits or 256 of float32 logits. For each chunk one product
writes the logits into one buffer; one Triton kernel reads each row that has a target twice, overwrites it with ``dL/dz_t``
in the logits' dtype and writes its loss, its entropy and whether its largest logit is the
target's, and overwrites each row without a target with zeros; one product turns the buffer into
the chunk's rows of ``dL/dh``. So the loss holds at most ``_ROW_BYTES * V`` bytes of logits at
once, besides ``dL/dh`` (the hidden states' size), which is kept until the backward multiplies it
by the incoming gradient.

**What equals what.** Each line holds against TRL's ``chunked_nll`` route on the same batch:

- *The products.* Both are ``h @ W.to(h.dtype).t()`` and its gradient's product with ``W``, under
  the autocast state TRL's run under, so they run in the dtype TRL's run in
  (``sft_trainer.py:106``); the kernel works in float32 on those logits, as TRL's ``.float()``
  does.
- *The shift.* The targets are the labels moved one position to the left with -100 after each
  row's last position, as transformers' own causal-LM loss shifts them (transformers 5.15.1
  ``loss/loss_utils.py:63-64``). They pair each position with the label TRL pairs it with
  (``hidden[..., :-1, :]`` with ``labels[..., 1:]``, ``sft_trainer.py:186-188``); the one extra
  position per row has no target. Pre-shifted labels (``shift_labels``) are taken as they are, as
  TRL takes them (``:183-185``).
- *The ignored labels.* -100 is every label TRL leaves out of the loss: a prompt under
  completion-only or assistant-only training, padding, and the first token of every example of a
  padding-free row (``sft_trainer.py:510-517``, ``:1641-1664``). A position whose target is -100
  adds no loss, no gradient, no entropy and no correct token, as TRL's ``ignore_index`` and its
  ``valid`` mask leave it (``:113-118``). So no position predicts the next example's first token
  in a padding-free row.
- *The divisor.* ``N`` is ``num_items_in_batch``, a tensor on the device, which transformers
  5.15.1 counts once per optimizer step over the labels of all its micro-batches and hands to the
  model's forward (``trainer.py:2141-2201``, ``:2000-2005``), or this micro-batch's labelled
  targets where it is absent, at least 1 (``sft_trainer.py:226-232``). transformers does not
  divide the loss by the accumulation steps when it passes the count (``trainer.py:1951-1954``),
  so a step's accumulated gradient is the one TRL's loss gives, up to the order of rounding.
- *The metrics.* The forward returns TRL's own output type with the three counts TRL's
  ``compute_loss`` logs from: the correct tokens (the first largest logit equals the target, the
  rule of ``torch.argmax``), the summed entropy ``-sum p log p`` of each labelled position and the
  labelled positions (``sft_trainer.py:113-119``, ``:1847-1856``, ``:1907-1910``). So ``entropy``
  and ``mean_token_accuracy`` are logged with TRL's definitions, by TRL's ``compute_loss`` or by
  ``lean_step``'s, which reads them at each log row; ``num_tokens`` is counted from the inputs, as
  without this part.

**Where TRL's forward runs.** Every call that is not a training forward with labels (evaluation,
generation, a forward without labels) is TRL's forward, unchanged. :func:`install` leaves TRL's
loss in place, and says why, on any trainer but TRL's ``SFTTrainer`` and ``DPOTrainer``, for any
``loss_type`` but ``chunked_nll``, for a family outside ``recipes.schema.DENSE_UNSCALED_MODEL_TYPES``
(the text decoder's model type, ``families.family``; whose logits are the head's plain projection,
with no bias, scale or soft cap), for a head that trains (the function gives the head's weight no
gradient), off a CUDA device, under float16 mixed precision, and where Triton or the kernel cannot
run. Under float16 mixed precision accelerate multiplies the loss by a scale before the backward,
so that small gradients stay inside float16's range, and the scale reaches TRL's ``dL/dz`` before
it is rounded to float16; this part rounds ``dL/dz`` in the forward, before the scale. bfloat16
has float32's exponent range and is not scaled.

**DPO.** TRL 1.14.2's ``DPOTrainer`` takes, where its arguments' ``use_liger_kernel`` is on, a
route that never builds the full-vocabulary logits, set up when the trainer is built
(``trl/trainer/dpo_trainer.py:811-857``): its loss reads each completion token's log-probability
and entropy from one method, ``_get_per_token_logps_and_entropies`` (``:1229-1279``; called at
``:1314``, ``:1362``, ``:1403`` and ``:1424``), which runs the decoder stack, keeps the completion
positions and projects them through the head with TRL's own chunked function
(``trl/trainer/utils.py:1460-1664``), whose backward computes every chunk's logits again. That one
method is the seam: :func:`install` puts a subclass on the trainer that overrides it
(:class:`_FusedDPO`), the way ``lean_step`` attaches (``fastpath.step``), and supplies the same
three values through the kernel above, run per position: each completion position's loss
``lse(z_t) - z_t[y_t]`` and entropy, with the gradient of that loss with respect to the hidden
state, ``(softmax(z_t) - onehot(y_t)) W``, made in the forward. The log-probability is the loss's
negative; the backward multiplies each position's gradient by the gradient its log-probability
receives, which TRL's objective decides, so no chunk's logits are kept and none is computed
again. Everything else is TRL's: its objective for every ``loss_type`` and ``ld_alpha`` reads the
per-token values and sums or weights them itself (``dpo_trainer.py:1371-1383``, ``:1435-1441``,
``:1480-1632``), and the switch stays the recipe's, so where this part stands aside TRL's own
chunked route runs. The reason for the kernel: with Liger's kernels on the model (which the
switch also applies) the layers do not compile, and TRL's full-logits loss, beside which they do,
holds every position's logits at once.

*What equals what on DPO.* The positions are TRL's: the hidden states without the last position,
the labels moved one to the left, and the completion mask moved likewise, each completion position
kept in row order and the results scattered back into zeros of the mask's shape
(``dpo_trainer.py:1240-1244``, ``:1277-1278``). The product is ``h @ W.to(h.dtype).t()`` under the
autocast state TRL computes its own in (``:1238``, ``:1265``), so in the dtype TRL's function
computes it in (``utils.py:1486-1488``, ``:1518-1519``), then float32 on those logits, as TRL's.
The log-probability ``z_t[y_t] - lse(z_t)`` and the entropy ``-sum p log p`` are TRL's
(``utils.py:1547-1550``) up to float32 summation order and Triton's exp and log. The gradient with
respect to each hidden state is TRL's up to the rounding of ``dL/dz`` to the logits' dtype, once,
which TRL's float32 backward does not round (``utils.py:1622-1657``), and of the product with the
head: the bound the SFT oracle states. No full-vocabulary logits tensor is held for the policy or
for the reference model: the reference forward runs without gradients, and there the gradient's
product is not computed at all.

*Which models it is handed.* TRL hands the method the trainer's model (the policy, and the same
model with its adapter disabled for the reference of a LoRA run) and, where there is one, the
reference model, each unwrapped from any distributed wrapper. :func:`install` checks each of them
(a family of ``DENSE_UNSCALED_MODEL_TYPES``, a frozen head on a CUDA device) before the subclass
goes on. Under DDP TRL calls its loss inside the wrapper's forward (``dpo_trainer.py:1783-1795``),
and the override is called from that same loss: it reads the unwrapped model's modules as TRL's
method does, and its backward reaches the same parameters through the same decoder stack, so the
wrapper's gradient reduction sees what it sees with TRL's method. A launch that shards the model
installs no part of the fast path.

On ``ActuatorDPOTrainer`` (the anchored DPO trainer the control demonstration runs on) the part
always stands aside: its recipe may not switch TRL's chunked route on (the trainer refuses the
switch when it is built) and it trains full weights, whose head trains.

On ``ActuatorSFTTrainer`` (the anchored SFT trainer, which trains a LoRA adapter) the part runs as
on TRL's ``SFTTrainer``: the anchor's probe forwards are evaluation-mode forwards without labels,
which take TRL's forward, and the anchor's term is added to the loss outside this part, whose
backward multiplies its gradient by the one the loss receives.
"""

from __future__ import annotations

import importlib.util
import inspect
import types
from typing import Any

import torch

from actuator.errors import ActuatorDefect

__all__ = ["install"]

_ROW_BYTES = 1024
"""Bytes of logits per vocabulary entry one chunk may hold: 512 positions of 16-bit logits or 256
of float32 ones. The size sets the loss's peak memory and its time, not what it computes: each
position's loss and gradient come from its own row of logits, whatever the chunk. The bounds it is
held to are the same at any size; a product of 16-bit numbers may round a row otherwise when it
runs with another number of rows."""

_BLOCK = 4096
"""Vocabulary entries one step of the kernel reads."""

_KERNEL: Any = None
"""The Triton kernel, built on the first :func:`install` that gets as far as running it."""

_DONE = "TRL's chunked cross-entropy runs"

_DPO_DONE = "TRL's chunked DPO log-probabilities run"


def install(trainer: Any) -> dict[str, Any]:
    """Put the fused loss on ``trainer`` once it is built, and return the report: ``active``,
    ``modules`` (1, the causal LM whose forward is replaced on SFT or the trainer whose method is
    overridden on DPO, or 0) and ``why_not``.

    On SFT it needs a TRL ``SFTTrainer`` whose ``loss_type`` is ``chunked_nll``, so that TRL's
    chunked forward is on the model; on DPO, :func:`_install_dpo`'s conditions. On both, a family
    of ``DENSE_UNSCALED_MODEL_TYPES``, an output head whose weight does not train, on a CUDA
    device (:func:`_head_problem`); a run that does not train under float16 mixed precision; and
    Triton, with the kernel run once here on the logits' dtype and the vocabulary's size
    (:func:`_logits_dtype`). It needs nothing of ``lean_step``: TRL's ``compute_loss`` and
    ``lean_step``'s read the same three counts from the forward's output. A head with a LoRA
    adapter never reaches this point, since TRL refuses ``chunked_nll`` beside it when the
    trainer is built (``sft_trainer.py:1349-1360``), and its chunked DPO route as well
    (``dpo_trainer.py:829-842``)."""
    from trl import DPOTrainer, SFTTrainer

    if isinstance(trainer, DPOTrainer):
        return _install_dpo(trainer)
    if not isinstance(trainer, SFTTrainer):
        return _inactive(
            f"fused_loss replaces SFT's and DPO's losses, and {type(trainer).__name__} trains "
            f"another method with its own loss"
        )
    args = trainer.args
    if args.loss_type != "chunked_nll":
        return _inactive(
            f"fused_loss stands in for TRL's chunked cross-entropy (loss_type 'chunked_nll', "
            f"SFT's default), and this trainer's loss_type is {args.loss_type!r}, which runs as "
            f"it is"
        )
    target = _causal(trainer.model)
    problem = _head_problem(target, _DONE)
    if problem is not None:
        return _inactive(problem)
    head = target.get_output_embeddings()
    previous = vars(target).get("forward")
    if getattr(getattr(previous, "__func__", None), "__name__", None) != "_chunked_ce_forward":
        raise ActuatorDefect(
            "the trainer's loss_type is chunked_nll, but TRL's chunked forward is not on the "
            "model, so fused_loss has nothing to stand in for"
        )
    dtype, problem = _logits_dtype(args, head.weight, _DONE)
    if problem is not None:
        return _inactive(problem)
    rows = _ROW_BYTES // dtype.itemsize
    from trl.trainer.sft_trainer import _ChunkedCELMHeadOutput

    def forward(
        self: Any,
        input_ids: Any = None,
        attention_mask: Any = None,
        labels: Any = None,
        num_items_in_batch: Any = None,
        shift_labels: Any = None,
        output_router_logits: Any = None,
        **kwargs: Any,
    ) -> Any:
        if not self.training or (labels is None and shift_labels is None):
            return previous(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_items_in_batch=num_items_in_batch,
                shift_labels=shift_labels,
                output_router_logits=output_router_logits,
                **kwargs,
            )
        # The decoder stack as TRL's forward runs it (sft_trainer.py:299-317); these model
        # types have no router, so output_router_logits asks for nothing.
        kwargs.pop("use_cache", None)
        outputs = self.base_model(
            input_ids=input_ids, attention_mask=attention_mask, use_cache=False, **kwargs
        )
        loss, correct, entropy, counted = _loss(
            outputs.last_hidden_state, head.weight, labels, shift_labels, num_items_in_batch, rows
        )
        return _ChunkedCELMHeadOutput(
            loss=loss,
            logits=None,
            hidden_states=outputs.hidden_states,
            past_key_values=None,
            attentions=None,
            num_correct_tokens=correct,
            entropy_sum=entropy,
            num_valid_tokens=counted,
            aux_loss=None,
        )

    # TRL's forward carries the model's own signature for generate's checks (:384-387).
    forward.__signature__ = inspect.signature(previous.__func__)
    target.forward = types.MethodType(forward, target)
    return {"active": True, "modules": 1, "why_not": None}


def _inactive(why: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why}


def _causal(model: Any) -> Any:
    """The transformers model inside ``model``: a PEFT model's base model, else ``model``."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _head_problem(target: Any, done: str) -> str | None:
    """Why the kernel cannot stand in for ``target``'s head (a transformers causal or image-text
    model), in one sentence that ends with ``done``, or ``None``: its family (the text decoder's
    model type, ``families.family``) is outside ``DENSE_UNSCALED_MODEL_TYPES``, its head trains,
    the head is not on a CUDA device, or Triton is not installed."""
    from actuator.adapters.trl.fastpath.families import family
    from actuator.recipes.schema import DENSE_UNSCALED_MODEL_TYPES

    key = family(target.config)
    if key not in DENSE_UNSCALED_MODEL_TYPES:
        return (
            f"fused_loss is built for the families {', '.join(sorted(DENSE_UNSCALED_MODEL_TYPES))}, "
            f"whose logits are the output head's plain projection, and this model's family is "
            f"{key!r}; {done}"
        )
    weight = target.get_output_embeddings().weight
    if weight.requires_grad:
        return (
            "the output head trains (a full-weight run, or the head among the adapter's modules "
            f"to save), and fused_loss gives the head's weight no gradient; {done}"
        )
    if weight.device.type != "cuda":
        return f"the output head is not on a CUDA device; {done}"
    if importlib.util.find_spec("triton") is None:
        return f"Triton is not installed; {done}"
    return None


def _logits_dtype(args: Any, weight: Any, done: str) -> tuple[Any, str | None]:
    """The dtype of the run's logits and ``None``, or ``None`` and why the kernel cannot run on
    them. The run's precision is read as the attention reads it: the arguments' mixed_precision,
    the value transformers hands accelerate, through the attention's ``_AUTOCAST``; the logits are
    in autocast's dtype where that names one, else in the head's. Float16 mixed precision is a
    reason (the module documentation); the kernel is run once on that dtype and the vocabulary's
    size, and a kernel that cannot run is one."""
    from actuator.adapters.trl.fastpath.attention import _AUTOCAST

    autocast = _AUTOCAST.get(args.mixed_precision)
    if autocast == "float16":
        return None, (
            "this run trains under float16 mixed precision, whose loss scale keeps small "
            "gradients inside float16's range, and fused_loss rounds its gradient to float16 "
            f"before that scale applies; {done}"
        )
    dtype = getattr(torch, autocast) if autocast is not None else weight.dtype
    problem = _trial(dtype, weight.size(0), weight.device)
    if problem is not None:
        return None, f"the loss kernel did not run here ({problem}); {done}"
    return dtype, None


def _install_dpo(trainer: Any) -> dict[str, Any]:
    """Put :class:`_FusedDPO` on ``trainer``, a ``DPOTrainer``, where TRL's chunked route exists on
    it (the module documentation's "DPO"): not the anchored ``ActuatorDPOTrainer``; the
    arguments' ``use_liger_kernel`` on, which TRL read when it built the trainer
    (``dpo_trainer.py:812``); the method TRL's own, not a subclass's; and every model TRL will
    hand the method (the trainer's model, and its reference model where it has one) of a family
    and head the kernel serves (:func:`_head_problem`), with the run's logits in a dtype it runs
    on (:func:`_logits_dtype`). It sets nothing TRL's trainer owns: the trainer's class becomes a
    subclass made for it (``fastpath.step``'s way), and its state stays TRL's."""
    from trl import DPOTrainer

    from actuator.adapters.trl.fastpath.step import _subclass
    from actuator.adapters.trl.trainers import ActuatorDPOTrainer

    if isinstance(trainer, ActuatorDPOTrainer):
        return _inactive(
            "the anchored DPO trainer may not take TRL's chunked log-probabilities "
            "(training.use_liger_kernel), which this part stands in for, and it trains full "
            "weights, whose head trains; its own DPO loss runs"
        )
    if not trainer.use_liger_kernel:
        return _inactive(
            "the recipe switched TRL's chunked DPO log-probabilities off "
            "(training.use_liger_kernel: false), the route this part stands in for; TRL's "
            "full-logits DPO loss runs as the recipe asks"
        )
    method = "_get_per_token_logps_and_entropies"
    if getattr(type(trainer), method) is not getattr(DPOTrainer, method):
        return _inactive(
            f"{type(trainer).__name__} computes its own per-token log-probabilities in place of "
            f"TRL's chunked method, which this part stands in for; {_DPO_DONE}"
        )
    models = [trainer.model] if trainer.ref_model is None else [trainer.model, trainer.ref_model]
    for model in models:
        problem = _head_problem(_causal(trainer.accelerator.unwrap_model(model)), _DPO_DONE)
        if problem is not None:
            return _inactive(problem)
    head = _causal(trainer.accelerator.unwrap_model(trainer.model)).get_output_embeddings()
    _, problem = _logits_dtype(trainer.args, head.weight, _DPO_DONE)
    if problem is not None:
        return _inactive(problem)
    trainer.__class__ = _subclass(type(trainer), _FusedDPO)
    return {"active": True, "modules": 1, "why_not": None}


class _FusedDPO:
    """The override :func:`_install_dpo` puts in front of a ``DPOTrainer``'s class: TRL 1.14.2's
    ``_get_per_token_logps_and_entropies`` (``dpo_trainer.py:1229-1279``), its signature and its
    three results, the per-token log-probabilities and entropies on the completion positions,
    zero elsewhere, and the decoder stack's output, computed through the kernel (the module
    documentation's "DPO")."""

    def _get_per_token_logps_and_entropies(
        self: Any, model: Any, model_kwargs: Any, input_ids: Any, completion_mask: Any
    ) -> tuple[Any, Any, Any]:
        causal = _causal(self.accelerator.unwrap_model(model))
        # transformers 5's base_model is the decoder stack, of a causal or an image-text model.
        with self.accelerator.autocast():
            outputs = causal.base_model(**model_kwargs)
        kept = completion_mask[:, 1:].bool()
        hidden = outputs.last_hidden_state[:, :-1][kept]
        targets = input_ids[:, 1:][kept]
        with self.accelerator.autocast():
            logps, entropies = _token_logps(
                hidden, causal.get_output_embeddings().weight, targets
            )
        per_token_logps = logps.new_zeros(kept.shape).masked_scatter(kept, logps)
        per_token_entropies = entropies.new_zeros(kept.shape).masked_scatter(kept, entropies)
        return per_token_logps, per_token_entropies, outputs


def _token_logps(hidden: Any, weight: Any, targets: Any) -> tuple[Any, Any]:
    """Each row of ``hidden``'s log-probability of its target under the head ``weight``, and its
    entropy, both float32, through the kernel: the negative of each position's loss, with its
    gradient made in the forward where one is needed (grad mode on and ``hidden`` needing one).
    The logits' dtype, and so the chunk's size, is the one the product runs in: autocast's where
    autocast is on, else the hidden states', TRL's own rule (``trl/trainer/utils.py:1486-1488``)."""
    device = hidden.device.type
    on = torch.is_autocast_enabled(device)
    dtype = torch.get_autocast_dtype(device) if on else hidden.dtype
    need = torch.is_grad_enabled() and hidden.requires_grad
    losses, entropies = _FusedCrossEntropy.apply(
        hidden,
        weight,
        targets.contiguous(),
        torch.ones((), dtype=torch.float32, device=hidden.device),
        _ROW_BYTES // dtype.itemsize,
        True,
        need,
    )
    return -losses, entropies


def _loss(
    hidden: Any, weight: Any, labels: Any, shift_labels: Any, num_items: Any, rows: int
) -> tuple[Any, Any, Any, Any]:
    """The loss and TRL's three counts (correct tokens, summed entropy, labelled targets) for one
    micro-batch, as TRL's ``_chunked_cross_entropy_loss`` returns them."""
    if shift_labels is None:
        targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    else:
        targets = shift_labels
    targets = targets.reshape(-1).contiguous()
    counted = (targets != -100).sum()
    divisor = counted.clamp(min=1) if num_items is None else num_items
    loss, sums = _FusedCrossEntropy.apply(
        hidden.reshape(-1, hidden.size(-1)), weight, targets, divisor, rows, False, True
    )
    return loss, sums[2], sums[1], counted


class _FusedCrossEntropy(torch.autograd.Function):
    """The losses and their gradient with respect to the hidden states in the forward, that
    gradient times the incoming one in the backward.

    With ``per_token`` off (SFT): ``L``, the summed loss over ``divisor``, and the three sums; the
    backward scales ``dL/dh`` by the one incoming gradient. With it on (DPO, ``divisor`` 1): each
    position's loss and entropy; the backward multiplies each position's gradient by the gradient
    its loss receives. ``need`` off (a forward without gradients) leaves the gradient's product out.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden: Any,
        weight: Any,
        targets: Any,
        divisor: Any,
        rows: int,
        per_token: bool,
        need: bool,
    ) -> Any:
        positions, vocab = hidden.size(0), weight.size(0)
        w = weight.to(hidden.dtype)
        gradient = torch.empty_like(hidden) if need else None
        per_row = torch.empty((3, positions), dtype=torch.float32, device=hidden.device)
        inverse = divisor.to(torch.float32).reciprocal()
        chunks = -(-positions // rows)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KERNEL
        # Triton launches on the current device (triton 3.7.1 ``runtime/jit.py:713-714``).
        with torch.cuda.device(hidden.device):
            for start in range(0, positions, size):
                end = min(start + size, positions)
                logits = torch.mm(hidden[start:end], w.t())
                kernel[(end - start,)](
                    logits,
                    targets,
                    inverse,
                    per_row,
                    start,
                    positions,
                    logits.stride(0),
                    vocab,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                if need:
                    gradient[start:end] = torch.mm(logits, w)
                # Freed before the next chunk's product allocates its buffer.
                del logits
        ctx.per_token = per_token
        if need:
            ctx.save_for_backward(gradient)
        if per_token:
            # Copies, so that neither result is a view of the other.
            losses, entropies = per_row[0].clone(), per_row[1].clone()
            ctx.mark_non_differentiable(entropies)
            return losses, entropies
        sums = per_row.sum(dim=1)
        ctx.mark_non_differentiable(sums)
        return sums[0] / divisor, sums

    @staticmethod
    def backward(ctx: Any, grad: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        # A new tensor each call: the final norm's backward writes over the gradient it receives.
        if ctx.per_token:
            # Each position's gradient times its own, in float32, rounded once.
            scaled = (gradient * grad.unsqueeze(1)).to(gradient.dtype)
        else:
            scaled = gradient * grad
        return scaled, None, None, None, None, None, None


def _trial(dtype: Any, vocab: int, device: Any) -> str | None:
    """Build the kernel and run it once on one row of ``vocab`` logits in ``dtype``; ``None``
    where it ran, else the error in one line. A kernel that cannot build or run here is the
    install's reason, not the run's failure."""
    global _KERNEL
    try:
        if _KERNEL is None:
            _KERNEL = _build_kernel()
        with torch.cuda.device(device):
            logits = torch.zeros((1, vocab), dtype=dtype, device=device)
            per_row = torch.empty((3, 1), dtype=torch.float32, device=device)
            _KERNEL[(1,)](
                logits,
                torch.zeros(1, dtype=torch.int64, device=device),
                torch.ones((), dtype=torch.float32, device=device),
                per_row,
                0,
                1,
                logits.stride(0),
                vocab,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is the reason
        lines = str(error).strip().splitlines()
        return f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
    return None


def _build_kernel() -> Any:
    """The row kernel (Triton), defined on first use so this module imports without Triton.

    One program per row of ``logits``, the chunk's positions ``first`` onward. A row whose target
    is -100 is overwritten with zeros and scores 0. Any other row is read twice in float32: first
    for its largest value (the first one, where several are equal), the sum of its exponentials
    relative to the running largest, and so ``lse = logsumexp(z)``; then for ``p = exp(z - lse)``,
    adding ``p * (z - lse)`` to the entropy and writing ``(p - onehot) * inverse`` over the row in
    its own dtype. The row's loss ``lse - z[target]``, entropy and whether its largest value is the
    target's go to the three rows of ``out`` (each ``count`` long) at the position. Every pointer
    is the start of a tensor and the chunk's place comes in ``first``, which, like ``count``, is
    not specialised on, so one compiled kernel per logits dtype serves every chunk (triton 3.7.1
    ``runtime/jit.py:768-786``)."""
    import triton
    import triton.language as tl

    @triton.jit(do_not_specialize=["first", "count"])
    def cross_entropy_rows(
        logits,
        targets,
        inverse,
        out,
        first,
        count,
        stride,
        vocab,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = logits + row * stride
        position = first + row
        target = tl.load(targets + position)
        columns = tl.arange(0, BLOCK)
        if target == -100:
            for start in range(0, vocab, BLOCK):
                at = start + columns
                tl.store(base + at, tl.zeros([BLOCK], logits.dtype.element_ty), mask=at < vocab)
            tl.store(out + position, 0.0)
            tl.store(out + count + position, 0.0)
            tl.store(out + 2 * count + position, 0.0)
        else:
            largest = float("-inf")
            total = 0.0
            best = 0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                z = tl.load(base + at, mask=at < vocab, other=float("-inf")).to(tl.float32)
                block_largest, block_best = tl.max(z, 0, return_indices=True)
                grown = tl.maximum(largest, block_largest)
                total = total * tl.exp(largest - grown) + tl.sum(tl.exp(z - grown), 0)
                best = tl.where(block_largest > largest, start + block_best, best)
                largest = grown
            lse = largest + tl.log(total)
            # Read before the second pass writes the gradient over the row.
            picked = tl.load(base + target).to(tl.float32)
            scale = tl.load(inverse)
            entropy = 0.0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                log_p = tl.load(base + at, mask=inside, other=0.0).to(tl.float32) - lse
                p = tl.exp(log_p)
                entropy += tl.sum(tl.where(inside, p * log_p, 0.0), 0)
                g = tl.where(at == target, p - 1.0, p) * scale
                tl.store(base + at, g.to(logits.dtype.element_ty), mask=inside)
            tl.store(out + position, lse - picked)
            tl.store(out + count + position, -entropy)
            tl.store(out + 2 * count + position, (best == target).to(tl.float32))

    return cross_entropy_rows
