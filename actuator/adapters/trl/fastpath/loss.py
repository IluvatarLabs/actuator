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
``loss_type`` outside unscaled NLL (``chunked_nll``, or ``nll`` only when TRL uses the same
chunked unscaled NLL forward without Liger or a custom ``compute_loss_func``), for a model without
an eligible frozen head on CUDA (see :func:`_head_problem`), under float16 mixed precision, and
where Triton or the kernel cannot run. Under float16 mixed precision accelerate multiplies the loss
by a scale before the backward,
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

import contextlib
import importlib.util
import inspect
import math
import types
import weakref
from typing import Any

import torch

from actuator.errors import ActuatorDefect

__all__ = ["fused_chunked_kl_loss", "fused_token_nll", "install"]

_ROW_BYTES = 1024
"""Bytes of logits per vocabulary entry one chunk may hold: 512 positions of 16-bit logits or 256
of float32 ones. The size sets the loss's peak memory and its time, not what it computes: each
position's loss and gradient come from its own row of logits, whatever the chunk. The bounds it is
held to are the same at any size; a product of 16-bit numbers may round a row otherwise when it
runs with another number of rows."""

_BLOCK = 4096
"""Vocabulary entries one step of the kernel reads."""

_KERNEL: Any = None
"""The Triton CE kernel, built on the first :func:`install` that gets as far as running it."""

_KL_KERNEL: Any = None
"""The Triton fused CE+KL kernel, built lazily on the first fused preservation KL call."""

_DONE = "TRL's chunked cross-entropy runs"

_DPO_DONE = "TRL's chunked DPO log-probabilities run"


@contextlib.contextmanager
def _eval_mode(module: Any, *, walks: Any = None):
    if (
        walks is not None
        and hasattr(walks, "of")
        and getattr(walks, "model", None) in (None, module)
    ):
        all_modules = walks.of(module).modules
    elif hasattr(module, "modules"):
        all_modules = module.modules()
    else:
        all_modules = (module,)
    flipped = [m for m in all_modules if getattr(m, "training", False) is True]
    for m in flipped:
        m.training = False
    try:
        yield
    finally:
        for m in flipped:
            m.training = True


def _as_device_divisor(value: Any, device: Any) -> Any:
    if isinstance(value, torch.Tensor):
        return value.to(device=device, dtype=torch.float32).reshape(()).clamp_min(1.0)
    return torch.tensor(float(max(value, 1)), dtype=torch.float32, device=device)


def _softcap_of(target: Any) -> float:
    """Read ``final_logit_softcapping`` from ``target``'s text config (0.0 when absent/disabled)."""
    config = getattr(target, "config", None)
    if config is None:
        return 0.0
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


def install(trainer: Any) -> dict[str, Any]:
    """Put the fused loss on ``trainer`` once it is built, and return the report: ``active``,
    ``modules`` (1, the causal LM whose forward is replaced on SFT or the trainer whose method is
    overridden on DPO, or 0) and ``why_not``.

    Discovers compatibility structurally (``hasattr(target, "lm_head")`` or
    ``get_output_embeddings()`` without bias, frozen head on CUDA, no unsupported logit scale)
    across all architectures, with native ``final_logit_softcapping`` support (Gemma 2/3/4) and
    MoE router ``aux_loss`` weighting."""
    from trl import DPOTrainer, SFTTrainer

    if isinstance(trainer, DPOTrainer):
        return _install_dpo(trainer)
    if not isinstance(trainer, SFTTrainer):
        return _inactive(
            f"fused_loss replaces SFT's and DPO's losses, and {type(trainer).__name__} trains "
            f"another method with its own loss"
        )
    args = trainer.args
    # Accept TRL's unscaled NLL routes: `"chunked_nll"` (TRL 1.14 default) and `"nll"` ONLY when
    # TRL computes the same unscaled chunked NLL loss (no Liger kernel, no custom compute_loss_func,
    # and TRL's chunked forward is installed on the model). When `loss_type="nll"` uses the
    # standard full-logits forward (e.g. TRL 1.14 explicit `nll` for KL preservation, distillation,
    # FSDP CPU offload, or TRL `compute_loss` reading `outputs.logits`), stand aside cleanly so
    # logits consumers are never broken.
    if args.loss_type not in ("chunked_nll", "nll"):
        return _inactive(
            f"fused_loss stands in for TRL's unscaled chunked cross-entropy (loss_type "
            f"'chunked_nll' or chunked 'nll'), and this trainer's loss_type is {args.loss_type!r}, "
            f"which runs as it is"
        )
    if getattr(args, "use_liger_kernel", False):
        return _inactive(
            "use_liger_kernel is active on this SFT trainer, so Liger owns the fused loss"
        )
    if getattr(trainer, "compute_loss_func", None) is not None:
        return _inactive(
            "this trainer defines a custom compute_loss_func that reads model logits, so "
            "fused_loss leaves TRL's loss in place"
        )
    if getattr(trainer, "label_smoother", None) is not None:
        return _inactive(
            "this trainer uses a label_smoother that reads model logits, so "
            "fused_loss leaves TRL's loss in place"
        )
    target = _causal(trainer.model)
    problem = _head_problem(target, _DONE)
    if problem is not None:
        return _inactive(problem)
    head = _output_head(target)
    previous = vars(target).get("forward")
    has_chunked_forward = (
        getattr(getattr(previous, "__func__", None), "__name__", None) == "_chunked_ce_forward"
    )
    if not has_chunked_forward:
        if args.loss_type == "chunked_nll":
            raise ActuatorDefect(
                "the trainer's loss_type is chunked_nll, but TRL's chunked forward is not on the "
                "model, so fused_loss has nothing to stand in for"
            )
        return _inactive(
            "loss_type is 'nll' without TRL's chunked forward on the model (full-logits NLL "
            "path used by TRL compute_loss, distillation, KL preservation, or FSDP CPU offload), "
            "so fused_loss leaves TRL's forward in place"
        )
    softcap = _softcap_of(target)
    dtype, problem = _logits_dtype(args, head.weight, _DONE, softcap=softcap)
    if problem is not None:
        return _inactive(problem)
    rows = max(1, _ROW_BYTES // dtype.itemsize)
    kl_rows = max(1, (_ROW_BYTES // 2) // dtype.itemsize)
    config = getattr(target, "config", None)
    text_config = (
        config.get_text_config() if config is not None and hasattr(config, "get_text_config") else config
    )
    original_forward = None
    try:
        original_forward = inspect.getclosurevars(previous.__func__).nonlocals.get(
            "original_forward"
        )
    except Exception:  # noqa: BLE001 - best-effort closure lookup
        original_forward = None
    trainer_ref = weakref.ref(trainer)
    from trl.trainer.sft_trainer import _ChunkedCELMHeadOutput

    def _actuator_fused_ce_forward(
        self: Any,
        input_ids: Any = None,
        attention_mask: Any = None,
        labels: Any = None,
        num_items_in_batch: Any = None,
        shift_labels: Any = None,
        output_router_logits: Any = None,
        **kwargs: Any,
    ) -> Any:
        if (
            not self.training
            or not torch.is_grad_enabled()
            or head.weight.requires_grad
            or (labels is None and shift_labels is None)
        ):
            return previous(
                input_ids=input_ids,
                attention_mask=attention_mask,
                labels=labels,
                num_items_in_batch=num_items_in_batch,
                shift_labels=shift_labels,
                output_router_logits=output_router_logits,
                **kwargs,
            )
        # The decoder stack as TRL's forward runs it, with router logits requested and weighted
        # identically for mixture-of-experts models.
        kwargs.pop("use_cache", None)
        if output_router_logits is None:
            output_router_logits = getattr(text_config, "output_router_logits", False)
        decoder_kwargs = dict(kwargs)
        decoder_kwargs["input_ids"] = input_ids
        decoder_kwargs["attention_mask"] = attention_mask
        decoder_kwargs["use_cache"] = False
        decoder_kwargs["return_dict"] = True
        if output_router_logits:
            decoder_kwargs["output_router_logits"] = True
        outputs = self.base_model(**decoder_kwargs)

        tr = trainer_ref()
        anchor = getattr(tr, "_actuator_preserve_anchor", None) if tr is not None else None
        step = int(getattr(getattr(tr, "state", None), "global_step", 0)) if tr is not None else 0
        use_fused_kl = (
            self.training
            and torch.is_grad_enabled()
            and not head.weight.requires_grad
            and tr is not None
            and bool(getattr(tr, "_actuator_fused_kl_active", False))
            and anchor is not None
            and anchor.config.fused
            and anchor.should_apply(step)
        )

        if use_fused_kl:
            ref_decoder_kwargs = {
                k: v
                for k, v in decoder_kwargs.items()
                if k
                not in (
                    "past_key_values",
                    "output_router_logits",
                    "output_hidden_states",
                    "output_attentions",
                    "use_cache",
                    "return_dict",
                )
            }
            ref_decoder_kwargs["use_cache"] = False
            ref_decoder_kwargs["output_router_logits"] = False
            ref_decoder_kwargs["return_dict"] = True
            resolved_ref = getattr(tr, "_actuator_preserve_ref_model", None)
            if resolved_ref is None:
                resolved_ref = getattr(tr, "ref_model", None)
            accelerator = getattr(tr, "accelerator", None)
            if resolved_ref is not None:
                ref_unwrapped = (
                    accelerator.unwrap_model(resolved_ref)
                    if accelerator is not None and hasattr(accelerator, "unwrap_model")
                    else getattr(resolved_ref, "module", resolved_ref)
                )
                ref_causal = _causal(ref_unwrapped)
                ref_head_weight = _output_head(ref_causal).weight
                with _eval_mode(ref_causal), torch.no_grad():
                    ref_out = ref_causal.base_model(**ref_decoder_kwargs)
            else:
                live_model = getattr(tr, "_actuator_live_model", None)
                pol_model = live_model if live_model is not None else tr.model
                unwrapped = (
                    accelerator.unwrap_model(pol_model)
                    if accelerator is not None and hasattr(accelerator, "unwrap_model")
                    else getattr(pol_model, "module", pol_model)
                )
                ref_head_weight = None
                walks = getattr(tr, "_actuator_lean_step", None)
                if walks is not None and walks.can_fast_disable_adapters(unwrapped):
                    adapter_ctx = walks.fast_disable_adapters(unwrapped)
                else:
                    adapter_ctx = unwrapped.disable_adapter()
                eval_target = (
                    pol_model
                    if walks is not None and getattr(walks, "model", None) in (None, pol_model)
                    else self
                )
                with adapter_ctx, _eval_mode(eval_target, walks=walks), torch.no_grad():
                    ref_out = self.base_model(**ref_decoder_kwargs)

            h_pol = outputs.last_hidden_state
            h_ref = ref_out.last_hidden_state
            try:
                if h_ref.shape != h_pol.shape:
                    raise ActuatorDefect(
                        f"fused preservation KL received mismatched hidden-state shapes: "
                        f"policy {tuple(h_pol.shape)} vs reference {tuple(h_ref.shape)}"
                    )
                if h_ref.device != h_pol.device:
                    h_ref = h_ref.to(h_pol.device)
                if ref_head_weight is not None and ref_head_weight.device != h_pol.device:
                    ref_head_weight = ref_head_weight.to(h_pol.device)
                loss, correct, entropy, counted, kl_sum_scaled, kl_counted = _loss_with_kl(
                    h_pol,
                    h_ref,
                    head.weight,
                    labels,
                    shift_labels,
                    attention_mask,
                    num_items_in_batch,
                    kl_rows,
                    kl_coef=anchor.kl_coef,
                    temperature=anchor.config.temperature,
                    direction=anchor.config.direction,
                    kl_ignore_index=anchor.config.ignore_index,
                    softcap=softcap,
                    ref_weight=ref_head_weight,
                )
            finally:
                del h_ref, ref_out
            anchor.record_fused_kl(
                kl_sum_scaled,
                kl_counted,
                step=step,
                kl_coef=anchor.kl_coef,
            )
        else:
            loss, correct, entropy, counted = _loss(
                outputs.last_hidden_state,
                head.weight,
                labels,
                shift_labels,
                num_items_in_batch,
                rows,
                softcap=softcap,
            )

        aux_loss = None
        if output_router_logits and getattr(outputs, "router_logits", None) is not None:
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            num_experts = (
                getattr(self, "num_experts", None)
                or getattr(text_config, "num_experts", None)
                or getattr(text_config, "num_local_experts", None)
                or getattr(text_config, "n_routed_experts", None)
            )
            top_k = getattr(text_config, "num_experts_per_tok", None)
            coef = getattr(text_config, "router_aux_loss_coef", 0.0)
            if num_experts and top_k:
                aux_loss = load_balancing_loss_func(
                    outputs.router_logits,
                    num_experts,
                    top_k,
                    attention_mask,
                )
                if isinstance(aux_loss, torch.Tensor):
                    loss = loss + coef * aux_loss.to(loss.device)
        return _ChunkedCELMHeadOutput(
            loss=loss,
            logits=None,
            hidden_states=outputs.hidden_states,
            past_key_values=None,
            attentions=None,
            num_correct_tokens=correct,
            entropy_sum=entropy,
            num_valid_tokens=counted,
            aux_loss=aux_loss,
        )

    # TRL's forward carries the model's own signature for generate's checks.
    _actuator_fused_ce_forward.__signature__ = inspect.signature(previous.__func__)
    _actuator_fused_ce_forward._actuator_original_forward = original_forward
    target.forward = types.MethodType(_actuator_fused_ce_forward, target)
    trainer._actuator_fused_loss_active = True
    existing_anchor = getattr(trainer, "_actuator_preserve_anchor", None)
    if existing_anchor is not None:
        from actuator.control.preserve import can_use_fused_kl

        trainer._actuator_fused_kl_active = can_use_fused_kl(
            trainer,
            existing_anchor,
            ref_model=getattr(trainer, "_actuator_preserve_ref_model", None),
        )
    return {"active": True, "modules": 1, "why_not": None, "softcap": softcap or None}


def _inactive(why: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why}


def _causal(model: Any) -> Any:
    """The transformers model inside ``model``: a PEFT model's base model, else ``model``."""
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _output_head(target: Any) -> Any:
    """Return ``target``'s output linear projection (``lm_head`` or ``get_output_embeddings()``)."""
    head = getattr(target, "lm_head", None)
    if head is not None:
        return head
    getter = getattr(target, "get_output_embeddings", None)
    return getter() if callable(getter) else None


def _head_problem(target: Any, done: str) -> str | None:
    """Trait-based eligibility check for ``target``'s output head (no family-name whitelist)."""
    if not hasattr(target, "base_model"):
        return f"the model has no base_model decoder stack; {done}"
    head = _output_head(target)
    if head is None or getattr(head, "weight", None) is None:
        return f"the model has no lm_head output projection; {done}"
    if getattr(head, "bias", None) is not None:
        return f"the output head carries a bias, which fused_loss does not add; {done}"
    config = getattr(target, "config", None)
    text = (
        config.get_text_config() if config is not None and hasattr(config, "get_text_config") else config
    )
    for scale_attr in ("logit_scale", "logits_scaling", "output_multiplier"):
        scale_val = getattr(text, scale_attr, None)
        if (
            not isinstance(scale_val, bool)
            and isinstance(scale_val, (int, float))
            and float(scale_val) != 1.0
        ):
            return (
                f"the model declares {scale_attr}={scale_val}, which fused_loss does not apply; "
                f"{done}"
            )
    weight = head.weight
    if weight.dim() != 2:
        return f"the output head weight is not 2-dimensional; {done}"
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


def _logits_dtype(
    args: Any, weight: Any, done: str, *, softcap: float = 0.0
) -> tuple[Any, str | None]:
    """The dtype of the run's logits and ``None``, or ``None`` and why the kernel cannot run on
    them."""
    from actuator.adapters.trl.fastpath.attention import _AUTOCAST

    autocast = _AUTOCAST.get(args.mixed_precision)
    if autocast == "float16":
        return None, (
            "this run trains under float16 mixed precision, whose loss scale keeps small "
            "gradients inside float16's range, and fused_loss rounds its gradient to float16 "
            f"before that scale applies; {done}"
        )
    dtype = getattr(torch, autocast) if autocast is not None else weight.dtype
    problem = _trial(dtype, weight.size(0), weight.device, softcap=softcap)
    if problem is not None:
        return None, f"the loss kernel did not run here ({problem}); {done}"
    return dtype, None


def _install_dpo(trainer: Any) -> dict[str, Any]:
    """Put :class:`_FusedDPO` on ``trainer``, a ``DPOTrainer``, where TRL's chunked route exists on
    it, structurally checking policy and reference heads (with ``final_logit_softcapping``)."""
    from trl import DPOTrainer

    from actuator.adapters.trl.fastpath.step import _subclass

    use_liger = getattr(
        trainer,
        "use_liger_kernel",
        getattr(getattr(trainer, "args", None), "use_liger_kernel", False),
    )
    if not use_liger:
        return _inactive(
            "the recipe switched TRL's chunked DPO log-probabilities off "
            "(training.use_liger_kernel: false), the route this part stands in for; TRL's "
            "full-logits DPO loss runs as the recipe asks"
        )
    method = "_get_per_token_logps_and_entropies"
    if getattr(DPOTrainer, method, None) is None or getattr(type(trainer), method, None) is not getattr(DPOTrainer, method, None):
        return _inactive(
            f"{type(trainer).__name__} computes its own per-token log-probabilities in place of "
            f"TRL's chunked method, which this part stands in for; {_DPO_DONE}"
        )
    models = [trainer.model] if trainer.ref_model is None else [trainer.model, trainer.ref_model]
    for model in models:
        problem = _head_problem(_causal(trainer.accelerator.unwrap_model(model)), _DPO_DONE)
        if problem is not None:
            return _inactive(problem)
    policy = _causal(trainer.accelerator.unwrap_model(trainer.model))
    head = _output_head(policy)
    softcap = _softcap_of(policy)
    _, problem = _logits_dtype(trainer.args, head.weight, _DPO_DONE, softcap=softcap)
    if problem is not None:
        return _inactive(problem)
    trainer.__class__ = _subclass(type(trainer), _FusedDPO)
    return {"active": True, "modules": 1, "why_not": None, "softcap": softcap or None}


class _FusedDPO:
    """The override :func:`_install_dpo` puts in front of a ``DPOTrainer``'s class."""

    _actuator_fused_dpo = True

    def _get_per_token_logps_and_entropies(
        self: Any,
        model: Any,
        model_kwargs: Any,
        input_ids: Any,
        completion_mask: Any,
        *,
        compute_entropy: bool = True,
    ) -> tuple[Any, Any, Any]:
        causal = _causal(self.accelerator.unwrap_model(model))
        with self.accelerator.autocast():
            outputs = causal.base_model(**model_kwargs)
        kept = completion_mask[:, 1:].bool()
        softcap = _softcap_of(causal)
        if torch.is_grad_enabled():
            hidden = outputs.last_hidden_state[:, :-1][kept]
            targets = input_ids[:, 1:][kept]
            with self.accelerator.autocast():
                logps, entropies = _token_logps(
                    hidden,
                    _output_head(causal).weight,
                    targets,
                    softcap=softcap,
                    compute_entropy=compute_entropy,
                )
            per_token_logps = logps.new_zeros(kept.shape).masked_scatter(kept, logps)
            per_token_entropies = (
                None
                if entropies is None
                else entropies.new_zeros(kept.shape).masked_scatter(kept, entropies)
            )
            return per_token_logps, per_token_entropies, outputs
        flat_kept = kept.reshape(-1)
        idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
        last_hidden = outputs.last_hidden_state[:, :-1]
        hidden = last_hidden.reshape(-1, last_hidden.size(-1)).index_select(0, idx)
        targets = input_ids[:, 1:].reshape(-1).index_select(0, idx)
        with self.accelerator.autocast():
            logps, entropies = _token_logps(
                hidden,
                _output_head(causal).weight,
                targets,
                softcap=softcap,
                compute_entropy=compute_entropy,
            )
        per_token_logps = logps.new_zeros(flat_kept.shape).index_copy_(0, idx, logps).view(kept.shape)
        if entropies is None:
            per_token_entropies = None
        else:
            per_token_entropies = (
                entropies.new_zeros(flat_kept.shape).index_copy_(0, idx, entropies).view(kept.shape)
            )
        return per_token_logps, per_token_entropies, outputs


def _token_logps(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    softcap: float = 0.0,
    compute_entropy: bool = True,
) -> tuple[Any, Any]:
    """Per-token log-probabilities and (optionally) entropies through the chunked Triton kernel."""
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
        float(softcap),
        bool(compute_entropy),
    )
    return -losses, entropies


def fused_token_nll(
    hidden: Any,
    weight: Any,
    targets: Any,
    *,
    softcap: float = 0.0,
) -> Any:
    """Single-pass no-grad per-token NLL (float32) via the chunked Triton kernel.

    Skips gradient writes, entropy computation, and full-vocabulary logit materialization.
    Caller must supply CUDA ``hidden`` ``[positions, H]``, 2-D ``weight`` ``[V, H]`` with
    matching dtype (or convertible via ``to(hidden.dtype)``), and 1-D ``targets`` ``[positions]``.
    """
    global _KERNEL
    full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
    positions = hidden.size(0)
    if positions == 0:
        return torch.empty((0,), dtype=torch.float32, device=hidden.device)
    if _KERNEL is None:
        _KERNEL = _build_kernel()
    vocab = full_weight.size(0)
    w = full_weight if full_weight.dtype == hidden.dtype else full_weight.to(hidden.dtype)
    rows = max(1, _ROW_BYTES // hidden.dtype.itemsize)
    chunks = -(-positions // rows)
    size = -(-positions // chunks)
    targets_c = targets.contiguous()
    per_row = torch.empty((1, positions), dtype=torch.float32, device=hidden.device)
    inverse = torch.ones((), dtype=torch.float32, device=hidden.device)
    do_softcap = softcap > 0.0
    cap_val = float(softcap) if do_softcap else 1.0
    kernel = _KERNEL
    with torch.no_grad(), torch.cuda.device(hidden.device):
        for start in range(0, positions, size):
            end = min(start + size, positions)
            logits = torch.mm(hidden[start:end], w.t())
            kernel[(end - start,)](
                logits,
                targets_c,
                inverse,
                per_row,
                start,
                positions,
                logits.stride(0),
                vocab,
                cap_val,
                DO_SOFTCAP=do_softcap,
                COMPUTE_GRAD=False,
                COMPUTE_ENTROPY=False,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            del logits
    return per_row[0]


def _loss(
    hidden: Any,
    weight: Any,
    labels: Any,
    shift_labels: Any,
    num_items: Any,
    rows: int,
    *,
    softcap: float = 0.0,
) -> tuple[Any, Any, Any, Any]:
    """The loss and TRL's three counts (correct tokens, summed entropy, labelled targets)."""
    if shift_labels is None:
        targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
    else:
        targets = shift_labels
    targets = targets.reshape(-1).contiguous()
    counted = (targets != -100).sum()
    divisor = counted.clamp(min=1) if num_items is None else num_items
    loss, sums = _FusedCrossEntropy.apply(
        hidden.reshape(-1, hidden.size(-1)),
        weight,
        targets,
        divisor,
        rows,
        False,
        True,
        float(softcap),
        True,
    )
    return loss, sums[2], sums[1], counted


class _FusedCrossEntropy(torch.autograd.Function):
    """Chunked cross-entropy with hidden-state gradient computed in forward, supporting
    ``final_logit_softcapping`` (``cap * tanh(logits / cap)``) and FSDP2 sharded weights."""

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
        softcap: float = 0.0,
        compute_entropy: bool = True,
    ) -> Any:
        full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        positions, vocab = hidden.size(0), full_weight.size(0)
        w = full_weight.to(hidden.dtype)
        gradient = torch.empty_like(hidden) if need else None
        nll_only = per_token and not need and not compute_entropy
        per_row = torch.empty(
            (1 if nll_only else 3, positions), dtype=torch.float32, device=hidden.device
        )
        inverse = divisor.to(torch.float32).reciprocal()
        chunks = -(-positions // rows)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KERNEL
        do_softcap = softcap > 0.0
        cap_val = float(softcap) if do_softcap else 1.0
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
                    cap_val,
                    DO_SOFTCAP=do_softcap,
                    COMPUTE_GRAD=need,
                    COMPUTE_ENTROPY=compute_entropy,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                if need:
                    gradient[start:end] = torch.mm(logits, w)
                del logits
        ctx.per_token = per_token
        if need:
            ctx.save_for_backward(gradient)
        if per_token:
            if not compute_entropy:
                return (per_row[0] if nll_only else per_row[0].clone()), None
            losses, entropies = per_row[0].clone(), per_row[1].clone()
            ctx.mark_non_differentiable(entropies)
            return losses, entropies
        sums = per_row.sum(dim=1)
        ctx.mark_non_differentiable(sums)
        return sums[0] / divisor, sums

    @staticmethod
    def backward(ctx: Any, grad: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        if ctx.per_token:
            scaled = (gradient * grad.unsqueeze(1)).to(gradient.dtype)
        else:
            scaled = gradient * grad
        return scaled, None, None, None, None, None, None, None, None


def _trial(dtype: Any, vocab: int, device: Any, *, softcap: float = 0.0) -> str | None:
    """Build the kernel and run it once on one row of ``vocab`` logits in ``dtype``."""
    global _KERNEL
    do_softcap = softcap > 0.0
    cap_val = float(softcap) if do_softcap else 1.0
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
                cap_val,
                DO_SOFTCAP=do_softcap,
                COMPUTE_GRAD=True,
                COMPUTE_ENTROPY=True,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is the reason
        lines = str(error).strip().splitlines()
        return f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
    return None


def _build_kernel() -> Any:
    """The Triton row kernel with optional compile-time ``final_logit_softcapping`` and
    single-pass no-grad / no-entropy fast path."""
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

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
        softcap,
        DO_SOFTCAP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base = logits + row * stride
        position = first + row
        target = tl.load(targets + position)
        columns = tl.arange(0, BLOCK)
        if target == -100:
            if COMPUTE_GRAD:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    tl.store(
                        base + at, tl.zeros([BLOCK], logits.dtype.element_ty), mask=at < vocab
                    )
            tl.store(out + position, 0.0)
            if COMPUTE_GRAD or COMPUTE_ENTROPY:
                tl.store(out + count + position, 0.0)
                tl.store(out + 2 * count + position, 0.0)
        else:
            largest = float("-inf")
            total = 0.0
            best = 0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    z = tl.where(inside, softcap * libdevice.tanh(raw / softcap), float("-inf"))
                else:
                    z = tl.where(inside, raw, float("-inf"))
                if COMPUTE_GRAD or COMPUTE_ENTROPY:
                    block_largest, block_best = tl.max(z, 0, return_indices=True)
                    best = tl.where(block_largest > largest, start + block_best, best)
                else:
                    block_largest = tl.max(z, 0)
                grown = tl.maximum(largest, block_largest)
                total = total * tl.exp(largest - grown) + tl.sum(tl.exp(z - grown), 0)
                largest = grown
            lse = largest + tl.log(total)
            picked = tl.load(base + target).to(tl.float32)
            if DO_SOFTCAP:
                picked = softcap * libdevice.tanh(picked / softcap)
            tl.store(out + position, lse - picked)
            if COMPUTE_GRAD or COMPUTE_ENTROPY:
                scale = tl.load(inverse)
                entropy = 0.0
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    inside = at < vocab
                    raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        t = libdevice.tanh(raw / softcap)
                        z = softcap * t
                        d_cap = 1.0 - t * t
                    else:
                        z = raw
                        d_cap = 1.0
                    log_p = z - lse
                    p = tl.exp(log_p)
                    if COMPUTE_ENTROPY:
                        entropy += tl.sum(tl.where(inside, p * log_p, 0.0), 0)
                    if COMPUTE_GRAD:
                        g = tl.where(at == target, p - 1.0, p) * d_cap * scale
                        tl.store(base + at, g.to(logits.dtype.element_ty), mask=inside)
                tl.store(out + count + position, -entropy)
                tl.store(out + 2 * count + position, (best == target).to(tl.float32))

    return cross_entropy_rows


def _loss_with_kl(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    labels: Any,
    shift_labels: Any,
    attention_mask: Any,
    num_items: Any,
    rows: int,
    *,
    kl_coef: float,
    temperature: float = 1.0,
    direction: str = "forward",
    kl_ignore_index: int = -100,
    softcap: float = 0.0,
    ref_weight: Any = None,
) -> tuple[Any, Any, Any, Any, Any, Any]:
    """Fused chunked ``CE + beta * T^2 * KL`` plus TRL counts and unnormalized scaled KL sum."""
    if weight.requires_grad:
        raise ActuatorDefect(
            "_loss_with_kl requires a frozen output head (weight.requires_grad=False); "
            "use fused_chunked_kl_loss for trainable output heads"
        )
    if labels is None and shift_labels is None:
        raise ValueError("_loss_with_kl requires labels or shift_labels")
    if shift_labels is None:
        targets = torch.nn.functional.pad(labels, (0, 1), value=-100)[..., 1:]
        if kl_ignore_index == -100:
            kl_mask = targets != -100
        else:
            kl_targets = torch.nn.functional.pad(labels, (0, 1), value=kl_ignore_index)[..., 1:]
            kl_mask = kl_targets != kl_ignore_index
        if attention_mask is not None and attention_mask.ndim == labels.ndim:
            shifted_attn = torch.nn.functional.pad(attention_mask, (0, 1), value=0)[..., 1:]
            kl_mask = kl_mask & shifted_attn.bool()
    else:
        targets = shift_labels
        kl_mask = targets != kl_ignore_index
        if (
            attention_mask is not None
            and attention_mask.ndim == targets.ndim
            and attention_mask.shape == kl_mask.shape
        ):
            kl_mask = kl_mask & attention_mask.bool()

    targets_flat = targets.reshape(-1).contiguous()
    kl_mask_flat = kl_mask.reshape(-1).to(torch.uint8).contiguous()
    counted = (targets_flat != -100).sum()
    kl_counted = kl_mask_flat.sum(dtype=torch.int64)
    ce_divisor = _as_device_divisor(counted if num_items is None else num_items, h_pol.device)
    kl_divisor = _as_device_divisor(kl_counted if num_items is None else num_items, h_pol.device)

    loss, sums = _FusedCrossEntropyKL.apply(
        h_pol.reshape(-1, h_pol.size(-1)),
        h_ref.detach().reshape(-1, h_ref.size(-1)),
        weight,
        ref_weight,
        targets_flat,
        kl_mask_flat,
        ce_divisor,
        kl_divisor,
        rows,
        float(kl_coef),
        float(temperature),
        direction == "forward",
        True,
        torch.is_grad_enabled() and h_pol.requires_grad,
        float(softcap),
        True,
    )
    return loss, sums[2], sums[1], counted, sums[3], kl_counted


class _FusedCrossEntropyKL(torch.autograd.Function):
    """Chunked logitless Triton ``CE + beta * T^2 * KL`` with hidden-state gradient computed in
    the forward pass (exact Forward KL in 2 passes, exact Reverse KL in 3 passes)."""

    @staticmethod
    def forward(
        ctx: Any,
        h_pol: Any,
        h_ref: Any,
        weight: Any,
        ref_weight: Any,
        targets: Any,
        kl_mask: Any,
        ce_divisor: Any,
        kl_divisor: Any,
        rows: int,
        kl_coef: float,
        temperature: float,
        forward_kl: bool,
        do_ce: bool,
        need_grad: bool,
        softcap: float,
        compute_entropy: bool,
    ) -> Any:
        global _KL_KERNEL
        full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        full_wr = (
            None
            if ref_weight is None
            else (
                full_w
                if ref_weight is weight
                else (
                    ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
                )
            )
        )
        positions = h_pol.size(0)
        if positions == 0:
            zero_loss = h_pol.new_zeros((), dtype=torch.float32)
            zero_sums = torch.zeros(4, dtype=torch.float32, device=h_pol.device)
            if need_grad:
                ctx.save_for_backward(torch.zeros_like(h_pol))
            ctx.mark_non_differentiable(zero_sums)
            return zero_loss, zero_sums

        if _KL_KERNEL is None:
            _KL_KERNEL = _build_kl_kernel()

        vocab = full_w.size(0)
        w_pol = full_w if full_w.dtype == h_pol.dtype else full_w.to(h_pol.dtype)
        h_ref_d = h_ref.detach()
        if full_wr is None:
            w_ref = w_pol
            if h_ref_d.dtype != w_ref.dtype:
                h_ref_d = h_ref_d.to(w_ref.dtype)
        else:
            w_ref = full_wr if full_wr.dtype == h_ref_d.dtype else full_wr.to(h_ref_d.dtype)

        gradient = torch.empty_like(h_pol) if need_grad else None
        per_row = torch.empty((4, positions), dtype=torch.float32, device=h_pol.device)
        ce_div_f32 = _as_device_divisor(ce_divisor, h_pol.device)
        kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
        inv_ce = ce_div_f32.reciprocal()
        beta_t_inv_kl = kl_div_f32.reciprocal() * (float(kl_coef) * float(temperature))

        targets_arg = (
            targets
            if targets is not None
            else torch.empty(1, dtype=torch.int64, device=h_pol.device)
        )
        kl_mask_c = kl_mask.contiguous()
        do_softcap = softcap > 0.0
        cap_val = float(softcap) if do_softcap else 1.0
        unit_temp = temperature == 1.0
        inv_temp = 1.0 / float(temperature)

        chunk_limit = max(1, int(rows))
        chunks = -(-positions // chunk_limit)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KL_KERNEL
        with torch.cuda.device(h_pol.device):
            for start in range(0, positions, size):
                end = min(start + size, positions)
                logits_pol = torch.mm(h_pol[start:end], w_pol.t())
                logits_ref = torch.mm(h_ref_d[start:end], w_ref.t())
                kernel[(end - start,)](
                    logits_pol,
                    logits_ref,
                    targets_arg,
                    kl_mask_c,
                    inv_ce,
                    beta_t_inv_kl,
                    per_row,
                    start,
                    positions,
                    logits_pol.stride(0),
                    logits_ref.stride(0),
                    vocab,
                    inv_temp,
                    cap_val,
                    DO_CE=bool(do_ce),
                    DO_SOFTCAP=do_softcap,
                    FORWARD_KL=bool(forward_kl),
                    UNIT_TEMP=unit_temp,
                    COMPUTE_GRAD=bool(need_grad),
                    COMPUTE_ENTROPY=bool(compute_entropy),
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                del logits_ref
                if need_grad:
                    gradient[start:end] = torch.mm(logits_pol, w_pol)
                del logits_pol

        if need_grad:
            ctx.save_for_backward(gradient)

        sums = per_row.sum(dim=1)
        scale_t2 = float(temperature * temperature) if not unit_temp else 1.0
        kl_sum_scaled = sums[3] * scale_t2
        ce_loss = (sums[0] / ce_div_f32) if do_ce else sums[0].new_zeros(())
        kl_loss = (kl_sum_scaled / kl_div_f32) * float(kl_coef)
        total_loss = ce_loss + kl_loss
        out_sums = torch.stack((sums[0], sums[1], sums[2], kl_sum_scaled))
        ctx.mark_non_differentiable(out_sums)
        return total_loss, out_sums

    @staticmethod
    def backward(ctx: Any, grad_loss: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        scaled = (gradient * grad_loss).to(gradient.dtype)
        return (
            scaled,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
            None,
        )


def _build_kl_kernel() -> Any:
    """Triton row kernel fusing cross-entropy and Forward/Reverse KL with optional softcapping
    and temperature scaling.

    - Forward KL (``FORWARD_KL=True``): 2 passes over logits per row; exact bounded gradient
      ``(beta * T / N_kl) * (p_pol^(T) - p_ref^(T)) * d_cap``.
    - Reverse KL (``FORWARD_KL=False``): 3 passes over logits per row (Pass 1 online LSE, Pass 2
      exact scalar ``kl_t``, Pass 3 exact gradient
      ``(beta * T / N_kl) * p_pol^(T) * ((log p_pol^(T) - log p_ref^(T)) - kl_t) * d_cap``).
    """
    import triton
    import triton.language as tl
    from triton.language.extra import libdevice

    @triton.jit(do_not_specialize=["first", "count", "inv_temp", "softcap"])
    def cross_entropy_kl_rows(
        logits_pol,
        logits_ref,
        targets,
        kl_mask,
        inv_ce,
        beta_t_inv_kl,
        out,
        first,
        count,
        stride_pol,
        stride_ref,
        vocab,
        inv_temp,
        softcap,
        DO_CE: tl.constexpr,
        DO_SOFTCAP: tl.constexpr,
        FORWARD_KL: tl.constexpr,
        UNIT_TEMP: tl.constexpr,
        COMPUTE_GRAD: tl.constexpr,
        COMPUTE_ENTROPY: tl.constexpr,
        BLOCK: tl.constexpr,
    ):
        row = tl.program_id(0).to(tl.int64)
        base_pol = logits_pol + row * stride_pol
        base_ref = logits_ref + row * stride_ref
        position = first + row
        p0 = out + position
        p1 = p0 + count
        p2 = p1 + count
        p3 = p2 + count
        columns = tl.arange(0, BLOCK)

        kl_flag = tl.load(kl_mask + position)
        is_kl = kl_flag != 0
        if DO_CE:
            target = tl.load(targets + position)
            is_ce = target != -100
            skip_row = (target == -100) & (kl_flag == 0)
        else:
            skip_row = kl_flag == 0

        if skip_row:
            if COMPUTE_GRAD:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    tl.store(
                        base_pol + at,
                        tl.zeros([BLOCK], logits_pol.dtype.element_ty),
                        mask=at < vocab,
                    )
            tl.store(p0, 0.0)
            tl.store(p1, 0.0)
            tl.store(p2, 0.0)
            tl.store(p3, 0.0)
        else:
            zero_f32 = tl.full((), 0.0, tl.float32)
            m_pol = zero_f32 + float("-inf")
            d_pol = zero_f32
            best = 0

            m_pol_t = zero_f32 + float("-inf")
            d_pol_t = zero_f32

            m_ref_t = zero_f32 + float("-inf")
            d_ref_t = zero_f32

            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    z_p_raw = softcap * libdevice.tanh(raw_p / softcap)
                else:
                    z_p_raw = raw_p

                if DO_CE or UNIT_TEMP:
                    z_p = tl.where(inside, z_p_raw, float("-inf"))
                    if DO_CE:
                        blk_m, blk_best = tl.max(z_p, 0, return_indices=True)
                        best = tl.where(blk_m > m_pol, start + blk_best, best)
                    else:
                        blk_m = tl.max(z_p, 0)
                    grown = tl.maximum(m_pol, blk_m)
                    d_pol = d_pol * tl.exp(m_pol - grown) + tl.sum(tl.exp(z_p - grown), 0)
                    m_pol = grown

                if not UNIT_TEMP:
                    z_p_t = tl.where(inside, z_p_raw * inv_temp, float("-inf"))
                    blk_m_pt = tl.max(z_p_t, 0)
                    grown_pt = tl.maximum(m_pol_t, blk_m_pt)
                    d_pol_t = d_pol_t * tl.exp(m_pol_t - grown_pt) + tl.sum(
                        tl.exp(z_p_t - grown_pt), 0
                    )
                    m_pol_t = grown_pt

                if is_kl:
                    raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                    else:
                        z_r_raw = raw_r
                    if UNIT_TEMP:
                        z_r_t = tl.where(inside, z_r_raw, float("-inf"))
                    else:
                        z_r_t = tl.where(inside, z_r_raw * inv_temp, float("-inf"))
                    blk_m_rt = tl.max(z_r_t, 0)
                    grown_rt = tl.maximum(m_ref_t, blk_m_rt)
                    d_ref_t = d_ref_t * tl.exp(m_ref_t - grown_rt) + tl.sum(
                        tl.exp(z_r_t - grown_rt), 0
                    )
                    m_ref_t = grown_rt

            if DO_CE or UNIT_TEMP:
                lse_pol = m_pol + tl.log(d_pol)
            else:
                lse_pol = zero_f32

            if UNIT_TEMP:
                lse_pol_t = lse_pol
            else:
                lse_pol_t = m_pol_t + tl.log(d_pol_t)

            safe_d_ref = tl.where(is_kl, d_ref_t, 1.0)
            lse_ref_t = tl.where(is_kl, m_ref_t + tl.log(safe_d_ref), 0.0)

            if DO_CE:
                if is_ce:
                    picked = tl.load(base_pol + target).to(tl.float32)
                    if DO_SOFTCAP:
                        picked = softcap * libdevice.tanh(picked / softcap)
                    tl.store(p0, lse_pol - picked)
                    tl.store(p2, (best == target).to(tl.float32))
                else:
                    tl.store(p0, 0.0)
                    tl.store(p2, 0.0)
            else:
                tl.store(p0, 0.0)
                tl.store(p2, 0.0)

            kl_t = zero_f32
            if not FORWARD_KL:  # noqa: SIM102 - keep Triton constexpr guard separate from runtime tensor
                if is_kl:
                    for start in range(0, vocab, BLOCK):
                        at = start + columns
                        inside = at < vocab
                        raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                        raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                        if DO_SOFTCAP:
                            z_p_raw = softcap * libdevice.tanh(raw_p / softcap)
                            z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                        else:
                            z_p_raw = raw_p
                            z_r_raw = raw_r
                        if UNIT_TEMP:
                            log_pt = z_p_raw - lse_pol_t
                            log_qt = z_r_raw - lse_ref_t
                        else:
                            log_pt = z_p_raw * inv_temp - lse_pol_t
                            log_qt = z_r_raw * inv_temp - lse_ref_t
                        p_t = tl.exp(log_pt)
                        kl_t += tl.sum(tl.where(inside, p_t * (log_pt - log_qt), 0.0), 0)

            if DO_CE:
                ce_scale = tl.where(is_ce, tl.load(inv_ce), 0.0)
            else:
                ce_scale = zero_f32
            kl_scale = tl.where(is_kl, tl.load(beta_t_inv_kl), 0.0)
            entropy = zero_f32
            need_final = COMPUTE_GRAD or (DO_CE and COMPUTE_ENTROPY) or FORWARD_KL

            if need_final:
                for start in range(0, vocab, BLOCK):
                    at = start + columns
                    inside = at < vocab
                    raw_p = tl.load(base_pol + at, mask=inside, other=0.0).to(tl.float32)
                    if DO_SOFTCAP:
                        t_p = libdevice.tanh(raw_p / softcap)
                        z_p_raw = softcap * t_p
                        d_cap = 1.0 - t_p * t_p
                    else:
                        z_p_raw = raw_p
                        d_cap = 1.0

                    if COMPUTE_GRAD:
                        g = tl.zeros([BLOCK], tl.float32)

                    if DO_CE:
                        log_p = z_p_raw - lse_pol
                        p = tl.exp(log_p)
                        if COMPUTE_ENTROPY:  # noqa: SIM102 - Triton constexpr + runtime guard
                            if is_ce:
                                entropy += tl.sum(tl.where(inside, p * log_p, 0.0), 0)
                        if COMPUTE_GRAD:  # noqa: SIM102 - Triton constexpr + runtime guard
                            if is_ce:
                                g += tl.where(at == target, p - 1.0, p) * ce_scale

                    if is_kl:
                        raw_r = tl.load(base_ref + at, mask=inside, other=0.0).to(tl.float32)
                        if DO_SOFTCAP:
                            z_r_raw = softcap * libdevice.tanh(raw_r / softcap)
                        else:
                            z_r_raw = raw_r
                        if UNIT_TEMP:
                            log_pt = z_p_raw - lse_pol_t
                            log_qt = z_r_raw - lse_ref_t
                        else:
                            log_pt = z_p_raw * inv_temp - lse_pol_t
                            log_qt = z_r_raw * inv_temp - lse_ref_t

                        if FORWARD_KL:
                            q_t = tl.exp(log_qt)
                            kl_t += tl.sum(tl.where(inside, q_t * (log_qt - log_pt), 0.0), 0)
                            if COMPUTE_GRAD:
                                if DO_CE and UNIT_TEMP:
                                    p_t = p
                                else:
                                    p_t = tl.exp(log_pt)
                                g += (p_t - q_t) * kl_scale
                        else:
                            if COMPUTE_GRAD:
                                if DO_CE and UNIT_TEMP:
                                    p_t = p
                                else:
                                    p_t = tl.exp(log_pt)
                                g += p_t * ((log_pt - log_qt) - kl_t) * kl_scale

                    if COMPUTE_GRAD:
                        g = g * d_cap
                        tl.store(base_pol + at, g.to(logits_pol.dtype.element_ty), mask=inside)

            tl.store(p1, -entropy)
            tl.store(p3, kl_t)

    return cross_entropy_kl_rows


class _ChunkedTorchKL(torch.autograd.Function):
    """Memory-bounded chunked PyTorch KL fallback for CPU, MPS, fp16, or non-Triton CUDA when
    ``weight`` is frozen."""

    @staticmethod
    def forward(
        ctx: Any,
        h_pol: Any,
        h_ref: Any,
        weight: Any,
        ref_weight: Any,
        mask: Any,
        kl_divisor: Any,
        rows: int,
        kl_coef: float,
        temperature: float,
        forward_kl: bool,
        need_grad: bool,
        softcap: float,
    ) -> Any:
        import torch.nn.functional as F

        full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        full_wr = (
            None
            if ref_weight is None
            else (
                full_w
                if ref_weight is weight
                else (
                    ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
                )
            )
        )
        positions = h_pol.size(0)
        if positions == 0:
            zero = h_pol.new_zeros((), dtype=torch.float32)
            zero_f32 = torch.zeros((), dtype=torch.float32, device=h_pol.device)
            if need_grad:
                ctx.save_for_backward(torch.zeros_like(h_pol))
                ctx.input_dtype = h_pol.dtype
            ctx.mark_non_differentiable(zero_f32)
            return zero, zero_f32

        w_pol = full_w if full_w.dtype == h_pol.dtype else full_w.to(h_pol.dtype)
        h_ref_d = h_ref.detach()
        if full_wr is None:
            w_ref = w_pol
            if h_ref_d.dtype != w_ref.dtype:
                h_ref_d = h_ref_d.to(w_ref.dtype)
        else:
            w_ref = full_wr if full_wr.dtype == h_ref_d.dtype else full_wr.to(h_ref_d.dtype)

        fp16_autocast = (
            torch.is_autocast_enabled(h_pol.device.type)
            and torch.get_autocast_dtype(h_pol.device.type) == torch.float16
        )
        keep_fp32_grad = need_grad and (h_pol.dtype == torch.float16 or fp16_autocast)
        grad_dtype = torch.float32 if keep_fp32_grad else h_pol.dtype
        gradient = (
            torch.empty(h_pol.shape, dtype=grad_dtype, device=h_pol.device) if need_grad else None
        )
        w_grad = full_w.float() if keep_fp32_grad else w_pol

        kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
        beta_t_inv_kl = kl_div_f32.reciprocal() * (float(kl_coef) * float(temperature))
        inv_t = 1.0 / float(temperature)
        do_softcap = softcap > 0.0
        chunk_limit = max(1, int(rows))
        kl_sum = torch.zeros((), dtype=torch.float32, device=h_pol.device)

        with torch.no_grad():
            for start in range(0, positions, chunk_limit):
                end = min(start + chunk_limit, positions)
                raw_p = torch.mm(h_pol[start:end], w_pol.t()).float()
                raw_r = torch.mm(h_ref_d[start:end], w_ref.t()).float()
                if do_softcap:
                    t_p = torch.tanh(raw_p / softcap)
                    z_p = softcap * t_p
                    d_cap: Any = 1.0 - t_p * t_p
                    z_r = softcap * torch.tanh(raw_r / softcap)
                else:
                    z_p = raw_p
                    d_cap = 1.0
                    z_r = raw_r
                log_p = F.log_softmax(z_p * inv_t, dim=-1)
                log_r = F.log_softmax(z_r * inv_t, dim=-1)
                m = mask[start:end].to(dtype=torch.float32)

                if forward_kl:
                    q = log_r.exp()
                    kl_tok = (q * (log_r - log_p)).sum(dim=-1)
                    if need_grad:
                        g = (log_p.exp() - q) * d_cap * (m * beta_t_inv_kl).unsqueeze(1)
                else:
                    p = log_p.exp()
                    diff = log_p - log_r
                    kl_tok = (p * diff).sum(dim=-1)
                    if need_grad:
                        g = p * (diff - kl_tok.unsqueeze(1)) * d_cap * (m * beta_t_inv_kl).unsqueeze(1)

                kl_sum = kl_sum + (kl_tok * m).sum()
                if need_grad:
                    if keep_fp32_grad:
                        with torch.amp.autocast(device_type=h_pol.device.type, enabled=False):
                            gradient[start:end] = torch.mm(g.float(), w_grad)
                    else:
                        gradient[start:end] = torch.mm(g.to(w_grad.dtype), w_grad)
                del raw_p, raw_r, z_p, z_r, log_p, log_r

        if need_grad:
            ctx.save_for_backward(gradient)
            ctx.input_dtype = h_pol.dtype

        scale_t2 = float(temperature * temperature) if temperature != 1.0 else 1.0
        kl_sum_scaled = kl_sum * scale_t2
        loss = (kl_sum_scaled / kl_div_f32) * float(kl_coef)
        ctx.mark_non_differentiable(kl_sum_scaled)
        return loss, kl_sum_scaled

    @staticmethod
    def backward(ctx: Any, grad_loss: Any, _: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        scaled = (gradient * grad_loss).to(ctx.input_dtype)
        return scaled, None, None, None, None, None, None, None, None, None, None, None


def _chunked_torch_kl_trainable_head(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    ref_weight: Any,
    mask: Any,
    kl_divisor: Any,
    rows: int,
    *,
    kl_coef: float,
    temperature: float,
    forward_kl: bool,
    softcap: float,
) -> tuple[Any, Any]:
    """Differentiable memory-bounded chunked PyTorch KL fallback when ``weight.requires_grad`` is
    true."""
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
    if ref_weight is None:
        full_wr = None
    elif ref_weight is weight:
        full_wr = full_w.detach()
    else:
        with torch.no_grad():
            full_wr = (
                ref_weight.full_tensor() if hasattr(ref_weight, "full_tensor") else ref_weight
            ).detach()

    need_grad = torch.is_grad_enabled() and (h_pol.requires_grad or full_w.requires_grad)
    positions = h_pol.size(0)
    if positions == 0:
        if need_grad:
            zero = h_pol.sum().float() * 0.0 + full_w.sum().float() * 0.0
        else:
            zero = h_pol.new_zeros((), dtype=torch.float32)
        return zero, torch.zeros((), dtype=torch.float32, device=h_pol.device)

    w_pol = full_w if full_w.dtype == h_pol.dtype else full_w.to(h_pol.dtype)
    h_ref_d = h_ref.detach()
    if full_wr is None:
        w_ref = w_pol.detach()
    else:
        w_ref = full_wr if full_wr.dtype == h_ref_d.dtype else full_wr.to(h_ref_d.dtype)
    if h_ref_d.dtype != w_ref.dtype:
        h_ref_d = h_ref_d.to(w_ref.dtype)

    kl_div_f32 = _as_device_divisor(kl_divisor, h_pol.device)
    inv_t = 1.0 / float(temperature)
    do_softcap = softcap > 0.0
    chunk_limit = max(1, int(rows))

    def _chunk_kl(hp: Any, wp: Any, hr: Any, wr: Any, m_chunk: Any) -> Any:
        z_p = torch.mm(hp, wp.t()).float()
        with torch.no_grad():
            z_r = torch.mm(hr, wr.t()).float()
            if do_softcap:
                z_r = softcap * torch.tanh(z_r / softcap)
            log_r = F.log_softmax(z_r * inv_t, dim=-1)
        if do_softcap:
            z_p = softcap * torch.tanh(z_p / softcap)
        log_p = F.log_softmax(z_p * inv_t, dim=-1)
        m_f = m_chunk.to(dtype=torch.float32)
        if forward_kl:
            kl_tok = (log_r.exp() * (log_r - log_p)).sum(dim=-1)
        else:
            kl_tok = (log_p.exp() * (log_p - log_r)).sum(dim=-1)
        return (kl_tok * m_f).sum()

    kl_sum: Any = None
    for start in range(0, positions, chunk_limit):
        end = min(start + chunk_limit, positions)
        if need_grad:
            chunk_val = _ckpt.checkpoint(
                _chunk_kl,
                h_pol[start:end],
                w_pol,
                h_ref_d[start:end],
                w_ref,
                mask[start:end],
                use_reentrant=False,
            )
        else:
            chunk_val = _chunk_kl(
                h_pol[start:end],
                w_pol,
                h_ref_d[start:end],
                w_ref,
                mask[start:end],
            )
        kl_sum = chunk_val if kl_sum is None else kl_sum + chunk_val

    scale_t2 = float(temperature * temperature) if temperature != 1.0 else 1.0
    kl_sum_scaled = kl_sum * scale_t2
    loss = (kl_sum_scaled / kl_div_f32) * float(kl_coef)
    return loss, kl_sum_scaled.detach()


def fused_chunked_kl_loss(
    h_pol: Any,
    h_ref: Any,
    weight: Any,
    mask: Any = None,
    *,
    kl_coef: float = 1.0,
    temperature: float = 1.0,
    softcap: float = 0.0,
    direction: str = "forward",
    chunk_rows: int | None = None,
    ref_weight: Any = None,
    return_stats: bool = False,
) -> Any:
    """Chunked logitless KL loss ``kl_coef * T^2 * mean_masked_KL(h_pol, h_ref)``.

    Uses the Triton :class:`_FusedCrossEntropyKL` kernel (``DO_CE=False``) on CUDA when ``weight``
    is a frozen 2-D matrix (not fp16 with grad) and Triton is installed, and automatically falls
    back to memory-bounded chunked PyTorch on CPU, MPS, fp16 GradScaler, or trainable ``weight``.

    Accepts ``h_pol`` / ``h_ref`` of shape ``[P, H]`` or ``[B, S, H]`` and an optional boolean or
    uint8 ``mask`` of shape ``[P]`` or ``[B, S]`` (``None`` includes every position). When
    ``return_stats=True``, returns ``(loss, kl_sum_scaled, valid_count)`` as device scalars with
    zero host synchronization.
    """
    if not math.isfinite(kl_coef) or kl_coef < 0.0:
        raise ValueError(f"kl_coef must be finite and >= 0, got {kl_coef}")
    if not math.isfinite(temperature) or temperature <= 0.0:
        raise ValueError(f"temperature must be finite and > 0, got {temperature}")
    if not math.isfinite(softcap) or softcap < 0.0:
        raise ValueError(f"softcap must be finite and >= 0, got {softcap}")
    if direction not in ("forward", "reverse"):
        raise ValueError(f"direction must be 'forward' or 'reverse', got {direction!r}")
    if h_pol.shape != h_ref.shape:
        raise ValueError(
            f"h_pol and h_ref must have identical shapes, got {tuple(h_pol.shape)} vs {tuple(h_ref.shape)}"
        )

    h_pol_flat = h_pol.reshape(-1, h_pol.size(-1))
    h_ref_flat = h_ref.detach().reshape(-1, h_ref.size(-1))
    positions = h_pol_flat.size(0)
    if mask is None:
        mask_flat = torch.ones((positions,), dtype=torch.uint8, device=h_pol.device)
    else:
        mask_flat = mask.reshape(-1).ne(0).to(device=h_pol.device, dtype=torch.uint8).contiguous()
        if mask_flat.numel() != positions:
            raise ValueError(
                f"mask has {mask_flat.numel()} elements, expected {positions} to match h_pol"
            )

    valid_count = mask_flat.sum(dtype=torch.int64)
    kl_divisor = _as_device_divisor(valid_count, h_pol.device)
    rows = (
        max(1, int(chunk_rows))
        if chunk_rows is not None
        else max(1, (_ROW_BYTES // 2) // max(1, h_pol.dtype.itemsize))
    )
    need_grad = torch.is_grad_enabled() and h_pol.requires_grad
    forward_kl = direction == "forward"

    if ref_weight is not None and ref_weight.size(0) != weight.size(0):
        raise ValueError(
            f"weight and ref_weight must share vocab dimension, got {weight.size(0)} vs {ref_weight.size(0)}"
        )

    fp16_autocast = (
        torch.is_autocast_enabled(h_pol.device.type)
        and torch.get_autocast_dtype(h_pol.device.type) == torch.float16
    )
    can_triton = (
        h_pol.is_cuda
        and weight.device == h_pol.device
        and weight.dim() == 2
        and not weight.requires_grad
        and (
            ref_weight is None
            or (
                ref_weight.device == h_pol.device
                and ref_weight.dim() == 2
                and not ref_weight.requires_grad
            )
        )
        and not ((h_pol.dtype == torch.float16 or fp16_autocast) and need_grad)
        and importlib.util.find_spec("triton") is not None
    )

    if can_triton:
        loss, sums = _FusedCrossEntropyKL.apply(
            h_pol_flat,
            h_ref_flat,
            weight,
            ref_weight,
            None,
            mask_flat,
            kl_divisor,
            kl_divisor,
            rows,
            float(kl_coef),
            float(temperature),
            forward_kl,
            False,
            need_grad,
            float(softcap),
            False,
        )
        kl_sum_scaled = sums[3]
    elif weight.requires_grad:
        loss, kl_sum_scaled = _chunked_torch_kl_trainable_head(
            h_pol_flat,
            h_ref_flat,
            weight,
            ref_weight,
            mask_flat,
            kl_divisor,
            rows,
            kl_coef=float(kl_coef),
            temperature=float(temperature),
            forward_kl=forward_kl,
            softcap=float(softcap),
        )
    else:
        loss, kl_sum_scaled = _ChunkedTorchKL.apply(
            h_pol_flat,
            h_ref_flat,
            weight,
            ref_weight,
            mask_flat,
            kl_divisor,
            rows,
            float(kl_coef),
            float(temperature),
            forward_kl,
            need_grad,
            float(softcap),
        )

    if return_stats:
        return loss, kl_sum_scaled, valid_count
    return loss
