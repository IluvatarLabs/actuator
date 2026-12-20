"""SFT and DPO fused cross-entropy with hidden-state gradients computed in the forward pass (``fused_loss``).

TRL 1.19's ``SFTTrainer`` and ``DPOTrainer`` patch the causal LM with ``add_fused_lm_head``
(``trl.trainer.utils``): ``model(..., labels=labels, fused_lm_head=True)`` runs the decoder
stack and projects through the output head in tiles via TRL's ``ChunkedLogProbFunction``,
whose backward pass recomputes every chunk's logits before the head's backward product.
:func:`install` replaces that ``_fused_forward`` method on the same object with one that runs
the decoder stack the same way and computes the same :class:`FusedCausalLMOutput` with the
hidden-state gradient made in the forward pass; the backward only scales that gradient. The
head is read twice per chunk (once for logits and once for ``dL/dh``) with no recompute, and
no full-vocabulary logits tensor is retained for backward.

**The arithmetic.** With hidden states ``h_t``, the head ``W`` (V x H, frozen), and target
``y_t`` (the next-token label, or ``-100`` when ignored):

    z_t = h_t W^T,   nll_t = logsumexp(z_t) - z_t[y_t]   (0 when y_t == -100),
    d(nll_t)/dz_t = softmax(z_t) - onehot(y_t)   (0 when y_t == -100),
    d(nll_t)/dh_t = (d(nll_t)/dz_t) W.

On SFT, every shifted position goes through both products (ignored positions getting zero
gradient) so no shape depends on the labels and nothing synchronizes to the host. On DPO,
training forwards compact the active completion positions (where ``labels != -100``) and
compute ``log_probs``, ``entropy``, ``mean_logits``, and ``is_top1`` in the forward pass,
while ``torch.no_grad()`` reference forwards take the single-pass :func:`fused_token_nll`
kernel with zero gradient buffer and zero metric overhead.

**Where TRL's forward runs.** Every call with ``fused_lm_head=False`` (generation, evaluation
with logits, distillation, preservation KL), every non-training call on a policy model, and
any call passing ``support_ids`` or ``score_ids`` delegates straight to TRL's ``_fused_forward``.
:func:`install` stands aside cleanly (and says why) for trainers other than ``SFTTrainer`` and
``DPOTrainer``, non-NLL SFT ``loss_type``, custom ``compute_loss_func``, label smoothing,
WPO ``use_weighting``, models without an eligible frozen CUDA output head (:func:`_head_problem`),
float16 mixed precision (where loss scaling applies after forward rounding), or where Triton
cannot run.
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

__all__ = [
    "_project_packed_head_tiled",
    "fused_chunked_kl_loss",
    "fused_token_nll",
    "install",
    "packed_chunked_causal_lm_loss",
    "packed_chunked_per_token_logps",
]

_ROW_BYTES = 1024
"""Bytes of logits per vocabulary entry one chunk may hold: 512 positions of 16-bit logits or 256
of float32 ones."""

_BLOCK = 4096
"""Vocabulary entries one step of the kernel reads."""

_KERNEL: Any = None
"""The Triton CE kernel, built on the first :func:`install` that gets as far as running it."""

_KL_KERNEL: Any = None
"""The Triton fused CE+KL kernel, built lazily on the first fused preservation KL call."""

_DONE = "TRL's fused LM head runs"

_DPO_DONE = "TRL's fused DPO LM head runs"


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


def _logit_scale_of(target: Any) -> float:
    """Read post-head logit multiplier matching TRL 1.19 ``add_fused_lm_head`` (1.0 when absent)."""
    config = getattr(target, "config", None)
    if config is None:
        return 1.0
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    for attr in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        val = getattr(text, attr, None)
        if isinstance(val, (int, float)) and not isinstance(val, bool):
            return float(val)
    logits_scaling = getattr(text, "logits_scaling", None)
    if isinstance(logits_scaling, (int, float)) and not isinstance(logits_scaling, bool):
        if getattr(text, "model_type", None) == "hyperclovax":
            return float(logits_scaling)
        if float(logits_scaling) != 0.0:
            return 1.0 / float(logits_scaling)
    return 1.0


def _has_fused_forward(target: Any) -> bool:
    """Whether TRL 1.19's ``add_fused_lm_head`` patched ``target.forward``."""
    previous = vars(target).get("forward")
    code = getattr(getattr(previous, "__func__", None), "__code__", None)
    return code is not None and (
        code.co_name == "_fused_forward"
        or "fused_lm_head" in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    )


def _divisor(mask: Any, num_items_in_batch: Any) -> Any:
    """Safe denominator matching TRL 1.19's ``add_fused_lm_head`` without host sync."""
    if num_items_in_batch is None:
        return mask.sum().clamp(min=1)
    if isinstance(num_items_in_batch, torch.Tensor):
        return num_items_in_batch.clamp(min=1)
    return max(1, num_items_in_batch)


def _moe_aux_loss(
    backbone_outputs: Any,
    text_config: Any,
    attention_mask: Any,
    router_aux_loss_coef: Any,
    loss: Any,
) -> tuple[Any, Any]:
    """Compute MoE load-balancing auxiliary loss identically to TRL 1.19's ``add_fused_lm_head``."""
    aux_loss = None
    router_logits = getattr(backbone_outputs, "router_logits", None)
    if router_logits is not None:
        if isinstance(router_logits, torch.Tensor):
            valid: tuple[Any, ...] = (router_logits,)
        else:
            valid = tuple(x for x in router_logits if isinstance(x, torch.Tensor))
        if valid:
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            num_experts = valid[0].shape[-1]
            top_k = getattr(text_config, "num_experts_per_tok", None)
            if num_experts and top_k:
                aux_loss = load_balancing_loss_func(
                    valid, num_experts, top_k, attention_mask
                )
    if aux_loss is None:
        aux_loss = loss.new_zeros(())
    coef = (
        (getattr(text_config, "router_aux_loss_coef", 0.0) or 0.0)
        if router_aux_loss_coef is None
        else router_aux_loss_coef
    )
    if isinstance(aux_loss, torch.Tensor):
        loss = loss + coef * aux_loss.to(loss.device)
    return loss, aux_loss


def _install_fused_forward(
    target: Any,
    *,
    softcap: float,
    compact_dpo: bool,
    ref_only: bool = False,
    trainer_ref: Any = None,
) -> None:
    """Replace TRL 1.19's ``_fused_forward`` on ``target`` with Actuator's Triton fused head."""
    from trl.trainer.utils import FusedCausalLMOutput

    previous = vars(target).get("forward")
    config = getattr(target, "config", None)
    text_config = (
        config.get_text_config()
        if config is not None and hasattr(config, "get_text_config")
        else config
    )

    def forward(
        self: Any,
        *args: Any,
        fused_lm_head: bool = False,
        labels: Any = None,
        shift_labels: Any = None,
        num_items_in_batch: Any = None,
        support_ids: Any = None,
        score_ids: Any = None,
        router_aux_loss_coef: Any = None,
        **kwargs: Any,
    ) -> Any:
        if (
            not fused_lm_head
            or (not ref_only and not self.training)
            or (labels is None and shift_labels is None)
            or support_ids is not None
            or score_ids is not None
        ):
            return previous(
                *args,
                fused_lm_head=fused_lm_head,
                labels=labels,
                shift_labels=shift_labels,
                num_items_in_batch=num_items_in_batch,
                support_ids=support_ids,
                score_ids=score_ids,
                router_aux_loss_coef=router_aux_loss_coef,
                **kwargs,
            )

        kwargs["use_cache"] = False
        if getattr(text_config, "output_router_logits", False):
            kwargs.setdefault("output_router_logits", True)
        backbone_outputs = self.base_model(*args, **kwargs)
        head = _output_head(self)
        weight = head.weight

        tr = trainer_ref() if trainer_ref is not None else None
        kl_ctx = getattr(tr, "_actuator_fused_kl_context", None) if tr is not None else None
        anchor = getattr(tr, "_actuator_preserve_anchor", None) if tr is not None else None
        use_fused_kl = (
            not compact_dpo
            and not ref_only
            and self.training
            and torch.is_grad_enabled()
            and not weight.requires_grad
            and kl_ctx is not None
            and tr is not None
            and bool(getattr(tr, "_actuator_fused_kl_active", False))
            and anchor is not None
            and anchor.config.fused
        )

        if use_fused_kl:
            kl_step, kl_num_items = kl_ctx
            effective_num_items = (
                num_items_in_batch if num_items_in_batch is not None else kl_num_items
            )
            ref_decoder_kwargs = {
                k: v
                for k, v in kwargs.items()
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
                    ref_out = ref_causal.base_model(*args, **ref_decoder_kwargs)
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
                    ref_out = self.base_model(*args, **ref_decoder_kwargs)

            h_pol = backbone_outputs.last_hidden_state
            h_ref = ref_out.last_hidden_state
            try:
                if h_ref.shape != h_pol.shape:
                    raise ActuatorDefect(
                        f"fused preservation KL received mismatched hidden-state shapes: "
                        f"policy {tuple(h_pol.shape)} vs reference {tuple(h_ref.shape)}"
                    )
                full_w = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
                if h_pol.device != full_w.device:
                    h_pol = h_pol.to(full_w.device)
                if h_ref.device != h_pol.device:
                    h_ref = h_ref.to(h_pol.device)
                if ref_head_weight is not None and ref_head_weight.device != h_pol.device:
                    ref_head_weight = ref_head_weight.to(h_pol.device)
                dev_type = h_pol.device.type
                kl_dtype = (
                    torch.get_autocast_dtype(dev_type)
                    if torch.is_autocast_enabled(dev_type)
                    else h_pol.dtype
                )
                kl_rows = max(1, (_ROW_BYTES // 2) // max(1, kl_dtype.itemsize))
                attn_mask = kwargs.get("attention_mask")
                loss, correct, entropy_sum, counted, kl_sum_scaled, kl_counted = _loss_with_kl(
                    h_pol if h_pol.dtype == kl_dtype else h_pol.to(kl_dtype),
                    h_ref if h_ref.dtype == kl_dtype else h_ref.to(kl_dtype),
                    full_w,
                    labels.to(h_pol.device) if labels is not None else None,
                    shift_labels.to(h_pol.device) if shift_labels is not None else None,
                    attn_mask.to(h_pol.device) if attn_mask is not None else None,
                    effective_num_items,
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
                step=kl_step,
                kl_coef=anchor.kl_coef,
            )
            aux_loss = None
            if kwargs.get("output_router_logits"):
                _, aux_loss = _moe_aux_loss(
                    backbone_outputs,
                    text_config,
                    kwargs.get("attention_mask"),
                    0.0,
                    loss,
                )
            fused_out = FusedCausalLMOutput(
                loss=loss,
                log_probs=None,
                entropy=entropy_sum,
                log_sum_sq_probs=None,
                mean_logits=None,
                is_top1=correct,
                score_log_probs=None,
                label_mask=counted,
                aux_loss=aux_loss,
            )
            fused_out._actuator_fused_kl_stats = (correct, entropy_sum, counted)
            return fused_out

        if shift_labels is None:
            hidden_states = backbone_outputs.last_hidden_state[:, :-1]
            targets_2d = labels[:, 1:]
        else:
            hidden_states = backbone_outputs.last_hidden_state
            targets_2d = shift_labels

        weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        hidden_states = hidden_states.to(weight.device)
        targets_2d = targets_2d.to(weight.device)
        mask = targets_2d != -100

        if compact_dpo:
            if (not ref_only) and torch.is_grad_enabled():
                hidden_kept = hidden_states[mask]
                targets_kept = targets_2d[mask]
                need = hidden_kept.requires_grad
                losses, entropies, top1, means = _FusedCrossEntropy.apply(
                    hidden_kept,
                    weight,
                    targets_kept.contiguous(),
                    torch.ones((), dtype=torch.float32, device=hidden_kept.device),
                    True,
                    need,
                    float(softcap),
                    True,
                    True,
                )
                neg_losses = -losses
                log_probs = neg_losses.new_zeros(mask.shape).masked_scatter(mask, neg_losses)
                entropy = entropies.new_zeros(mask.shape).masked_scatter(mask, entropies)
                is_top1 = top1.new_zeros(mask.shape, dtype=torch.bool).masked_scatter(mask, top1)
                mean_logits = means.new_zeros(mask.shape).masked_scatter(mask, means)
            else:
                flat_kept = mask.reshape(-1)
                idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
                dev_type = hidden_states.device.type
                compute_dtype = (
                    torch.get_autocast_dtype(dev_type)
                    if torch.is_autocast_enabled(dev_type)
                    else hidden_states.dtype
                )
                hidden_kept = (
                    hidden_states.reshape(-1, hidden_states.size(-1))
                    .index_select(0, idx)
                    .to(compute_dtype)
                )
                targets_kept = targets_2d.reshape(-1).index_select(0, idx)
                nll = fused_token_nll(hidden_kept, weight, targets_kept, softcap=softcap)
                log_probs = (
                    nll.new_zeros(flat_kept.shape).index_copy_(0, idx, -nll).view(mask.shape)
                )
                entropy = None
                is_top1 = None
                mean_logits = None
        else:
            flat_hidden = hidden_states.reshape(-1, hidden_states.size(-1))
            flat_targets = targets_2d.reshape(-1).contiguous()
            need = torch.is_grad_enabled() and flat_hidden.requires_grad
            losses, entropies, top1, _ = _FusedCrossEntropy.apply(
                flat_hidden,
                weight,
                flat_targets,
                torch.ones((), dtype=torch.float32, device=flat_hidden.device),
                True,
                need,
                float(softcap),
                True,
                False,
            )
            log_probs = (-losses).view(mask.shape)
            entropy = entropies.view(mask.shape)
            is_top1 = top1.view(mask.shape)
            mean_logits = None

        loss = -log_probs.sum() / _divisor(mask, num_items_in_batch)
        aux_loss = None
        if kwargs.get("output_router_logits"):
            loss, aux_loss = _moe_aux_loss(
                backbone_outputs,
                text_config,
                kwargs.get("attention_mask"),
                router_aux_loss_coef,
                loss,
            )
        return FusedCausalLMOutput(
            loss=loss,
            log_probs=log_probs,
            entropy=entropy,
            log_sum_sq_probs=None,
            mean_logits=mean_logits,
            is_top1=is_top1,
            score_log_probs=None,
            label_mask=mask,
            aux_loss=aux_loss,
        )

    # TRL's forward carries the model's own signature for generate()'s checks.
    forward.__signature__ = inspect.signature(previous.__func__)
    target.forward = types.MethodType(forward, target)


def install(trainer: Any) -> dict[str, Any]:
    """Put the fused loss on ``trainer`` once it is built, and return the report: ``active``,
    ``modules`` (number of causal LM forwards replaced, or 0) and ``why_not``.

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
    cls_compute = getattr(type(trainer), "compute_loss", None)
    if cls_compute is not SFTTrainer.compute_loss and getattr(trainer, "_actuator_lean_step", None) is None:
        return _inactive(
            f"fused_loss replaces standard SFT's loss, and {type(trainer).__name__} defines "
            f"its own compute_loss"
        )
    args = trainer.args
    if args.loss_type != "nll":
        return _inactive(
            f"fused_loss stands in for TRL's unscaled NLL loss (loss_type='nll'), and this "
            f"trainer's loss_type is {args.loss_type!r}, which runs as it is"
        )
    if getattr(args, "use_liger_kernel", False):
        return _inactive(
            "use_liger_kernel is active on this SFT trainer, so Liger owns the layer kernels"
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
    if getattr(args, "label_smoothing_factor", 0.0) > 0:
        return _inactive(
            "label_smoothing_factor > 0 requires full logits, so fused_loss leaves TRL's forward "
            "in place"
        )
    target = _causal(trainer.model)
    problem = _head_problem(target, _DONE)
    if problem is not None:
        return _inactive(problem)
    if not _has_fused_forward(target):
        return _inactive(
            "TRL's fused LM head forward is not installed on the model, so fused_loss leaves "
            "the model's forward in place"
        )
    head = _output_head(target)
    softcap = _softcap_of(target)
    _, problem = _logits_dtype(args, head.weight, _DONE, softcap=softcap)
    if problem is not None:
        return _inactive(problem)
    _install_fused_forward(
        target,
        softcap=softcap,
        compact_dpo=False,
        trainer_ref=weakref.ref(trainer),
    )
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
    for scale_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling"):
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
    if getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False):
        return (
            "the output head is a packed GGUF module (ActuatorGGUFOutputHead), which uses "
            f"packed_chunked_causal_lm_loss instead of Triton BF16 CE; {done}"
        )
    if hasattr(head, "quant_state") or hasattr(weight, "quant_state") or not weight.is_floating_point():
        return f"the output head weight is quantized or not floating-point; {done}"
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
    """Replace TRL 1.19's ``_fused_forward`` on ``trainer``'s DPO policy (and reference model,
    when present), structurally checking policy and reference heads."""
    if getattr(trainer, "use_weighting", False):
        return _inactive(
            f"WPO weighting requires log_sum_sq_probs from TRL's fused head; {_DPO_DONE}"
        )
    models = [trainer.model] if trainer.ref_model is None else [trainer.model, trainer.ref_model]
    targets: list[tuple[Any, bool]] = []
    for index, model in enumerate(models):
        target = _causal(trainer.accelerator.unwrap_model(model))
        problem = _head_problem(target, _DPO_DONE)
        if problem is not None:
            return _inactive(problem)
        if not _has_fused_forward(target):
            return _inactive(
                f"TRL's fused LM head forward is not installed on the DPO model; {_DPO_DONE}"
            )
        targets.append((target, index > 0))
    policy = targets[0][0]
    head = _output_head(policy)
    softcap = _softcap_of(policy)
    _, problem = _logits_dtype(trainer.args, head.weight, _DPO_DONE, softcap=softcap)
    if problem is not None:
        return _inactive(problem)
    for target, is_ref in targets:
        _install_fused_forward(
            target,
            softcap=_softcap_of(target),
            compact_dpo=True,
            ref_only=is_ref,
        )
    return {"active": True, "modules": len(targets), "why_not": None, "softcap": softcap or None}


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
                COMPUTE_MEAN_LOGIT=False,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            del logits
    return per_row[0]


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
        per_token: bool,
        need: bool,
        softcap: float = 0.0,
        compute_entropy: bool = True,
        compute_mean_logit: bool = False,
    ) -> Any:
        full_weight = weight.full_tensor() if hasattr(weight, "full_tensor") else weight
        positions, vocab = hidden.size(0), full_weight.size(0)
        dev_type = hidden.device.type
        compute_dtype = (
            torch.get_autocast_dtype(dev_type)
            if torch.is_autocast_enabled(dev_type)
            else hidden.dtype
        )
        h = hidden if hidden.dtype == compute_dtype else hidden.to(compute_dtype)
        w = full_weight if full_weight.dtype == compute_dtype else full_weight.to(compute_dtype)
        rows = max(1, _ROW_BYTES // compute_dtype.itemsize)
        gradient = torch.empty_like(h) if need else None
        nll_only = per_token and not need and not compute_entropy and not compute_mean_logit
        num_rows = 1 if nll_only else (4 if compute_mean_logit else 3)
        per_row = torch.empty((num_rows, positions), dtype=torch.float32, device=hidden.device)
        inverse = divisor.to(torch.float32).reciprocal()
        chunks = -(-positions // rows)
        size = -(-positions // chunks) if chunks else 1
        kernel = _KERNEL
        do_softcap = softcap > 0.0
        cap_val = float(softcap) if do_softcap else 1.0
        with torch.cuda.device(hidden.device):
            for start in range(0, positions, size):
                end = min(start + size, positions)
                logits = torch.mm(h[start:end], w.t())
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
                    COMPUTE_MEAN_LOGIT=compute_mean_logit,
                    BLOCK=_BLOCK,
                    num_warps=8,
                )
                if need:
                    gradient[start:end] = torch.mm(logits, w)
                del logits
        ctx.per_token = per_token
        ctx.hidden_dtype = hidden.dtype
        if need:
            ctx.save_for_backward(gradient)
        if per_token:
            losses = per_row[0] if nll_only else per_row[0].clone()
            entropies = per_row[1].clone() if compute_entropy else None
            is_top1 = per_row[2].ne(0.0) if (need or compute_entropy) else None
            mean_logits = per_row[3].clone() if compute_mean_logit else None
            non_diff = tuple(x for x in (entropies, is_top1, mean_logits) if x is not None)
            if non_diff:
                ctx.mark_non_differentiable(*non_diff)
            return losses, entropies, is_top1, mean_logits
        sums = per_row.sum(dim=1)
        ctx.mark_non_differentiable(sums)
        return sums[0] / divisor, sums

    @staticmethod
    def backward(ctx: Any, grad: Any, *_: Any) -> Any:
        (gradient,) = ctx.saved_tensors
        if ctx.per_token:
            scaled = (gradient * grad.unsqueeze(1)).to(ctx.hidden_dtype)
        else:
            scaled = (gradient * grad).to(ctx.hidden_dtype)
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
            per_row = torch.empty((4, 1), dtype=torch.float32, device=device)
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
                COMPUTE_MEAN_LOGIT=True,
                BLOCK=_BLOCK,
                num_warps=8,
            )
            torch.cuda.synchronize(device)
    except Exception as error:  # noqa: BLE001 - a kernel that cannot run here is the reason
        lines = str(error).strip().splitlines()
        return f"{type(error).__name__}: {lines[0][:200]}" if lines else type(error).__name__
    return None


def _build_kernel() -> Any:
    """The Triton row kernel with optional compile-time ``final_logit_softcapping``,
    per-row ``mean_logits``, and single-pass no-grad / no-entropy fast path."""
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
        COMPUTE_MEAN_LOGIT: tl.constexpr,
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
            if COMPUTE_MEAN_LOGIT:
                tl.store(out + 3 * count + position, 0.0)
        else:
            largest = float("-inf")
            total = 0.0
            best = 0
            z_sum = 0.0
            for start in range(0, vocab, BLOCK):
                at = start + columns
                inside = at < vocab
                raw = tl.load(base + at, mask=inside, other=0.0).to(tl.float32)
                if DO_SOFTCAP:
                    z_val = softcap * libdevice.tanh(raw / softcap)
                else:
                    z_val = raw
                if COMPUTE_MEAN_LOGIT:
                    z_sum += tl.sum(tl.where(inside, z_val, 0.0), 0)
                z = tl.where(inside, z_val, float("-inf"))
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
            if COMPUTE_MEAN_LOGIT:
                tl.store(out + 3 * count + position, z_sum / vocab)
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
                        entropy += tl.sum(tl.where(inside & (p > 0.0), p * log_p, 0.0), 0)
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


_PACKED_VOCAB_TILE = 8192
"""Vocab rows decoded at once when projecting a packed GGUF ``lm_head`` (~64 MiB at H=4096 bf16)."""


def _project_packed_head_tiled(
    head: Any,
    hidden_chunk: torch.Tensor,
    *,
    softcap: float | None = None,
    vocab_tile: int = _PACKED_VOCAB_TILE,
) -> torch.Tensor:
    """Compute ``h_chunk @ W^T (+ b)`` (and optional logit softcapping) for ``ActuatorGGUFOutputHead``
    with bounded vocab-tile scratch."""
    from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

    vocab = int(head.out_features)
    total_out = int(getattr(head, "total_out_features", vocab))
    in_features = int(head.in_features)
    cdtype = getattr(head, "compute_dtype", None) or (
        hidden_chunk.dtype if hidden_chunk.is_floating_point() else torch.bfloat16
    )
    h_in = hidden_chunk.to(cdtype) if hidden_chunk.dtype != cdtype else hidden_chunk
    base_off = int(getattr(head, "row_offset", 0))
    bias = getattr(head, "bias", None)
    weight_scale = getattr(head, "weight_scale", None)
    cap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0

    out = torch.empty((h_in.shape[0], vocab), dtype=torch.float32, device=h_in.device)
    for v0 in range(0, vocab, vocab_tile):
        vc = min(vocab_tile, vocab - v0)
        w_tile = _decode_for_linear(
            head.weight,
            head.ggml_type,
            total_out,
            in_features,
            cdtype,
            row_offset=base_off + v0,
            row_count=vc,
            weight_scale=weight_scale,
            consume_recompute=False,
        )
        tile_out = torch.mm(h_in, w_tile.t()).float()
        if bias is not None:
            tile_out = tile_out + bias[v0 : v0 + vc].to(device=tile_out.device, dtype=torch.float32)
        if cap > 0.0:
            tile_out = cap * torch.tanh(tile_out / cap)
        out[:, v0 : v0 + vc] = tile_out
    return out


def _backprop_packed_head_tiled(
    head: Any,
    d_logits: torch.Tensor,
    *,
    out_dtype: torch.dtype,
    vocab_tile: int = _PACKED_VOCAB_TILE,
) -> torch.Tensor:
    """Compute ``d_logits @ W`` for ``ActuatorGGUFOutputHead`` with bounded vocab-tile scratch."""
    from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

    vocab = int(head.out_features)
    total_out = int(getattr(head, "total_out_features", vocab))
    in_features = int(head.in_features)
    cdtype = getattr(head, "compute_dtype", None) or out_dtype
    base_off = int(getattr(head, "row_offset", 0))
    weight_scale = getattr(head, "weight_scale", None)

    acc = torch.zeros((d_logits.shape[0], in_features), dtype=torch.float32, device=d_logits.device)
    for v0 in range(0, vocab, vocab_tile):
        vc = min(vocab_tile, vocab - v0)
        w_tile = _decode_for_linear(
            head.weight,
            head.ggml_type,
            total_out,
            in_features,
            cdtype,
            row_offset=base_off + v0,
            row_count=vc,
            weight_scale=weight_scale,
            consume_recompute=False,
        )
        dz_tile = d_logits[:, v0 : v0 + vc].to(cdtype)
        acc = acc + torch.mm(dz_tile, w_tile).float()
    return acc.to(out_dtype)


def _capture_autocast_state(device_type: str) -> tuple[bool, torch.dtype | None]:
    """Capture the active PyTorch autocast ``(enabled, dtype)`` state for ``device_type``."""
    try:
        enabled = bool(torch.is_autocast_enabled(device_type))
        dtype = torch.get_autocast_dtype(device_type) if enabled else None
        return enabled, dtype
    except TypeError:
        if device_type == "cuda":
            enabled = bool(torch.is_autocast_enabled())
            dtype = torch.get_autocast_gpu_dtype() if enabled else None
            return enabled, dtype
        if device_type == "cpu":
            enabled = bool(torch.is_autocast_cpu_enabled())
            dtype = torch.get_autocast_cpu_dtype() if enabled else None
            return enabled, dtype
        return False, None


def _replay_autocast(
    device_type: str, enabled: bool, dtype: torch.dtype | None
) -> contextlib.AbstractContextManager[Any]:
    """Replay forward autocast state during custom ``autograd.Function.backward``."""
    if device_type not in ("cuda", "cpu", "xpu", "mps", "hpu"):
        return contextlib.nullcontext()
    if enabled:
        return torch.autocast(device_type=device_type, dtype=dtype, enabled=True)
    return torch.autocast(device_type=device_type, enabled=False)


def _backprop_head_fused_tiled(
    head: Any,
    hidden_chunk: torch.Tensor,
    safe_targets: torch.Tensor,
    valid_mask: torch.Tensor,
    log_z_chunk: torch.Tensor,
    grad_logps_chunk: torch.Tensor | None,
    grad_ent_chunk: torch.Tensor | None,
    ent_chunk: torch.Tensor | None,
    *,
    softcap: float = 0.0,
    inv_t: float = 1.0,
    logit_scale: float = 1.0,
    out_dtype: torch.dtype,
    is_packed: bool,
    vocab_tile: int = _PACKED_VOCAB_TILE,
    autocast_enabled: bool = False,
    autocast_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """Single-dequant-pass vocab-tiled backward for combined ``log_probs`` + differentiable ``entropy``.

    Recomputes per-tile logits from saved ``(hidden_chunk, log_z_chunk, ent_chunk)`` without
    materializing ``(chunk, vocab)`` float32 tensors, decoding each packed vocab tile once.
    Replays forward autocast / linear projection arithmetic exactly under mixed-precision AMP.
    """
    import torch.nn.functional as F

    if is_packed:
        from actuator.adapters.trl.fastpath.gguf_kernels import _decode_for_linear

        vocab = int(head.out_features)
        total_out = int(getattr(head, "total_out_features", vocab))
        in_features = int(head.in_features)
        cdtype = getattr(head, "compute_dtype", None) or (
            hidden_chunk.dtype if hidden_chunk.is_floating_point() else torch.bfloat16
        )
        base_off = int(getattr(head, "row_offset", 0))
        weight_scale = getattr(head, "weight_scale", None)
        h_in = hidden_chunk.to(cdtype) if hidden_chunk.dtype != cdtype else hidden_chunk
        mm_dtype = cdtype
    else:
        w = head.weight
        vocab = int(w.shape[0])
        total_out = vocab
        in_features = int(w.shape[1])
        cdtype = w.dtype
        base_off = 0
        weight_scale = None
        # Under AMP, keep hidden_chunk in its forward dtype so F.linear applies the exact same
        # autocast downcast & bias addition as forward's head(h_c).float().
        h_in = (
            hidden_chunk
            if autocast_enabled or hidden_chunk.dtype == cdtype
            else hidden_chunk.to(cdtype)
        )
        mm_dtype = autocast_dtype if (autocast_enabled and autocast_dtype is not None) else cdtype

    bias = getattr(head, "bias", None)
    do_softcap = softcap > 0.0
    row_factor = (valid_mask.to(torch.float32) * (inv_t * logit_scale)).unsqueeze(-1)
    log_z_col = log_z_chunk.unsqueeze(-1)
    g_lp_col = None if grad_logps_chunk is None else grad_logps_chunk.unsqueeze(-1)
    g_ent_col = (
        None
        if (grad_ent_chunk is None or ent_chunk is None)
        else grad_ent_chunk.unsqueeze(-1)
    )
    ent_col = None if ent_chunk is None else ent_chunk.unsqueeze(-1)

    acc = torch.zeros((h_in.shape[0], in_features), dtype=torch.float32, device=h_in.device)
    for v0 in range(0, vocab, vocab_tile):
        vc = min(vocab_tile, vocab - v0)
        if is_packed:
            w_tile = _decode_for_linear(
                head.weight,
                head.ggml_type,
                total_out,
                in_features,
                cdtype,
                row_offset=base_off + v0,
                row_count=vc,
                weight_scale=weight_scale,
                consume_recompute=False,
            )
            raw_tile = torch.mm(h_in, w_tile.t()).float()
            if bias is not None:
                raw_tile = raw_tile + bias[v0 : v0 + vc].to(device=h_in.device, dtype=torch.float32)
        else:
            w_tile = head.weight[v0 : v0 + vc]
            if w_tile.device != h_in.device:
                w_tile = w_tile.to(device=h_in.device)
            b_tile = None
            if bias is not None:
                b_tile = bias[v0 : v0 + vc]
                if b_tile.device != h_in.device:
                    b_tile = b_tile.to(device=h_in.device)
            raw_tile = F.linear(h_in, w_tile, b_tile).float()
        y_tile = raw_tile * logit_scale if logit_scale != 1.0 else raw_tile
        if do_softcap:
            tanh_v = torch.tanh(y_tile / softcap)
            z_tile = (softcap * tanh_v) * inv_t
            d_cap: Any = 1.0 - tanh_v * tanh_v
        else:
            z_tile = y_tile * inv_t if inv_t != 1.0 else y_tile
            d_cap = None

        log_p_tile = z_tile - log_z_col
        p_tile = log_p_tile.exp()

        d_z_tile: torch.Tensor | None = None
        if g_lp_col is not None and grad_logps_chunk is not None:
            d_lp = -g_lp_col * p_tile
            in_tile = valid_mask & (safe_targets >= v0) & (safe_targets < v0 + vc)
            if bool(in_tile.any().item()):
                row_idx = torch.nonzero(in_tile, as_tuple=False).squeeze(1)
                col_idx = safe_targets.index_select(0, row_idx) - v0
                g_sel = grad_logps_chunk.index_select(0, row_idx)
                # Exact d(log p_y)/dz_y = 1 - p_y = -expm1(log p_y) avoids cancellation near p_y=1.
                d_lp[row_idx, col_idx] = -g_sel * torch.expm1(log_p_tile[row_idx, col_idx])
            d_z_tile = d_lp

        if g_ent_col is not None and ent_col is not None:
            safe_lp = torch.where(p_tile > 0, log_p_tile, torch.zeros_like(log_p_tile))
            d_ent = -g_ent_col * (p_tile * (safe_lp + ent_col))
            d_z_tile = d_ent if d_z_tile is None else (d_z_tile + d_ent)

        if d_z_tile is not None:
            d_z_tile = d_z_tile * row_factor
            if d_cap is not None:
                d_z_tile = d_z_tile * d_cap
            w_bwd = w_tile if w_tile.dtype == mm_dtype else w_tile.to(mm_dtype)
            acc = acc + torch.mm(d_z_tile.to(mm_dtype), w_bwd).float()

    return acc.to(out_dtype)


class _PackedChunkedCE(torch.autograd.Function):
    """Token-chunked causal-LM cross-entropy over a frozen packed-GGUF or dense output head.

    Computes ``dL/dH`` chunk-by-chunk inside ``forward`` (saving only ``dL/dH`` of shape
    ``(P, H)``), so full ``(B, T, V)`` logits are never materialized and packed ``lm_head``
    dequantization stays bounded by ``_PACKED_VOCAB_TILE`` rows.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        divisor: torch.Tensor,
        head: Any,
        chunk_size: int,
        ignore_index: int,
        softcap: float,
        need_grad: bool,
        return_metrics: bool,
    ) -> Any:
        import torch.nn.functional as F

        positions, hidden_dim = hidden_flat.shape
        if positions == 0:
            loss_zero = hidden_flat.new_zeros((), dtype=torch.float32)
            if need_grad:
                ctx.save_for_backward(torch.zeros_like(hidden_flat))
                ctx.input_dtype = hidden_flat.dtype
            if return_metrics:
                correct_zero = hidden_flat.new_zeros((), dtype=torch.float32)
                entropy_zero = hidden_flat.new_zeros((), dtype=torch.float32)
                ctx.mark_non_differentiable(correct_zero, entropy_zero)
                return loss_zero, correct_zero, entropy_zero
            return loss_zero

        is_packed = bool(
            getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
        )
        div_f32 = _as_device_divisor(divisor, hidden_flat.device)
        inv_div = div_f32.reciprocal()
        do_softcap = softcap > 0.0

        grad_h = (
            torch.zeros((positions, hidden_dim), dtype=hidden_flat.dtype, device=hidden_flat.device)
            if need_grad
            else None
        )
        loss_sum = torch.zeros((), dtype=torch.float32, device=hidden_flat.device)
        correct_sum = torch.zeros((), dtype=torch.float32, device=hidden_flat.device) if return_metrics else None
        entropy_sum = torch.zeros((), dtype=torch.float32, device=hidden_flat.device) if return_metrics else None
        step = max(1, int(chunk_size))

        with torch.no_grad():
            for start in range(0, positions, step):
                end = min(start + step, positions)
                h_c = hidden_flat[start:end]
                t_c = targets_flat[start:end]
                valid = t_c != ignore_index
                if not bool(valid.any().item()):
                    continue

                if is_packed:
                    raw = _project_packed_head_tiled(head, h_c)
                else:
                    raw = head(h_c).float()

                if do_softcap:
                    tanh_v = torch.tanh(raw / softcap)
                    z = softcap * tanh_v
                    d_cap: Any = 1.0 - tanh_v * tanh_v
                else:
                    z = raw
                    d_cap = 1.0

                log_p = F.log_softmax(z, dim=-1)
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                nll = -log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                loss_sum = loss_sum + torch.where(valid, nll, torch.zeros_like(nll)).sum()

                probs = log_p.exp() if (return_metrics or (need_grad and grad_h is not None)) else None
                if return_metrics and correct_sum is not None and entropy_sum is not None and probs is not None:
                    preds = z.argmax(dim=-1)
                    correct_sum = correct_sum + ((preds == safe_t) & valid).to(torch.float32).sum()
                    ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
                    entropy_sum = entropy_sum + torch.where(valid, ent_row, torch.zeros_like(ent_row)).sum()

                if need_grad and grad_h is not None and probs is not None:
                    probs = probs.clone() if return_metrics else probs
                    probs.scatter_add_(
                        -1,
                        safe_t.unsqueeze(-1),
                        torch.where(
                            valid,
                            torch.full_like(nll, -1.0),
                            torch.zeros_like(nll),
                        ).unsqueeze(-1),
                    )
                    d_z = probs * (valid.to(torch.float32) * inv_div).unsqueeze(-1)
                    if do_softcap:
                        d_z = d_z * d_cap
                    if is_packed:
                        grad_h[start:end] = _backprop_packed_head_tiled(
                            head, d_z, out_dtype=hidden_flat.dtype
                        )
                    else:
                        w = head.weight
                        grad_h[start:end] = torch.mm(d_z.to(w.dtype), w).to(hidden_flat.dtype)

                del raw, z, log_p, probs

        if need_grad and grad_h is not None:
            ctx.save_for_backward(grad_h)
            ctx.input_dtype = hidden_flat.dtype
        loss = loss_sum * inv_div
        if return_metrics and correct_sum is not None and entropy_sum is not None:
            ctx.mark_non_differentiable(correct_sum, entropy_sum)
            return loss, correct_sum, entropy_sum
        return loss

    @staticmethod
    def backward(ctx: Any, *grad_outputs: Any) -> tuple[Any, ...]:
        grad_loss = grad_outputs[0]
        (grad_h,) = ctx.saved_tensors
        scaled = (grad_h * grad_loss.to(grad_h.device)).to(ctx.input_dtype)
        return scaled, None, None, None, None, None, None, None, None


class _PackedChunkedLogps(torch.autograd.Function):
    """Token-chunked per-token log-probabilities (and optional differentiable entropies) over a frozen head.

    Never materializes full ``(B, T, V)`` logits. Supports temperature scaling, logit scaling,
    softcapping, and exact differentiable per-token entropy for GRPO.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        head: Any,
        chunk_size: int,
        softcap: float,
        temperature: float,
        logit_scale: float,
        compute_entropy: bool,
        differentiable_entropy: bool,
        need_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        # Keep unused output gradients as None (e.g. standard GRPO with entropy_coef == 0) so
        # backward skips per-tile entropy gradient computation.
        ctx.set_materialize_grads(False)
        positions, hidden_dim = hidden_flat.shape
        dev = hidden_flat.device
        logps_out = torch.zeros((positions,), dtype=torch.float32, device=dev)
        ent_out = (
            torch.zeros((positions,), dtype=torch.float32, device=dev)
            if compute_entropy
            else None
        )
        diff_ent = bool(differentiable_entropy and compute_entropy)
        inv_t = 1.0 / float(temperature)
        scale = float(logit_scale)

        if positions == 0:
            if need_grad:
                ctx.use_fused_bwd = False
                ctx.save_for_backward(torch.zeros_like(hidden_flat))
                ctx.input_dtype = hidden_flat.dtype
            if ent_out is not None and not diff_ent:
                ctx.mark_non_differentiable(ent_out)
            return logps_out, ent_out

        is_packed = bool(
            getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
        )
        do_softcap = softcap > 0.0
        use_fused_bwd = bool(need_grad and diff_ent)
        grad_h = (
            torch.zeros((positions, hidden_dim), dtype=hidden_flat.dtype, device=dev)
            if (need_grad and not use_fused_bwd)
            else None
        )
        log_z_all = (
            torch.zeros((positions,), dtype=torch.float32, device=dev) if use_fused_bwd else None
        )
        step = max(1, int(chunk_size))

        with torch.no_grad():
            for start in range(0, positions, step):
                end = min(start + step, positions)
                h_c = hidden_flat[start:end]
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue

                if is_packed:
                    raw = _project_packed_head_tiled(head, h_c)
                else:
                    raw = head(h_c).float()

                y = raw * scale if scale != 1.0 else raw
                if do_softcap:
                    tanh_v = torch.tanh(y / softcap)
                    z = (softcap * tanh_v) * inv_t
                    d_cap: Any = 1.0 - tanh_v * tanh_v
                else:
                    z = y * inv_t if inv_t != 1.0 else y
                    d_cap = 1.0

                log_z = torch.logsumexp(z, dim=-1)
                if log_z_all is not None:
                    log_z_all[start:end] = log_z
                log_p = z - log_z.unsqueeze(-1)
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                logps_out[start:end] = torch.where(valid, gathered, torch.zeros_like(gathered))

                probs = (
                    log_p.exp()
                    if (compute_entropy or (need_grad and grad_h is not None))
                    else None
                )
                if compute_entropy and ent_out is not None and probs is not None:
                    ent_row = -(
                        probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))
                    ).sum(dim=-1)
                    ent_out[start:end] = torch.where(valid, ent_row, torch.zeros_like(ent_row))

                if need_grad and grad_h is not None and probs is not None:
                    d_z = -probs
                    d_z.scatter_add_(
                        -1,
                        safe_t.unsqueeze(-1),
                        torch.where(
                            valid,
                            torch.ones_like(gathered),
                            torch.zeros_like(gathered),
                        ).unsqueeze(-1),
                    )
                    d_z = d_z * (valid.to(torch.float32) * (inv_t * scale)).unsqueeze(-1)
                    if do_softcap:
                        d_z = d_z * d_cap
                    if is_packed:
                        grad_h[start:end] = _backprop_packed_head_tiled(
                            head, d_z, out_dtype=hidden_flat.dtype
                        )
                    else:
                        w = head.weight
                        grad_h[start:end] = torch.mm(d_z.to(w.dtype), w).to(hidden_flat.dtype)

                del raw, y, z, log_p, probs

        if need_grad:
            ctx.input_dtype = hidden_flat.dtype
            ctx.use_fused_bwd = use_fused_bwd
            if use_fused_bwd and log_z_all is not None and ent_out is not None:
                ac_enabled, ac_dtype = _capture_autocast_state(dev.type)
                ctx.head = head
                ctx.chunk_size = step
                ctx.softcap = softcap
                ctx.inv_t = inv_t
                ctx.logit_scale = scale
                ctx.is_packed = is_packed
                ctx.autocast_enabled = ac_enabled
                ctx.autocast_dtype = ac_dtype
                ctx.save_for_backward(hidden_flat, targets_flat, log_z_all, ent_out)
            elif grad_h is not None:
                ctx.save_for_backward(grad_h)
        if ent_out is not None and not diff_ent:
            ctx.mark_non_differentiable(ent_out)
        return logps_out, ent_out

    @staticmethod
    def backward(ctx: Any, grad_logps: Any, grad_ent: Any = None) -> tuple[Any, ...]:
        if not getattr(ctx, "use_fused_bwd", False):
            (grad_h,) = ctx.saved_tensors
            if grad_logps is None:
                return torch.zeros_like(grad_h), None, None, None, None, None, None, None, None, None
            g = grad_logps.to(device=grad_h.device, dtype=torch.float32).unsqueeze(-1)
            scaled = (grad_h * g).to(ctx.input_dtype)
            return scaled, None, None, None, None, None, None, None, None, None

        hidden_flat, targets_flat, log_z_all, ent_all = ctx.saved_tensors
        positions = hidden_flat.shape[0]
        grad_h = torch.zeros_like(hidden_flat)
        if positions == 0 or (grad_logps is None and grad_ent is None):
            return grad_h, None, None, None, None, None, None, None, None, None

        step = ctx.chunk_size
        dev = hidden_flat.device
        ac_enabled = bool(getattr(ctx, "autocast_enabled", False))
        ac_dtype = getattr(ctx, "autocast_dtype", None)
        with torch.no_grad(), _replay_autocast(dev.type, ac_enabled, ac_dtype):
            for start in range(0, positions, step):
                end = min(start + step, positions)
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                g_lp_c = (
                    None
                    if grad_logps is None
                    else grad_logps[start:end].to(device=dev, dtype=torch.float32)
                )
                g_ent_c = (
                    None
                    if grad_ent is None
                    else grad_ent[start:end].to(device=dev, dtype=torch.float32)
                )
                grad_h[start:end] = _backprop_head_fused_tiled(
                    ctx.head,
                    hidden_flat[start:end],
                    safe_t,
                    valid,
                    log_z_all[start:end],
                    g_lp_c,
                    g_ent_c,
                    ent_all[start:end] if g_ent_c is not None else None,
                    softcap=ctx.softcap,
                    inv_t=ctx.inv_t,
                    logit_scale=ctx.logit_scale,
                    out_dtype=ctx.input_dtype,
                    is_packed=ctx.is_packed,
                    autocast_enabled=ac_enabled,
                    autocast_dtype=ac_dtype,
                )
        return grad_h, None, None, None, None, None, None, None, None, None


def packed_chunked_causal_lm_loss(
    head: Any,
    hidden_states: Any,
    labels: Any = None,
    *,
    shift_labels: Any = None,
    num_items_in_batch: Any = None,
    softcap: float | None = None,
    chunk_size: int = 256,
    return_metrics: bool = False,
    ignore_index: int = -100,
) -> Any:
    """Exact token-chunked causal-LM cross-entropy over ``ActuatorGGUFOutputHead`` (or any head).

    Never materializes full ``(B, T, V)`` float32 logits. Handles standard causal shifting
    (``hidden[..., :-1, :]`` with ``labels[..., 1:]``) as well as pre-shifted ``shift_labels``,
    ``ignore_index=-100``, ``final_logit_softcapping``, exact ``num_items_in_batch`` scaling,
    and optional ``return_metrics=True`` returning
    ``(loss, num_correct_tokens, entropy_sum, num_valid_tokens)``.
    """
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    if labels is None and shift_labels is None:
        raise ValueError("packed_chunked_causal_lm_loss requires either labels or shift_labels.")

    eff_softcap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0

    if shift_labels is None:
        if hidden_states.ndim >= 3 and labels.ndim >= 2:
            h_use = hidden_states[..., :-1, :].contiguous()
            t_use = labels[..., 1:].contiguous()
        else:
            h_use = hidden_states
            t_use = labels
    else:
        h_use = hidden_states
        t_use = shift_labels

    h_flat = h_use.reshape(-1, h_use.size(-1))
    t_flat = t_use.reshape(-1).to(device=h_flat.device, dtype=torch.long)
    valid_count = (t_flat != ignore_index).sum()
    divisor = _as_device_divisor(
        valid_count if num_items_in_batch is None else num_items_in_batch,
        h_flat.device,
    )

    head_has_trainable = any(p.requires_grad for p in head.parameters())
    need_grad = torch.is_grad_enabled() and (h_flat.requires_grad or head_has_trainable)

    if not head_has_trainable:
        res = _PackedChunkedCE.apply(
            h_flat,
            t_flat,
            divisor,
            head,
            max(1, int(chunk_size)),
            int(ignore_index),
            eff_softcap,
            bool(need_grad and h_flat.requires_grad),
            bool(return_metrics),
        )
        if return_metrics:
            loss, correct_sum, entropy_sum = res
            return loss, correct_sum, entropy_sum, valid_count
        return res

    # Trainable head / LoRA-wrapped head path: chunked gradient-checkpointed CE
    positions = h_flat.size(0)
    if positions == 0:
        zero = h_flat.sum().float() * 0.0
        if return_metrics:
            z_m = h_flat.new_zeros((), dtype=torch.float32)
            return zero, z_m, z_m, valid_count
        return zero
    step = max(1, int(chunk_size))
    loss_sum: Any = None
    chunk_metrics: dict[int, tuple[torch.Tensor, torch.Tensor]] = {}

    def _chunk_nll(h_c: torch.Tensor, t_c: torch.Tensor, chunk_key: int) -> torch.Tensor:
        logits = head(h_c).float()
        if eff_softcap > 0.0:
            logits = eff_softcap * torch.tanh(logits / eff_softcap)
        if return_metrics and chunk_key not in chunk_metrics:
            with torch.no_grad():
                valid = t_c != ignore_index
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                log_p = F.log_softmax(logits, dim=-1)
                probs = log_p.exp()
                c_corr = ((logits.argmax(dim=-1) == safe_t) & valid).to(torch.float32).sum()
                ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
                c_ent = torch.where(valid, ent_row, torch.zeros_like(ent_row)).sum()
                chunk_metrics[chunk_key] = (c_corr, c_ent)
        return F.cross_entropy(logits, t_c, ignore_index=ignore_index, reduction="sum")

    for start in range(0, positions, step):
        end = min(start + step, positions)
        if need_grad:
            c_loss = _ckpt.checkpoint(
                _chunk_nll,
                h_flat[start:end],
                t_flat[start:end],
                start,
                use_reentrant=False,
            )
        else:
            c_loss = _chunk_nll(h_flat[start:end], t_flat[start:end], start)
        loss_sum = c_loss if loss_sum is None else (loss_sum + c_loss)
    loss = loss_sum / divisor
    if return_metrics:
        correct_sum = sum(
            (m[0] for m in chunk_metrics.values()),
            h_flat.new_zeros((), dtype=torch.float32),
        )
        entropy_sum = sum(
            (m[1] for m in chunk_metrics.values()),
            h_flat.new_zeros((), dtype=torch.float32),
        )
        return loss, correct_sum, entropy_sum, valid_count
    return loss


def packed_chunked_per_token_logps(
    head: Any,
    hidden_states: Any,
    labels: Any,
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
    logit_scale: float = 1.0,
    chunk_size: int = 256,
    compute_entropy: bool = False,
    differentiable_entropy: bool = False,
) -> tuple[Any, Any | None]:
    """Chunked per-token log-probabilities (and optional differentiable entropies) without full
    ``(B, T, V)`` logits.

    Supports both ``ActuatorGGUFOutputHead`` and dense ``lm_head`` projections for DPO / GRPO.
    """
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    eff_temp = float(temperature)
    if eff_temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    eff_scale = float(logit_scale)
    eff_softcap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0
    lead_shape = tuple(hidden_states.shape[:-1])
    h_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    t_flat = labels.reshape(-1).to(device=h_flat.device, dtype=torch.long)

    is_packed = bool(
        getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
    )
    diff_ent = bool(differentiable_entropy and compute_entropy)
    head_has_trainable = any(p.requires_grad for p in head.parameters())
    need_grad = torch.is_grad_enabled() and (h_flat.requires_grad or head_has_trainable)

    # Route frozen dense heads with differentiable entropy (or non-Linear dense wrappers) through
    # the chunked checkpointed path so PyTorch autograd replays head(h_c) and AMP autocast identically.
    if not head_has_trainable and (is_packed or (isinstance(head, torch.nn.Linear) and not diff_ent)):
        logps_flat, ent_flat = _PackedChunkedLogps.apply(
            h_flat,
            t_flat,
            head,
            max(1, int(chunk_size)),
            eff_softcap,
            eff_temp,
            eff_scale,
            bool(compute_entropy),
            bool(differentiable_entropy),
            bool(need_grad and h_flat.requires_grad),
        )
        return (
            logps_flat.reshape(lead_shape),
            None if ent_flat is None else ent_flat.reshape(lead_shape),
        )

    positions = h_flat.size(0)
    if positions == 0:
        empty = h_flat.new_zeros(lead_shape, dtype=torch.float32)
        return empty, (empty.clone() if compute_entropy else None)

    step = max(1, int(chunk_size))
    inv_t = 1.0 / eff_temp
    diff_ent = bool(differentiable_entropy and compute_entropy)
    logp_chunks: list[torch.Tensor] = []
    ent_grad_chunks: list[torch.Tensor] = []
    ent_chunks: dict[int, torch.Tensor] = {}

    def _chunk_logps(h_c: torch.Tensor, t_c: torch.Tensor, chunk_key: int) -> Any:
        logits = head(h_c).float()
        if eff_scale != 1.0:
            logits = logits * eff_scale
        if eff_softcap > 0.0:
            logits = eff_softcap * torch.tanh(logits / eff_softcap)
        if inv_t != 1.0:
            logits = logits * inv_t
        log_p = F.log_softmax(logits, dim=-1)
        valid = t_c != -100
        safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
        gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        lp_masked = torch.where(valid, gathered, torch.zeros_like(gathered))
        if diff_ent:
            probs = log_p.exp()
            ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
            return lp_masked, torch.where(valid, ent_row, torch.zeros_like(ent_row))
        if compute_entropy and chunk_key not in ent_chunks:
            with torch.no_grad():
                probs = log_p.exp()
                ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
                ent_chunks[chunk_key] = torch.where(valid, ent_row, torch.zeros_like(ent_row))
        return lp_masked

    for start in range(0, positions, step):
        end = min(start + step, positions)
        if need_grad:
            c_res = _ckpt.checkpoint(
                _chunk_logps,
                h_flat[start:end],
                t_flat[start:end],
                start,
                use_reentrant=False,
            )
        else:
            c_res = _chunk_logps(h_flat[start:end], t_flat[start:end], start)
        if diff_ent:
            c_lp, c_ent = c_res
            logp_chunks.append(c_lp)
            ent_grad_chunks.append(c_ent)
        else:
            logp_chunks.append(c_res)

    logps_out = torch.cat(logp_chunks, dim=0).reshape(lead_shape)
    if diff_ent:
        return logps_out, torch.cat(ent_grad_chunks, dim=0).reshape(lead_shape)
    if compute_entropy:
        ent_out = torch.cat([ent_chunks[k] for k in sorted(ent_chunks)], dim=0).reshape(lead_shape)
        return logps_out, ent_out
    return logps_out, None


class _PackedChunkedFusedLogps(torch.autograd.Function):
    """Exact token-chunked per-token log-probs + TRL 1.19 fused-head stats over packed heads.

    Supports temperature scaling, logit scaling, softcapping, and differentiable entropy for GRPO.
    """

    @staticmethod
    def forward(
        ctx: Any,
        hidden_flat: torch.Tensor,
        targets_flat: torch.Tensor,
        head: Any,
        chunk_size: int,
        softcap: float,
        temperature: float,
        logit_scale: float,
        compute_entropy: bool,
        compute_top1: bool,
        compute_mean_logits: bool,
        differentiable_entropy: bool,
        need_grad: bool,
    ) -> tuple[torch.Tensor, torch.Tensor | None, torch.Tensor | None, torch.Tensor | None]:
        # Keep unused output gradients as None (e.g. standard GRPO with entropy_coef == 0) so
        # backward skips per-tile entropy gradient computation.
        ctx.set_materialize_grads(False)
        positions, hidden_dim = hidden_flat.shape
        dev = hidden_flat.device
        logps_out = torch.zeros((positions,), dtype=torch.float32, device=dev)
        ent_out = torch.zeros((positions,), dtype=torch.float32, device=dev) if compute_entropy else None
        top1_out = torch.zeros((positions,), dtype=torch.bool, device=dev) if compute_top1 else None
        mean_out = (
            torch.zeros((positions,), dtype=torch.float32, device=dev)
            if compute_mean_logits
            else None
        )
        diff_ent = bool(differentiable_entropy and compute_entropy)
        inv_t = 1.0 / float(temperature)
        scale = float(logit_scale)

        if positions == 0:
            if need_grad:
                ctx.use_fused_bwd = False
                ctx.save_for_backward(torch.zeros_like(hidden_flat))
                ctx.input_dtype = hidden_flat.dtype
            for extra in (top1_out, mean_out):
                if extra is not None:
                    ctx.mark_non_differentiable(extra)
            if ent_out is not None and not diff_ent:
                ctx.mark_non_differentiable(ent_out)
            return logps_out, ent_out, top1_out, mean_out

        is_packed = bool(
            getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
        )
        do_softcap = softcap > 0.0
        use_fused_bwd = bool(need_grad and diff_ent)
        grad_h = (
            torch.zeros((positions, hidden_dim), dtype=hidden_flat.dtype, device=dev)
            if (need_grad and not use_fused_bwd)
            else None
        )
        log_z_all = (
            torch.zeros((positions,), dtype=torch.float32, device=dev) if use_fused_bwd else None
        )
        step = max(1, int(chunk_size))

        with torch.no_grad():
            for start in range(0, positions, step):
                end = min(start + step, positions)
                h_c = hidden_flat[start:end]
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue

                if is_packed:
                    raw = _project_packed_head_tiled(head, h_c)
                else:
                    raw = head(h_c).float()

                y = raw * scale if scale != 1.0 else raw
                if do_softcap:
                    tanh_v = torch.tanh(y / softcap)
                    z = (softcap * tanh_v) * inv_t
                    d_cap: Any = 1.0 - tanh_v * tanh_v
                else:
                    z = y * inv_t if inv_t != 1.0 else y
                    d_cap = 1.0

                log_z = torch.logsumexp(z, dim=-1)
                if log_z_all is not None:
                    log_z_all[start:end] = log_z
                log_p = z - log_z.unsqueeze(-1)
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
                logps_out[start:end] = torch.where(valid, gathered, torch.zeros_like(gathered))

                if compute_top1 and top1_out is not None:
                    top1_out[start:end] = (z.argmax(dim=-1) == safe_t) & valid
                if compute_mean_logits and mean_out is not None:
                    mean_row = z.mean(dim=-1)
                    mean_out[start:end] = torch.where(valid, mean_row, torch.zeros_like(mean_row))

                probs = (
                    log_p.exp()
                    if (compute_entropy or (need_grad and grad_h is not None))
                    else None
                )
                if compute_entropy and ent_out is not None and probs is not None:
                    ent_row = -(
                        probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))
                    ).sum(dim=-1)
                    ent_out[start:end] = torch.where(valid, ent_row, torch.zeros_like(ent_row))

                if need_grad and grad_h is not None and probs is not None:
                    d_z = -probs
                    d_z.scatter_add_(
                        -1,
                        safe_t.unsqueeze(-1),
                        torch.where(
                            valid,
                            torch.ones_like(gathered),
                            torch.zeros_like(gathered),
                        ).unsqueeze(-1),
                    )
                    d_z = d_z * (valid.to(torch.float32) * (inv_t * scale)).unsqueeze(-1)
                    if do_softcap:
                        d_z = d_z * d_cap
                    if is_packed:
                        grad_h[start:end] = _backprop_packed_head_tiled(
                            head, d_z, out_dtype=hidden_flat.dtype
                        )
                    else:
                        w = head.weight
                        grad_h[start:end] = torch.mm(d_z.to(w.dtype), w).to(hidden_flat.dtype)

                del raw, y, z, log_p, probs

        if need_grad:
            ctx.input_dtype = hidden_flat.dtype
            ctx.use_fused_bwd = use_fused_bwd
            if use_fused_bwd and log_z_all is not None and ent_out is not None:
                ac_enabled, ac_dtype = _capture_autocast_state(dev.type)
                ctx.head = head
                ctx.chunk_size = step
                ctx.softcap = softcap
                ctx.inv_t = inv_t
                ctx.logit_scale = scale
                ctx.is_packed = is_packed
                ctx.autocast_enabled = ac_enabled
                ctx.autocast_dtype = ac_dtype
                ctx.save_for_backward(hidden_flat, targets_flat, log_z_all, ent_out)
            elif grad_h is not None:
                ctx.save_for_backward(grad_h)
        for extra in (top1_out, mean_out):
            if extra is not None:
                ctx.mark_non_differentiable(extra)
        if ent_out is not None and not diff_ent:
            ctx.mark_non_differentiable(ent_out)
        return logps_out, ent_out, top1_out, mean_out

    @staticmethod
    def backward(
        ctx: Any,
        grad_logps: Any,
        grad_ent: Any = None,
        _grad_top1: Any = None,
        _grad_mean: Any = None,
    ) -> tuple[Any, ...]:
        if not getattr(ctx, "use_fused_bwd", False):
            (grad_h,) = ctx.saved_tensors
            if grad_logps is None:
                return (
                    torch.zeros_like(grad_h),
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
            g = grad_logps.to(device=grad_h.device, dtype=torch.float32).unsqueeze(-1)
            scaled = (grad_h * g).to(ctx.input_dtype)
            return scaled, None, None, None, None, None, None, None, None, None, None, None

        hidden_flat, targets_flat, log_z_all, ent_all = ctx.saved_tensors
        positions = hidden_flat.shape[0]
        grad_h = torch.zeros_like(hidden_flat)
        if positions == 0 or (grad_logps is None and grad_ent is None):
            return grad_h, None, None, None, None, None, None, None, None, None, None, None

        step = ctx.chunk_size
        dev = hidden_flat.device
        ac_enabled = bool(getattr(ctx, "autocast_enabled", False))
        ac_dtype = getattr(ctx, "autocast_dtype", None)
        with torch.no_grad(), _replay_autocast(dev.type, ac_enabled, ac_dtype):
            for start in range(0, positions, step):
                end = min(start + step, positions)
                t_c = targets_flat[start:end]
                valid = t_c != -100
                if not bool(valid.any().item()):
                    continue
                safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
                g_lp_c = (
                    None
                    if grad_logps is None
                    else grad_logps[start:end].to(device=dev, dtype=torch.float32)
                )
                g_ent_c = (
                    None
                    if grad_ent is None
                    else grad_ent[start:end].to(device=dev, dtype=torch.float32)
                )
                grad_h[start:end] = _backprop_head_fused_tiled(
                    ctx.head,
                    hidden_flat[start:end],
                    safe_t,
                    valid,
                    log_z_all[start:end],
                    g_lp_c,
                    g_ent_c,
                    ent_all[start:end] if g_ent_c is not None else None,
                    softcap=ctx.softcap,
                    inv_t=ctx.inv_t,
                    logit_scale=ctx.logit_scale,
                    out_dtype=ctx.input_dtype,
                    is_packed=ctx.is_packed,
                    autocast_enabled=ac_enabled,
                    autocast_dtype=ac_dtype,
                )
        return grad_h, None, None, None, None, None, None, None, None, None, None, None


def packed_chunked_fused_outputs(
    head: Any,
    hidden_states: Any,
    targets: Any,
    *,
    softcap: float | None = None,
    temperature: float = 1.0,
    logit_scale: float = 1.0,
    chunk_size: int = 256,
    compute_entropy: bool = True,
    compute_top1: bool = True,
    compute_mean_logits: bool = False,
    differentiable_entropy: bool = False,
) -> tuple[Any, Any | None, Any | None, Any | None]:
    """Chunked per-token ``(log_probs, entropy, is_top1, mean_logits)`` for TRL 1.19 ``FusedCausalLMOutput``.

    Avoids full ``(B, T, V)`` logit materialization on ``ActuatorGGUFOutputHead`` (or any head),
    supporting both frozen packed heads and trainable/LoRA-wrapped heads, temperature scaling,
    logit scaling, softcapping, and differentiable entropy for GRPO.
    """
    import torch.nn.functional as F
    import torch.utils.checkpoint as _ckpt

    eff_temp = float(temperature)
    if eff_temp <= 0.0:
        raise ValueError(f"temperature must be > 0, got {temperature!r}")
    eff_scale = float(logit_scale)
    eff_softcap = float(softcap) if softcap is not None and float(softcap) > 0.0 else 0.0
    lead_shape = tuple(hidden_states.shape[:-1])
    h_flat = hidden_states.reshape(-1, hidden_states.size(-1))
    t_flat = targets.reshape(-1).to(device=h_flat.device, dtype=torch.long)

    is_packed = bool(
        getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False)
    )
    diff_ent = bool(differentiable_entropy and compute_entropy)
    head_has_trainable = any(p.requires_grad for p in head.parameters())
    need_grad = torch.is_grad_enabled() and (h_flat.requires_grad or head_has_trainable)

    # Route frozen dense heads with differentiable entropy (or non-Linear dense wrappers) through
    # the chunked checkpointed path so PyTorch autograd replays head(h_c) and AMP autocast identically.
    if not head_has_trainable and (is_packed or (isinstance(head, torch.nn.Linear) and not diff_ent)):
        logps_flat, ent_flat, top1_flat, mean_flat = _PackedChunkedFusedLogps.apply(
            h_flat,
            t_flat,
            head,
            max(1, int(chunk_size)),
            eff_softcap,
            eff_temp,
            eff_scale,
            bool(compute_entropy),
            bool(compute_top1),
            bool(compute_mean_logits),
            bool(differentiable_entropy),
            bool(need_grad and h_flat.requires_grad),
        )
        return (
            logps_flat.reshape(lead_shape),
            None if ent_flat is None else ent_flat.reshape(lead_shape),
            None if top1_flat is None else top1_flat.reshape(lead_shape),
            None if mean_flat is None else mean_flat.reshape(lead_shape),
        )

    positions = h_flat.size(0)
    if positions == 0:
        empty_f = h_flat.new_zeros(lead_shape, dtype=torch.float32)
        empty_b = h_flat.new_zeros(lead_shape, dtype=torch.bool)
        return (
            empty_f,
            empty_f.clone() if compute_entropy else None,
            empty_b if compute_top1 else None,
            empty_f.clone() if compute_mean_logits else None,
        )

    step = max(1, int(chunk_size))
    inv_t = 1.0 / eff_temp
    diff_ent = bool(differentiable_entropy and compute_entropy)
    logp_chunks: list[torch.Tensor] = []
    ent_grad_chunks: list[torch.Tensor] = []
    ent_chunks: dict[int, torch.Tensor] = {}
    top1_chunks: dict[int, torch.Tensor] = {}
    mean_chunks: dict[int, torch.Tensor] = {}

    def _chunk_fused(h_c: torch.Tensor, t_c: torch.Tensor, chunk_key: int) -> Any:
        logits = head(h_c).float()
        if eff_scale != 1.0:
            logits = logits * eff_scale
        if eff_softcap > 0.0:
            logits = eff_softcap * torch.tanh(logits / eff_softcap)
        if inv_t != 1.0:
            logits = logits * inv_t
        log_p = F.log_softmax(logits, dim=-1)
        valid = t_c != -100
        safe_t = torch.where(valid, t_c, torch.zeros_like(t_c)).long()
        if compute_top1 and chunk_key not in top1_chunks:
            with torch.no_grad():
                top1_chunks[chunk_key] = (logits.argmax(dim=-1) == safe_t) & valid
        if compute_mean_logits and chunk_key not in mean_chunks:
            with torch.no_grad():
                mean_row = logits.mean(dim=-1)
                mean_chunks[chunk_key] = torch.where(valid, mean_row, torch.zeros_like(mean_row))
        gathered = log_p.gather(-1, safe_t.unsqueeze(-1)).squeeze(-1)
        lp_masked = torch.where(valid, gathered, torch.zeros_like(gathered))
        if diff_ent:
            probs = log_p.exp()
            ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
            return lp_masked, torch.where(valid, ent_row, torch.zeros_like(ent_row))
        if compute_entropy and chunk_key not in ent_chunks:
            with torch.no_grad():
                probs = log_p.exp()
                ent_row = -(probs * torch.where(probs > 0, log_p, torch.zeros_like(log_p))).sum(dim=-1)
                ent_chunks[chunk_key] = torch.where(valid, ent_row, torch.zeros_like(ent_row))
        return lp_masked

    for start in range(0, positions, step):
        end = min(start + step, positions)
        if need_grad:
            c_res = _ckpt.checkpoint(
                _chunk_fused,
                h_flat[start:end],
                t_flat[start:end],
                start,
                use_reentrant=False,
            )
        else:
            c_res = _chunk_fused(h_flat[start:end], t_flat[start:end], start)
        if diff_ent:
            c_lp, c_ent = c_res
            logp_chunks.append(c_lp)
            ent_grad_chunks.append(c_ent)
        else:
            logp_chunks.append(c_res)

    logps_out = torch.cat(logp_chunks, dim=0).reshape(lead_shape)
    ent_out = (
        torch.cat(ent_grad_chunks, dim=0).reshape(lead_shape)
        if diff_ent
        else (
            torch.cat([ent_chunks[k] for k in sorted(ent_chunks)], dim=0).reshape(lead_shape)
            if compute_entropy
            else None
        )
    )
    top1_out = (
        torch.cat([top1_chunks[k] for k in sorted(top1_chunks)], dim=0).reshape(lead_shape)
        if compute_top1
        else None
    )
    mean_out = (
        torch.cat([mean_chunks[k] for k in sorted(mean_chunks)], dim=0).reshape(lead_shape)
        if compute_mean_logits
        else None
    )
    return logps_out, ent_out, top1_out, mean_out
