"""TRL SFT/DPO fused LM head installation, eligibility checks, and forward dispatch."""

from __future__ import annotations

import contextlib
import importlib.util
import inspect
import types
import weakref
from typing import Any

import torch

from actuator.errors import ActuatorDefect

_ROW_BYTES = 1024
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


def _softcap_of(target: Any) -> float:
    config = getattr(target, "config", None)
    if config is None:
        return 0.0
    text = config.get_text_config() if hasattr(config, "get_text_config") else config
    cap = getattr(text, "final_logit_softcapping", None)
    return float(cap) if isinstance(cap, (int, float)) and cap > 0 else 0.0


def _logit_scale_of(target: Any) -> float:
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
    previous = vars(target).get("forward")
    code = getattr(getattr(previous, "__func__", None), "__code__", None)
    return code is not None and (
        code.co_name == "_fused_forward"
        or "fused_lm_head" in code.co_varnames[: code.co_argcount + code.co_kwonlyargcount]
    )


def _divisor(mask: Any, num_items_in_batch: Any) -> Any:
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
    aux_loss = None
    router_logits = getattr(backbone_outputs, "router_logits", None)
    if router_logits is not None:
        valid: tuple[Any, ...] = (
            (router_logits,)
            if isinstance(router_logits, torch.Tensor)
            else tuple(x for x in router_logits if isinstance(x, torch.Tensor))
        )
        if valid:
            from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

            num_experts = valid[0].shape[-1]
            top_k = getattr(text_config, "num_experts_per_tok", None)
            if num_experts and top_k:
                aux_loss = load_balancing_loss_func(valid, num_experts, top_k, attention_mask)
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


def _inactive(why: str) -> dict[str, Any]:
    return {"active": False, "modules": 0, "why_not": why}


def _causal(model: Any) -> Any:
    return model.get_base_model() if hasattr(model, "get_base_model") else model


def _output_head(target: Any) -> Any:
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
        config.get_text_config()
        if config is not None and hasattr(config, "get_text_config")
        else config
    )
    for scale_attr in ("logit_scale", "output_multiplier", "lm_head_multiplier", "logits_scaling"):
        scale_val = getattr(text, scale_attr, None)
        if (
            not isinstance(scale_val, bool)
            and isinstance(scale_val, (int, float))
            and float(scale_val) != 1.0
        ):
            return (
                f"the model declares {scale_attr}={scale_val}, which fused_loss does not "
                f"apply; {done}"
            )
    weight = head.weight
    if getattr(head, "is_gguf_output_head", False) or getattr(head, "is_gguf_linear", False):
        return (
            "the output head is a packed GGUF module (ActuatorGGUFOutputHead), which uses "
            f"packed_chunked_causal_lm_loss instead of Triton BF16 CE; {done}"
        )
    if (
        hasattr(head, "quant_state")
        or hasattr(weight, "quant_state")
        or not weight.is_floating_point()
    ):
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
    from actuator.adapters.trl.fastpath.attention import _AUTOCAST
    from actuator.adapters.trl.fastpath.loss import _trial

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


def _run_fused_kl_forward(
    self_mod: Any,
    tr: Any,
    anchor: Any,
    backbone_outputs: Any,
    weight: Any,
    fwd_args: tuple[Any, ...],
    fwd_kwargs: dict[str, Any],
    call_meta: dict[str, Any],
) -> Any:
    from trl.trainer.utils import FusedCausalLMOutput
    from actuator.adapters.trl.fastpath.loss import _loss_with_kl

    kl_step, kl_num_items = call_meta["kl_ctx"]
    labels = call_meta["labels"]
    shift_labels = call_meta["shift_labels"]
    num_items_in_batch = call_meta["num_items_in_batch"]
    softcap = call_meta["softcap"]
    text_config = call_meta["text_config"]

    effective_num_items = num_items_in_batch if num_items_in_batch is not None else kl_num_items
    drop_keys = {
        "past_key_values",
        "output_router_logits",
        "output_hidden_states",
        "output_attentions",
        "use_cache",
        "return_dict",
    }
    ref_kwargs = {k: v for k, v in fwd_kwargs.items() if k not in drop_keys}
    ref_kwargs.update({"use_cache": False, "output_router_logits": False, "return_dict": True})

    resolved_ref = getattr(tr, "_actuator_preserve_ref_model", None) or getattr(
        tr, "ref_model", None
    )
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
            ref_out = ref_causal.base_model(*fwd_args, **ref_kwargs)
    else:
        pol_model = getattr(tr, "_actuator_live_model", None) or tr.model
        unwrapped = (
            accelerator.unwrap_model(pol_model)
            if accelerator is not None and hasattr(accelerator, "unwrap_model")
            else getattr(pol_model, "module", pol_model)
        )
        ref_head_weight = None
        walks = getattr(tr, "_actuator_lean_step", None)
        adapter_ctx = (
            walks.fast_disable_adapters(unwrapped)
            if walks is not None and walks.can_fast_disable_adapters(unwrapped)
            else unwrapped.disable_adapter()
        )
        eval_target = (
            pol_model
            if walks is not None and getattr(walks, "model", None) in (None, pol_model)
            else self_mod
        )
        with adapter_ctx, _eval_mode(eval_target, walks=walks), torch.no_grad():
            ref_out = self_mod.base_model(*fwd_args, **ref_kwargs)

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
        attn_mask = fwd_kwargs.get("attention_mask")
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

    anchor.record_fused_kl(kl_sum_scaled, kl_counted, step=kl_step, kl_coef=anchor.kl_coef)
    aux_loss = None
    if fwd_kwargs.get("output_router_logits"):
        _, aux_loss = _moe_aux_loss(
            backbone_outputs, text_config, fwd_kwargs.get("attention_mask"), 0.0, loss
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


def _run_fused_ce_forward(
    backbone_outputs: Any,
    weight: Any,
    fwd_kwargs: dict[str, Any],
    call_meta: dict[str, Any],
) -> Any:
    from trl.trainer.utils import FusedCausalLMOutput
    from actuator.adapters.trl.fastpath.loss import _FusedCrossEntropy, fused_token_nll

    labels = call_meta["labels"]
    shift_labels = call_meta["shift_labels"]
    compact_dpo = call_meta["compact_dpo"]
    ref_only = call_meta["ref_only"]
    softcap = call_meta["softcap"]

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
            losses, entropies, top1, means = _FusedCrossEntropy.apply(
                hidden_kept,
                weight,
                targets_kept.contiguous(),
                torch.ones((), dtype=torch.float32, device=hidden_kept.device),
                True,
                hidden_kept.requires_grad,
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
            log_probs = nll.new_zeros(flat_kept.shape).index_copy_(0, idx, -nll).view(mask.shape)
            entropy = is_top1 = mean_logits = None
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

    loss = -log_probs.sum() / _divisor(mask, call_meta["num_items_in_batch"])
    aux_loss = None
    if fwd_kwargs.get("output_router_logits"):
        loss, aux_loss = _moe_aux_loss(
            backbone_outputs,
            call_meta["text_config"],
            fwd_kwargs.get("attention_mask"),
            call_meta["router_aux_loss_coef"],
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


def _install_fused_forward(
    target: Any,
    *,
    softcap: float,
    compact_dpo: bool,
    ref_only: bool = False,
    trainer_ref: Any = None,
) -> None:
    """Replace TRL 1.19's ``_fused_forward`` on ``target`` with Actuator's Triton fused head."""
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
        weight = _output_head(self).weight

        tr = trainer_ref() if trainer_ref is not None else None
        kl_ctx = getattr(tr, "_actuator_fused_kl_context", None) if tr is not None else None
        anchor = getattr(tr, "_actuator_preserve_anchor", None) if tr is not None else None
        call_meta = {
            "kl_ctx": kl_ctx,
            "labels": labels,
            "shift_labels": shift_labels,
            "num_items_in_batch": num_items_in_batch,
            "router_aux_loss_coef": router_aux_loss_coef,
            "softcap": softcap,
            "compact_dpo": compact_dpo,
            "ref_only": ref_only,
            "text_config": text_config,
        }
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
            return _run_fused_kl_forward(
                self, tr, anchor, backbone_outputs, weight, args, kwargs, call_meta
            )
        return _run_fused_ce_forward(backbone_outputs, weight, kwargs, call_meta)

    forward.__signature__ = inspect.signature(previous.__func__)
    target.forward = types.MethodType(forward, target)


def _install_dpo(trainer: Any) -> dict[str, Any]:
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
    softcap = _softcap_of(policy)
    _, problem = _logits_dtype(
        trainer.args, _output_head(policy).weight, _DPO_DONE, softcap=softcap
    )
    if problem is not None:
        return _inactive(problem)
    for target, is_ref in targets:
        _install_fused_forward(
            target, softcap=_softcap_of(target), compact_dpo=True, ref_only=is_ref
        )
    return {"active": True, "modules": len(targets), "why_not": None, "softcap": softcap or None}


def install(trainer: Any) -> dict[str, Any]:
    """Install fused SFT/DPO cross-entropy on ``trainer`` when structurally eligible."""
    from trl import DPOTrainer, SFTTrainer

    if isinstance(trainer, DPOTrainer):
        return _install_dpo(trainer)
    if not isinstance(trainer, SFTTrainer):
        return _inactive(
            f"fused_loss replaces SFT's and DPO's losses, and {type(trainer).__name__} trains "
            f"another method with its own loss"
        )
    cls_compute = getattr(type(trainer), "compute_loss", None)
    if (
        cls_compute is not SFTTrainer.compute_loss
        and getattr(trainer, "_actuator_lean_step", None) is None
    ):
        return _inactive(
            (
                f"fused_loss replaces standard SFT's loss, and {type(trainer).__name__} "
                "defines its own compute_loss"
            )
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
            (
                "label_smoothing_factor > 0 requires full logits, so fused_loss leaves TRL's "
                "forward in place"
            )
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
    softcap = _softcap_of(target)
    _, problem = _logits_dtype(args, _output_head(target).weight, _DONE, softcap=softcap)
    if problem is not None:
        return _inactive(problem)
    _install_fused_forward(
        target, softcap=softcap, compact_dpo=False, trainer_ref=weakref.ref(trainer)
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
