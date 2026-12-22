"""Packed-GGUF chunked/fused causal-LM forward hooks for SFT, DPO, and GRPO trainers."""

from __future__ import annotations

import contextlib
import inspect
import types
import weakref
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

_TRL_ONLY_KWARGS = (
    "fused_lm_head",
    "use_token_scaling",
    "return_token_metrics",
    "support_ids",
    "score_ids",
    "router_aux_loss_coef",
)
_POSITIONAL_FORWARD_KEYS = (
    "input_ids",
    "attention_mask",
    "position_ids",
    "past_key_values",
    "inputs_embeds",
    "labels",
    "use_cache",
    "output_attentions",
    "output_hidden_states",
    "return_dict",
)


def _unwrap_causal(trainer: Any, candidate: Any) -> Any:
    acc = getattr(trainer, "accelerator", None)
    if acc is not None and hasattr(acc, "unwrap_model"):
        with contextlib.suppress(Exception):
            candidate = acc.unwrap_model(candidate)
    return candidate.get_base_model() if hasattr(candidate, "get_base_model") else candidate


def _resolve_chunked_output_cls() -> type:
    try:
        from trl.trainer.sft_trainer import _ChunkedCELMHeadOutput

        return _ChunkedCELMHeadOutput
    except ImportError:
        from transformers.modeling_outputs import CausalLMOutputWithPast

        @dataclass
        class _FallbackChunkedCEOutput(CausalLMOutputWithPast):
            num_correct_tokens: Any = None
            entropy_sum: Any = None
            num_valid_tokens: Any = None
            aux_loss: Any = None

        return _FallbackChunkedCEOutput


def _resolve_orig_forward_and_sig(causal: Any) -> tuple[Any, inspect.Signature | None]:
    from actuator.adapters.trl.fastpath.loss import _has_fused_forward

    previous = vars(causal).get("forward")
    orig_forward = causal.forward
    prev_func = getattr(previous, "__func__", None)
    prev_code_name = getattr(getattr(prev_func, "__code__", None), "co_name", None)
    if prev_code_name in ("_chunked_ce_forward", "_fused_forward") or _has_fused_forward(causal):
        with contextlib.suppress(Exception):
            closure_orig = inspect.getclosurevars(prev_func).nonlocals.get("original_forward")
            if callable(closure_orig):
                orig_forward = closure_orig
        try:
            return orig_forward, inspect.signature(prev_func)
        except (TypeError, ValueError):
            return orig_forward, None
    try:
        raw_forward = getattr(causal.forward, "__func__", causal.forward)
        sig = inspect.signature(raw_forward)
        if raw_forward is causal.forward and (
            not sig.parameters or next(iter(sig.parameters)) != "self"
        ):
            sig = sig.replace(
                parameters=[
                    inspect.Parameter("self", inspect.Parameter.POSITIONAL_OR_KEYWORD),
                    *sig.parameters.values(),
                ]
            )
        return orig_forward, sig
    except (TypeError, ValueError):
        return orig_forward, None


@dataclass(frozen=True)
class _PackedForwardCtx:
    causal_head: Any
    backbone: Any
    text_config: Any
    orig_forward: Any
    softcap: Any
    logit_scale: Any
    chunk_size: int
    compact_dpo: bool
    compact_grpo: bool
    ref_only: bool
    trainer_ref: Any
    fused_output_cls: Any
    chunked_output_cls: type


def _compact_grpo_outputs(
    ctx: _PackedForwardCtx,
    self_mod: Any,
    h_shift: Any,
    targets_2d: Any,
    mask: Any,
    kwargs: dict[str, Any],
) -> tuple[Any, Any, Any, Any]:
    import torch

    from actuator.adapters.trl.fastpath.loss import packed_chunked_fused_outputs

    if kwargs.get("support_ids") is not None:
        raise ActuatorRefusal(
            "Packed-GGUF GRPO does not support truncated support_ids normalization.",
            code="compat_conflict",
        )
    t_owner = ctx.trainer_ref() if ctx.trainer_ref is not None else None
    eff_temp = float(getattr(t_owner, "temperature", 1.0) or 1.0)
    needs_grad = (not ctx.ref_only) and (torch.is_grad_enabled() or not self_mod.training)
    if needs_grad:
        hidden_kept = h_shift[mask]
        targets_kept = targets_2d[mask]
        if hidden_kept.size(0) == 0:
            zero_anchor = (h_shift.sum() * 0.0).to(torch.float32)
            zeros = h_shift.new_zeros(mask.shape, dtype=torch.float32) + zero_anchor
            return zeros, zeros.clone(), None, None
        lp_k, ent_k, _, _ = packed_chunked_fused_outputs(
            ctx.causal_head,
            hidden_kept,
            targets_kept,
            softcap=ctx.softcap or None,
            temperature=eff_temp,
            logit_scale=ctx.logit_scale,
            chunk_size=ctx.chunk_size,
            compute_entropy=True,
            compute_top1=False,
            compute_mean_logits=False,
            differentiable_entropy=True,
        )
        log_probs = lp_k.new_zeros(mask.shape).masked_scatter(mask, lp_k)
        entropy = None if ent_k is None else ent_k.new_zeros(mask.shape).masked_scatter(mask, ent_k)
        return log_probs, entropy, None, None

    flat_kept = mask.reshape(-1)
    idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return (
            h_shift.new_zeros(mask.shape, dtype=torch.float32),
            h_shift.new_zeros(mask.shape, dtype=torch.float32),
            None,
            None,
        )
    hidden_kept = h_shift.reshape(-1, h_shift.size(-1)).index_select(0, idx)
    targets_kept = targets_2d.reshape(-1).index_select(0, idx)
    lp_k, ent_k, _, _ = packed_chunked_fused_outputs(
        ctx.causal_head,
        hidden_kept,
        targets_kept,
        softcap=ctx.softcap or None,
        temperature=eff_temp,
        logit_scale=ctx.logit_scale,
        chunk_size=ctx.chunk_size,
        compute_entropy=True,
        compute_top1=False,
        compute_mean_logits=False,
        differentiable_entropy=False,
    )
    log_probs = lp_k.new_zeros(flat_kept.shape).index_copy_(0, idx, lp_k).view(mask.shape)
    entropy = (
        None
        if ent_k is None
        else ent_k.new_zeros(flat_kept.shape).index_copy_(0, idx, ent_k).view(mask.shape)
    )
    return log_probs, entropy, None, None


def _compact_dpo_outputs(
    ctx: _PackedForwardCtx, self_mod: Any, h_shift: Any, targets_2d: Any, mask: Any
) -> tuple[Any, Any, Any, Any]:
    import torch

    from actuator.adapters.trl.fastpath.loss import packed_chunked_fused_outputs

    if (not ctx.ref_only) and (torch.is_grad_enabled() or not self_mod.training):
        hidden_kept = h_shift[mask]
        targets_kept = targets_2d[mask]
        if hidden_kept.size(0) == 0:
            z_f = h_shift.new_zeros(mask.shape, dtype=torch.float32)
            return z_f, z_f.clone(), h_shift.new_zeros(mask.shape, dtype=torch.bool), z_f.clone()
        lp_k, ent_k, top1_k, mean_k = packed_chunked_fused_outputs(
            ctx.causal_head,
            hidden_kept,
            targets_kept,
            softcap=ctx.softcap or None,
            logit_scale=ctx.logit_scale,
            chunk_size=ctx.chunk_size,
            compute_entropy=True,
            compute_top1=True,
            compute_mean_logits=True,
        )
        log_probs = lp_k.new_zeros(mask.shape).masked_scatter(mask, lp_k)
        entropy = None if ent_k is None else ent_k.new_zeros(mask.shape).masked_scatter(mask, ent_k)
        is_top1 = (
            None
            if top1_k is None
            else top1_k.new_zeros(mask.shape, dtype=torch.bool).masked_scatter(mask, top1_k)
        )
        mean_logits = (
            None if mean_k is None else mean_k.new_zeros(mask.shape).masked_scatter(mask, mean_k)
        )
        return log_probs, entropy, is_top1, mean_logits

    flat_kept = mask.reshape(-1)
    idx = torch.nonzero(flat_kept, as_tuple=False).squeeze(1)
    if idx.numel() == 0:
        return h_shift.new_zeros(mask.shape, dtype=torch.float32), None, None, None
    hidden_kept = h_shift.reshape(-1, h_shift.size(-1)).index_select(0, idx)
    targets_kept = targets_2d.reshape(-1).index_select(0, idx)
    lp_k, _, _, _ = packed_chunked_fused_outputs(
        ctx.causal_head,
        hidden_kept,
        targets_kept,
        softcap=ctx.softcap or None,
        logit_scale=ctx.logit_scale,
        chunk_size=ctx.chunk_size,
        compute_entropy=False,
        compute_top1=False,
        compute_mean_logits=False,
    )
    return (
        lp_k.new_zeros(flat_kept.shape).index_copy_(0, idx, lp_k).view(mask.shape),
        None,
        None,
        None,
    )


def _run_packed_fused_output(
    ctx: _PackedForwardCtx, self_mod: Any, outputs: Any, hidden_states: Any, call_kw: dict[str, Any]
) -> Any:
    import torch

    from actuator.adapters.trl.fastpath.loss import (
        _divisor,
        _moe_aux_loss,
        packed_chunked_fused_outputs,
    )

    labels = call_kw.get("labels")
    shift_labels = call_kw.get("shift_labels")
    if shift_labels is None:
        if hidden_states.ndim >= 3 and labels.ndim >= 2:
            h_shift = hidden_states[..., :-1, :].contiguous()
            targets_2d = labels[..., 1:].contiguous()
        else:
            h_shift = hidden_states
            targets_2d = labels
    else:
        h_shift = hidden_states
        targets_2d = shift_labels
    targets_2d = targets_2d.to(device=h_shift.device, dtype=torch.long)
    mask = targets_2d != -100

    if ctx.compact_grpo:
        log_probs, entropy, is_top1, mean_logits = _compact_grpo_outputs(
            ctx, self_mod, h_shift, targets_2d, mask, call_kw
        )
    elif ctx.compact_dpo:
        log_probs, entropy, is_top1, mean_logits = _compact_dpo_outputs(
            ctx, self_mod, h_shift, targets_2d, mask
        )
    else:
        log_probs, entropy, is_top1, mean_logits = packed_chunked_fused_outputs(
            ctx.causal_head,
            h_shift,
            targets_2d,
            softcap=ctx.softcap or None,
            logit_scale=ctx.logit_scale,
            chunk_size=ctx.chunk_size,
            compute_entropy=True,
            compute_top1=True,
            compute_mean_logits=False,
        )

    loss = -log_probs.sum() / _divisor(mask, call_kw.get("num_items_in_batch"))
    aux_loss = None
    if call_kw.get("output_router_logits"):
        loss, aux_loss = _moe_aux_loss(
            outputs,
            ctx.text_config,
            call_kw.get("attention_mask"),
            call_kw.get("router_aux_loss_coef"),
            loss,
        )
    return ctx.fused_output_cls(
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


def _run_packed_chunked_output(
    ctx: _PackedForwardCtx, self_mod: Any, outputs: Any, hidden_states: Any, call_kw: dict[str, Any]
) -> Any:
    from actuator.adapters.trl.fastpath.loss import packed_chunked_causal_lm_loss

    loss, num_correct, entropy_sum, num_valid = packed_chunked_causal_lm_loss(
        ctx.causal_head,
        hidden_states,
        call_kw.get("labels"),
        shift_labels=call_kw.get("shift_labels"),
        num_items_in_batch=call_kw.get("num_items_in_batch"),
        softcap=ctx.softcap or None,
        chunk_size=ctx.chunk_size,
        return_metrics=True,
    )
    output_router_logits = call_kw.get("output_router_logits")
    aux_loss = getattr(outputs, "aux_loss", None)
    if (
        aux_loss is None
        and output_router_logits
        and getattr(outputs, "router_logits", None) is not None
    ):
        from transformers.models.mixtral.modeling_mixtral import load_balancing_loss_func

        num_experts = (
            getattr(self_mod, "num_experts", None)
            or getattr(ctx.text_config, "num_experts", None)
            or getattr(ctx.text_config, "num_local_experts", None)
            or getattr(ctx.text_config, "n_routed_experts", None)
        )
        top_k = getattr(ctx.text_config, "num_experts_per_tok", None)
        if num_experts and top_k:
            aux_loss = load_balancing_loss_func(
                outputs.router_logits, num_experts, top_k, call_kw.get("attention_mask")
            )
    if aux_loss is not None and output_router_logits:
        coef = float(getattr(ctx.text_config, "router_aux_loss_coef", 0.0) or 0.0)
        if coef > 0.0:
            loss = loss + coef * aux_loss.to(loss.device, loss.dtype)
    return ctx.chunked_output_cls(
        loss=loss,
        logits=None,
        past_key_values=getattr(outputs, "past_key_values", None),
        hidden_states=getattr(outputs, "hidden_states", None),
        attentions=getattr(outputs, "attentions", None),
        num_correct_tokens=num_correct,
        entropy_sum=entropy_sum,
        num_valid_tokens=num_valid,
        aux_loss=aux_loss,
    )


def _attach_packed_forward(
    causal: Any,
    causal_head: Any,
    *,
    chunk_size: int,
    fused_output_cls: Any,
    compact_dpo: bool = False,
    compact_grpo: bool = False,
    ref_only: bool = False,
    trainer_ref: Any = None,
) -> bool:
    from actuator.adapters.trl.fastpath.loss import _logit_scale_of, _softcap_of

    backbone = getattr(causal, "base_model", None)
    if backbone is None or backbone is causal:
        backbone = getattr(causal, "model", None)
    if backbone is None or backbone is causal:
        return False
    if getattr(causal, "_actuator_packed_gguf_loss", False):
        return True

    orig_forward, forward_sig = _resolve_orig_forward_and_sig(causal)
    config = getattr(causal, "config", None)
    text_config = (
        config.get_text_config()
        if config is not None and hasattr(config, "get_text_config")
        else config
    )
    ctx = _PackedForwardCtx(
        causal_head=causal_head,
        backbone=backbone,
        text_config=text_config,
        orig_forward=orig_forward,
        softcap=_softcap_of(causal),
        logit_scale=_logit_scale_of(causal),
        chunk_size=chunk_size,
        compact_dpo=compact_dpo,
        compact_grpo=compact_grpo,
        ref_only=ref_only,
        trainer_ref=trainer_ref,
        fused_output_cls=fused_output_cls,
        chunked_output_cls=_resolve_chunked_output_cls(),
    )

    def _packed_gguf_forward(self: Any, *args: Any, **kwargs: Any) -> Any:
        call_kw = dict(kwargs)
        for key, val in zip(_POSITIONAL_FORWARD_KEYS, args, strict=False):
            call_kw.setdefault(key, val)
        labels = call_kw.get("labels")
        shift_labels = call_kw.get("shift_labels")
        if (
            (labels is None and shift_labels is None)
            or call_kw.get("output_logits", False)
            or call_kw.get("past_key_values") is not None
            or call_kw.get("cache") is not None
        ):
            pass_kw = {k: v for k, v in call_kw.items() if k not in _TRL_ONLY_KWARGS}
            return ctx.orig_forward(**pass_kw)

        output_router_logits = call_kw.get("output_router_logits")
        if output_router_logits is None:
            output_router_logits = getattr(ctx.text_config, "output_router_logits", False)
        call_kw["output_router_logits"] = output_router_logits

        skip = {
            "logits_to_keep",
            "use_cache",
            "labels",
            "shift_labels",
            "num_items_in_batch",
            "past_key_values",
            "return_dict",
            *_TRL_ONLY_KWARGS,
        }
        bb_kwargs = {k: v for k, v in call_kw.items() if k not in skip and v is not None}
        if output_router_logits:
            bb_kwargs["output_router_logits"] = True
        else:
            bb_kwargs.pop("output_router_logits", None)
        outputs = ctx.backbone(past_key_values=None, use_cache=False, return_dict=True, **bb_kwargs)
        hidden_states = outputs[0] if isinstance(outputs, tuple) else outputs.last_hidden_state
        if call_kw.get("fused_lm_head", False) and ctx.fused_output_cls is not None:
            return _run_packed_fused_output(ctx, self, outputs, hidden_states, call_kw)
        return _run_packed_chunked_output(ctx, self, outputs, hidden_states, call_kw)

    if forward_sig is not None:
        _packed_gguf_forward.__signature__ = forward_sig
    _packed_gguf_forward._actuator_original_forward = orig_forward
    causal.forward = types.MethodType(_packed_gguf_forward, causal)
    causal._actuator_packed_gguf_loss = True
    return True


def _attach_policy_and_ref(
    trainer: Any,
    target: Any,
    head: Any,
    *,
    chunk_size: int,
    fused_cls: Any,
    is_gguf_output_head: Any,
    compact_dpo: bool = False,
    compact_grpo: bool = False,
    trainer_ref: Any = None,
) -> bool:
    models: list[tuple[Any, Any, bool]] = [(target, head, False)]
    ref_model = getattr(trainer, "ref_model", None)
    if ref_model is not None:
        ref_target = _unwrap_causal(trainer, ref_model)
        ref_head = (
            ref_target.get_output_embeddings()
            if hasattr(ref_target, "get_output_embeddings")
            else None
        )
        if ref_head is not None and is_gguf_output_head(ref_head):
            models.append((ref_target, ref_head, True))
    installed_any = False
    for causal_m, head_m, is_ref in models:
        if _attach_packed_forward(
            causal_m,
            head_m,
            chunk_size=chunk_size,
            fused_output_cls=fused_cls,
            compact_dpo=compact_dpo,
            compact_grpo=compact_grpo,
            ref_only=is_ref,
            trainer_ref=trainer_ref,
        ):
            installed_any = True
    return installed_any


def install_packed_gguf_loss(trainer: Any, model: Any = None, *, chunk_size: int = 256) -> bool:
    """Wire chunked packed-GGUF loss onto a trainer whose ``lm_head`` is an ``ActuatorGGUFOutputHead``."""
    try:
        from actuator.adapters.trl.fastpath.gguf_packed import is_gguf_output_head
        from actuator.adapters.trl.fastpath.loss import _has_fused_forward
    except ImportError:
        return False

    model = getattr(trainer, "model", None) if model is None else model
    if model is None:
        return False
    target = _unwrap_causal(trainer, model)
    head = target.get_output_embeddings() if hasattr(target, "get_output_embeddings") else None
    if head is None or not is_gguf_output_head(head):
        return False

    fused_cls: Any = None
    try:
        from trl.trainer.utils import FusedCausalLMOutput

        fused_cls = FusedCausalLMOutput
    except ImportError:
        pass

    dpo_cls: Any = None
    try:
        from trl import DPOTrainer

        dpo_cls = DPOTrainer
    except ImportError:
        pass
    if dpo_cls is not None and isinstance(trainer, dpo_cls):
        if getattr(trainer, "_actuator_packed_gguf_dpo", False):
            return True
        if (
            getattr(trainer, "use_weighting", False)
            or getattr(trainer, "compute_metrics", None) is not None
        ):
            return False
        if fused_cls is not None and (
            _has_fused_forward(target) or not hasattr(trainer, "_get_per_token_logps_and_entropies")
        ):
            installed = _attach_policy_and_ref(
                trainer,
                target,
                head,
                chunk_size=chunk_size,
                fused_cls=fused_cls,
                is_gguf_output_head=is_gguf_output_head,
                compact_dpo=True,
            )
            if installed:
                trainer._actuator_packed_gguf_dpo = True
            return installed
        return False

    grpo_cls: Any = None
    try:
        from trl import GRPOTrainer

        grpo_cls = GRPOTrainer
    except ImportError:
        pass
    if grpo_cls is not None and isinstance(trainer, grpo_cls):
        if getattr(getattr(trainer, "args", None), "cast_lm_head_to_fp32", False):
            raise ActuatorRefusal(
                "trainer_args.cast_lm_head_to_fp32: true is incompatible with packed GGUF output "
                "heads (TRL replaces ActuatorGGUFOutputHead.forward with dense F.linear on packed "
                "bytes). Remove trainer_args.cast_lm_head_to_fp32 (packed-GGUF chunked loss "
                "already computes logits and log-probs in FP32).",
                code="compat_conflict",
            )
        if getattr(trainer, "_actuator_packed_gguf_grpo", False):
            return True
        if fused_cls is not None and _has_fused_forward(target):
            installed = _attach_policy_and_ref(
                trainer,
                target,
                head,
                chunk_size=chunk_size,
                fused_cls=fused_cls,
                is_gguf_output_head=is_gguf_output_head,
                compact_grpo=True,
                trainer_ref=weakref.ref(trainer),
            )
            if installed:
                trainer._actuator_packed_gguf_grpo = True
            return installed
        return False

    sft_cls: Any = None
    try:
        from trl import SFTTrainer

        sft_cls = SFTTrainer
    except ImportError:
        pass
    trainer_args = getattr(trainer, "args", None)
    loss_type = getattr(trainer_args, "loss_type", None)
    if (
        sft_cls is None
        or not isinstance(trainer, sft_cls)
        or any(cls.__name__ == "ActuatorDistillTrainer" for cls in type(trainer).__mro__)
        or getattr(trainer, "compute_loss_func", None) is not None
        or getattr(trainer, "label_smoother", None) is not None
        or (
            loss_type != "chunked_nll"
            and not (loss_type in ("nll", "dft") and _has_fused_forward(target))
        )
        or bool(getattr(trainer_args, "use_liger_kernel", False))
    ):
        return False
    return _attach_packed_forward(target, head, chunk_size=chunk_size, fused_output_cls=fused_cls)
