"""Log-probabilities, NLL and KL from hidden states and a model's own output head."""

from __future__ import annotations

import math
from collections.abc import Callable, Mapping
from dataclasses import dataclass
from typing import Any, Literal

from actuator.adapters.trl.fastpath._patch import base_of


@dataclass(frozen=True)
class LmHeadInfo:
    backbone: Any | None
    lm_head: Any | None
    softcap: float | None
    logit_scale: float
    is_packed_gguf: bool
    is_plain_linear: bool
    unwrapped: Any


def _number(value: Any) -> float | None:
    counts = isinstance(value, (int, float)) and not isinstance(value, bool)
    return float(value) if counts else None


def _text_config(model: Any) -> Any:
    config = getattr(model, "config", None)
    if hasattr(config, "get_text_config"):
        text = config.get_text_config()
        if text is not config:
            return text
    return getattr(config, "text_config", None) or config


def logit_scale_and_softcap(model: Any) -> tuple[float, float | None]:
    """What the model multiplies its logits by, and the tanh cap it puts on them."""
    text = _text_config(base_of(model))
    cap = _number(getattr(text, "final_logit_softcapping", None))
    cap = cap if cap is not None and cap > 0.0 else None
    for name in ("logit_scale", "output_multiplier", "lm_head_multiplier"):
        scale = _number(getattr(text, name, None))
        if scale is not None:
            return scale, cap
    scaling = _number(getattr(text, "logits_scaling", None))
    if not scaling:
        return 1.0, cap
    return scaling if getattr(text, "model_type", None) == "hyperclovax" else 1.0 / scaling, cap


def _is_plain_dense_linear(head: Any) -> bool:
    import torch

    if type(head) is not torch.nn.Linear or hasattr(head, "lora_A"):
        return False
    weight = head.weight
    quantized = getattr(weight, "quant_state", None) is not None
    return not quantized and weight.is_floating_point() and weight.dim() == 2


def resolve_lm_head_and_softcap(model: Any) -> LmHeadInfo:
    import torch

    base = base_of(model)
    scale, cap = logit_scale_and_softcap(base)
    getter = getattr(base, "get_output_embeddings", None)
    head = (getter() if callable(getter) else None) or getattr(base, "lm_head", None)
    backbone = None
    configs = getattr(model, "peft_config", None)
    extra = getattr(model, "active_adapters", None)
    names = [
        getattr(model, "active_adapter", None),
        *(extra if isinstance(extra, (list, tuple)) else ()),
    ]
    learns_prompt = isinstance(configs, Mapping) and any(
        n in configs and getattr(configs[n], "is_prompt_learning", False) for n in names
    )
    if (
        not getattr(getattr(base, "config", None), "is_encoder_decoder", False)
        and not learns_prompt
    ):
        parts = (
            getattr(base, n, None)
            for n in ("model", "transformer", "gpt_neox", "decoder", "base_model")
        )
        backbone = next(
            (p for p in parts if isinstance(p, torch.nn.Module) and p is not base), None
        )
    packed = bool(getattr(head, "is_gguf_output_head", False))
    return LmHeadInfo(backbone, head, cap, scale, packed, _is_plain_dense_linear(head), base)


def _head_info(head: Any) -> LmHeadInfo:
    """``head`` may be the resolved head, a module, a weight, ``(weight, bias)`` or ``None``."""
    if isinstance(head, LmHeadInfo):
        return head
    packed = bool(getattr(head, "is_gguf_output_head", False))
    return LmHeadInfo(None, head, None, 1.0, packed, _is_plain_dense_linear(head), None)


def _project_chunk(
    chunk: Any, head: Any, temp: float = 1.0, softcap: float | None = None, scale: float = 1.0
) -> Any:
    """Float32 logits of ``chunk``; with no ``head``, ``chunk`` holds logits already."""
    import torch

    if head is None:
        logits = chunk
    elif getattr(head, "is_gguf_output_head", False):
        from actuator.adapters.trl.fastpath.loss import _project_packed_head_tiled

        logits = _project_packed_head_tiled(head, chunk)
    else:
        pair = head if isinstance(head, tuple) else (head, None)
        weight = pair[0] if isinstance(pair[0], torch.Tensor) else getattr(head, "weight", None)
        if weight is not None and weight.device.type != "meta":
            chunk = chunk.to(weight.device, weight.dtype if weight.is_floating_point() else None)
        if isinstance(head, (tuple, torch.Tensor, torch.nn.Embedding)):
            logits = torch.nn.functional.linear(chunk, weight, pair[1])
        else:
            logits = head(chunk)
    logits = logits.float()
    if scale != 1.0:
        logits = logits * scale
    if softcap is not None:
        logits = softcap * torch.tanh(logits / softcap)
    return logits / temp if temp != 1.0 else logits


def _projection(info: LmHeadInfo, temperature: float) -> Callable[[Any], Any]:
    return lambda chunk: _project_chunk(
        chunk, info.lm_head, temperature, info.softcap, info.logit_scale
    )


def _fused_nll(head: Any) -> Callable[[Any, Any], Any] | None:
    """A kernel for the NLL by row of a dense CUDA head, without a gradient."""
    import torch

    from actuator.adapters.trl.fastpath import loss

    if not _is_plain_dense_linear(head) or head.weight.device.type != "cuda":
        return None
    weight = head.weight
    if weight.dtype not in (torch.float16, torch.bfloat16, torch.float32):
        return None
    if head.bias is None and loss.kernel_problem(weight.dtype, len(weight), weight.device) is None:

        def kernel(hidden: Any, targets: Any) -> Any:
            return loss.fused_token_nll(hidden, weight, targets)

    else:
        try:
            from liger_kernel.transformers.functional import (
                liger_fused_linear_cross_entropy as liger,
            )
        except ImportError:
            return None

        def kernel(hidden: Any, targets: Any) -> Any:
            told = {"ignore_index": -100, "reduction": "none"}
            return liger(hidden, weight, targets, head.bias, **told).float()

    def nll(hidden: Any, targets: Any) -> Any:
        # A tied head can sit on another card than the last layer, and Liger runs on the current one.
        with torch.cuda.device(weight.device):
            return kernel(hidden.to(weight), targets.to(weight.device))

    return nll


def has_fused_cuda_nll(info: LmHeadInfo) -> bool:
    model = info.unwrapped
    if info.backbone is None or info.softcap is not None or info.logit_scale != 1.0:
        return False
    if any(hasattr(model, name) for name in ("vision_tower", "visual")):
        return False
    if getattr(_text_config(model), "output_router_logits", False):
        return False
    return _fused_nll(info.lm_head) is not None


def _check(temperature: float, chunk_size: int) -> None:
    if not math.isfinite(temperature) or temperature <= 0.0 or chunk_size < 1:
        raise ValueError(f"Invalid temperature={temperature!r} or chunk_size={chunk_size!r}")


def chunked_token_logps(
    hidden_states: Any,
    target_ids: Any,
    lm_head: Any = None,
    *,
    mask: Any = None,
    chunk_size: int = 1024,
    temperature: float = 1.0,
    ignore_index: int | None = -100,
    over: float = 1.0,
) -> Any:
    """Log-probability of each target, zero where it is masked. ``over``: see ``loss.by_rows``."""
    import torch

    from actuator.adapters.trl.fastpath.loss import kept_rows, spread, token_stats

    _check(temperature, chunk_size)
    info = _head_info(lm_head)
    flat = hidden_states.reshape(-1, hidden_states.shape[-1])
    targets = target_ids.reshape(-1).to(device=flat.device, dtype=torch.long)
    kept = kept_rows(targets, mask, ignore_index)
    hidden = flat if kept is None else flat.index_select(0, kept)
    wanted = targets if kept is None else targets.index_select(0, kept)
    plain = info.softcap is None and info.logit_scale == 1.0 and temperature == 1.0
    learns = hidden.requires_grad or getattr(info.lm_head, "weight", hidden).requires_grad
    fused = None
    if plain and len(wanted) and not (torch.is_grad_enabled() and learns):
        fused = _fused_nll(info.lm_head)
    if fused is not None:
        return spread(-fused(hidden, wanted), kept, target_ids.shape)
    logps = token_stats(
        hidden,
        wanted,
        _projection(info, temperature),
        chunk_size=chunk_size,
        head=info.lm_head,
        over=over,
    )[0]
    return spread(logps, kept, target_ids.shape)


def chunked_nll(
    hidden_states: Any,
    labels: Any,
    lm_head: Any = None,
    *,
    chunk_size: int = 128,
    ignore_index: int = -100,
    reduction: Literal["mean", "sum", "none"] = "mean",
) -> Any:
    if reduction not in ("mean", "sum", "none"):
        raise ValueError(f"reduction must be 'mean', 'sum', or 'none', got {reduction!r}")
    over = 1.0
    if reduction == "mean":
        over = max(1.0, float((labels != ignore_index).sum()))
    nll = 0.0 - chunked_token_logps(
        hidden_states, labels, lm_head, chunk_size=chunk_size, ignore_index=ignore_index, over=over
    )
    return nll if reduction == "none" else nll.sum() / over


def chunked_kl_jsd(
    student_hidden: Any,
    teacher_hidden: Any,
    student_head: Any = None,
    teacher_head: Any = None,
    mask: Any = None,
    *,
    mode: Literal["forward_kl", "reverse_kl", "jsd"] = "forward_kl",
    temperature: float = 1.0,
    chunk_size: int = 128,
    reduction: Literal["mean", "none"] = "mean",
    t_squared: bool = True,
) -> Any:
    """Divergence of the student from the teacher over the rows in ``mask``."""
    from actuator.adapters.trl.fastpath import loss

    if mode not in ("forward_kl", "reverse_kl", "jsd") or reduction not in ("mean", "none"):
        raise ValueError(f"Invalid mode={mode!r} or reduction={reduction!r}")
    _check(temperature, chunk_size)
    own = _head_info(student_head)
    ref = own if teacher_head is None else _head_info(teacher_head)
    hidden = student_hidden.reshape(-1, student_hidden.shape[-1])
    ref_hidden = teacher_hidden.reshape(-1, teacher_hidden.shape[-1])
    kept = loss.kept_rows(hidden, mask, None)
    if kept is not None:
        hidden = hidden.index_select(0, kept)
        ref_hidden = ref_hidden.index_select(0, kept.to(ref_hidden.device))
    scale = temperature**2 if t_squared else 1.0
    dense = all(
        head.is_plain_linear and head.lm_head.bias is None and head.logit_scale == 1.0
        for head in (own, ref)
    )
    if dense and reduction == "mean" and mode != "jsd" and own.softcap == ref.softcap:
        direction = mode.removesuffix("_kl")
        kl = loss.KLTerm(scale / temperature**2, temperature, direction, own.softcap or 0.0)
        mean = loss.fused_kl(hidden, ref_hidden, (own.lm_head.weight, ref.lm_head.weight), kl)
        if mean is not None:
            return mean
    over = max(1, len(hidden)) / scale if reduction == "mean" else 1.0 / scale
    rows = loss.divergence(
        hidden,
        ref_hidden,
        _projection(own, temperature),
        _projection(ref, temperature),
        mode=mode,
        chunk_size=chunk_size,
        head=own.lm_head,
        over=over,
    )
    if reduction == "mean":
        return rows.sum() / over
    return loss.spread(rows, kept, student_hidden.shape[:-1]) / over


@dataclass(frozen=True)
class TokenScores:
    logps: Any
    mask: Any


def _hidden_and_head(model: Any, ids: Any, attn_mask: Any) -> tuple[Any, Any]:
    info = resolve_lm_head_and_softcap(model)
    if info.backbone is not None and info.lm_head is not None:
        out = info.backbone(input_ids=ids, attention_mask=attn_mask, use_cache=False)
        hidden = out.last_hidden_state if hasattr(out, "last_hidden_state") else out[0]
        return hidden[:, :-1], info
    out = model(input_ids=ids, attention_mask=attn_mask, use_cache=False)
    return out.logits[:, :-1], None


def score(
    model: Any, batch: Mapping[str, Any], *, temperature: float = 1.0, chunk_size: int = 1024
) -> TokenScores:
    """Log-probabilities of a batch's target tokens and the valid-token mask."""
    ids = batch["input_ids"]
    attention = batch.get("attention_mask")
    labels = batch.get("labels")
    targets = (ids if labels is None else labels)[:, 1:]
    mask = targets != -100
    if attention is not None:
        mask = mask & attention[:, 1:].to(mask)
    hidden, head = _hidden_and_head(model, ids, attention)
    logps = chunked_token_logps(
        hidden,
        targets.clamp_min(0),
        head,
        mask=mask,
        chunk_size=chunk_size,
        temperature=temperature,
        ignore_index=None,
    )
    return TokenScores(logps, mask)
