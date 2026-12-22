"""Fused Triton Split-K decode kernels, eager attention fallback, and Transformers attention registration.

Pure stdlib at import time; ``torch``, ``triton``, and ``transformers`` are imported lazily.
"""

from __future__ import annotations

import sys
import threading
from dataclasses import dataclass
from typing import Any

from actuator.adapters.inference._kv_quant import (
    _FP16_DOT_Q_MAX_ABS,
    _next_power_of_two,
    _use_fp16_dot,
)
from actuator.adapters.inference._kv_triton_kernels import (
    _TRITON_KERNELS as _TRITON_KERNELS,
    _TRITON_LOCK as _TRITON_LOCK,
    _TRITON_UNAVAILABLE as _TRITON_UNAVAILABLE,
    _get_triton_kernels,
    _make_int3_kernel as _make_int3_kernel,
    _make_int4_kernel as _make_int4_kernel,
    _make_reduce_and_merge_kernels as _make_reduce_and_merge_kernels,
)

ATTN_IMPL_NAME = "actuator_compressed_kv"

_ATTN_LOCK = threading.Lock()
_ATTENTION_REGISTERED = False


def is_compressed_kv_attention_registered() -> bool:
    return _ATTENTION_REGISTERED


@dataclass(frozen=True)
class _QuantizedLayerView:
    """Handle returned by compressed cache layers during fused single-token decode."""

    layer: Any


class _SharedDecodeWorkspace:
    """Per-(device, head_dim) reusable Split-K workspace (zero per-step allocations)."""

    def __init__(self) -> None:
        self._by_device: dict[tuple[str, int], tuple[Any, Any, Any, Any]] = {}

    def get(
        self, batch: int, h_q: int, num_splits: int, head_dim: int, device: Any
    ) -> tuple[Any, Any, Any, Any]:
        import torch

        key = (str(device), int(head_dim))
        entry = self._by_device.get(key)
        if (
            entry is None
            or entry[0].shape[0] < batch
            or entry[0].shape[1] < h_q
            or entry[0].shape[2] < num_splits
        ):
            alloc_b = max(entry[0].shape[0] if entry is not None else 0, batch)
            alloc_hq = max(entry[0].shape[1] if entry is not None else 0, h_q)
            max_splits = max(64, entry[0].shape[2] if entry is not None else 0, num_splits)
            entry = (
                torch.empty(
                    (alloc_b, alloc_hq, max_splits, head_dim), dtype=torch.float32, device=device
                ),
                torch.empty((alloc_b, alloc_hq, max_splits), dtype=torch.float32, device=device),
                torch.empty((alloc_b, alloc_hq, head_dim), dtype=torch.float32, device=device),
                torch.empty((alloc_b, alloc_hq), dtype=torch.float32, device=device),
            )
            self._by_device[key] = entry
        po, pl, oq, lq = entry
        return (
            po[:batch, :h_q, :num_splits, :],
            pl[:batch, :h_q, :num_splits],
            oq[:batch, :h_q, :],
            lq[:batch, :h_q],
        )


def _run_splitk_quant_pass(
    kernels: dict[str, Any],
    q_raw: Any,
    layer: Any,
    scaling: float,
    *,
    b: int,
    h_q: int,
    d: int,
    g: int,
    m_pad: int,
    use_fp16_dot: bool,
) -> tuple[Any, Any] | None:
    import torch

    q_bias = s_v_exp = mu_v_exp = None
    if layer.use_whiten:
        mu_k_exp, s_k_exp, mu_v_exp, s_v_exp = layer.get_expanded_whiten(g)
        q_f32 = q_raw.float()
        q_bias = (q_f32 * mu_k_exp).sum(dim=-1) * scaling
        q_scaled = q_f32 * s_k_exp
        q_for_quant = torch.matmul(q_scaled, layer.r_mat) if layer.effective_rht else q_scaled
    elif layer.effective_rht:
        q_for_quant = torch.matmul(q_raw.float(), layer.r_mat)
    else:
        q_for_quant = q_raw

    q_for_quant = q_for_quant.contiguous()
    if use_fp16_dot and not (float(q_for_quant.abs().max().item()) <= _FP16_DOT_Q_MAX_ABS):
        return None

    h_kv = layer.num_kv_heads
    l_q = layer.quant_len
    num_splits = max(1, min(max(1, min(64, 256 // max(1, b * h_kv))), (l_q + 255) // 256))
    partial_o, partial_lse, o_quant, lse_quant = layer.workspace.get(
        b, h_q, num_splits, d, q_raw.device
    )
    block_n = 64 if d <= 128 else (32 if d == 256 else 16)
    n_stages = 2 if d <= 128 else 1

    common_args = (
        q_for_quant,
        layer.k_packed,
        layer.k_scale,
        layer.v_packed,
        layer.v_scale,
        partial_o,
        partial_lse,
        l_q,
        scaling,
        num_splits,
        h_kv,
        q_for_quant.stride(0),
        q_for_quant.stride(1),
        layer.k_packed.stride(0),
        layer.k_packed.stride(1),
        layer.k_packed.stride(2),
        layer.k_scale.stride(0),
        layer.k_scale.stride(1),
        layer.v_packed.stride(0),
        layer.v_packed.stride(1),
        layer.v_packed.stride(2),
        layer.v_scale.stride(0),
        layer.v_scale.stride(1),
        partial_o.stride(0),
        partial_o.stride(1),
        partial_o.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
    )
    if layer.bits == 4:
        kernels["int4"][(b * h_kv, num_splits)](
            *common_args,
            G=g,
            M_PAD=m_pad,
            HALF_DIM=d // 2,
            BLOCK_N=block_n,
            USE_FP16_DOT=use_fp16_dot,
            num_warps=4,
            num_stages=n_stages,
        )
    else:
        kernels["int3"][(b * h_kv, num_splits)](
            *common_args,
            G=g,
            M_PAD=m_pad,
            HEAD_DIM=d,
            BYTES_PER_PLANE=d // 8,
            BLOCK_N=block_n,
            USE_FP16_DOT=use_fp16_dot,
            num_warps=4,
            num_stages=n_stages,
        )

    kernels["reduce"][(b * h_q,)](
        partial_o,
        partial_lse,
        o_quant,
        lse_quant,
        num_splits,
        h_q,
        partial_o.stride(0),
        partial_o.stride(1),
        partial_o.stride(2),
        partial_lse.stride(0),
        partial_lse.stride(1),
        o_quant.stride(0),
        o_quant.stride(1),
        lse_quant.stride(0),
        HEAD_DIM=d,
        MAX_SPLITS_PAD=_next_power_of_two(num_splits),
        num_warps=4,
    )
    o_unrot = torch.matmul(o_quant, layer.r_mat_t) if layer.effective_rht else o_quant
    if layer.use_whiten:
        lse_quant = torch.where(torch.isfinite(lse_quant), lse_quant + q_bias, lse_quant)
        o_unrot = o_unrot * s_v_exp + mu_v_exp
    return o_unrot.contiguous(), lse_quant.contiguous()


def _fused_quantized_decode_attention(query_states: Any, layer: Any, scaling: float) -> Any | None:
    """Run fused Triton Split-K decode + exact sink/recent merge, or return None to fall back."""
    import torch

    kernels = _get_triton_kernels()
    if kernels is None:
        return None
    b, h_q, q_len, d = query_states.shape
    if q_len != 1 or layer.num_kv_heads <= 0 or h_q % layer.num_kv_heads != 0:
        return None
    g = h_q // layer.num_kv_heads
    m_pad = max(16, _next_power_of_two(g))
    if m_pad * d > 16384:
        return None

    with torch.cuda.device(query_states.device):
        q_raw = query_states[:, :, 0, :].contiguous()
        if layer.quant_len > 0:
            quant_out = _run_splitk_quant_pass(
                kernels,
                q_raw,
                layer,
                scaling,
                b=b,
                h_q=h_q,
                d=d,
                g=g,
                m_pad=m_pad,
                use_fp16_dot=_use_fp16_dot(query_states.device),
            )
            if quant_out is None:
                return None
            o_quant_unrot, lse_quant = quant_out
        else:
            _, _, o_quant_unrot, lse_quant = layer.workspace.get(b, h_q, 1, d, query_states.device)
            o_quant_unrot.zero_()
            lse_quant.fill_(-float("inf"))

        out_dtype = query_states.dtype
        layer_dt = getattr(layer, "dtype", None)
        if (
            layer_dt is not None
            and query_states.is_floating_point()
            and layer_dt.is_floating_point
            and layer_dt.itemsize < query_states.dtype.itemsize
        ):
            out_dtype = layer_dt
        out = torch.empty((b, 1, h_q, d), dtype=out_dtype, device=query_states.device)
        kernels["merge"][(b * h_q,)](
            q_raw,
            layer.exact_k,
            layer.exact_v,
            o_quant_unrot,
            lse_quant,
            out,
            layer.exact_len,
            scaling,
            h_q,
            g,
            q_raw.stride(0),
            q_raw.stride(1),
            layer.exact_k.stride(0),
            layer.exact_k.stride(1),
            layer.exact_k.stride(2),
            layer.exact_v.stride(0),
            layer.exact_v.stride(1),
            layer.exact_v.stride(2),
            o_quant_unrot.stride(0),
            o_quant_unrot.stride(1),
            lse_quant.stride(0),
            out.stride(0),
            out.stride(2),
            HEAD_DIM=d,
            BLOCK_SR=32 if d >= 512 else 64,
            num_warps=4,
        )
        return out


def _softcap_value(module: Any, kwargs: dict[str, Any]) -> float | None:
    for cand in (
        kwargs.get("softcap"),
        getattr(module, "softcap", None),
        getattr(module, "attn_logit_softcapping", None),
    ):
        if isinstance(cand, (int, float)) and not isinstance(cand, bool) and float(cand) > 0.0:
            return float(cand)
    return None


def _wants_output_attentions(module: Any, kwargs: dict[str, Any]) -> bool:
    if kwargs.get("output_attentions", False) or bool(
        getattr(getattr(module, "config", None), "output_attentions", False)
    ):
        return True
    if "transformers" not in sys.modules:
        return False
    try:
        from transformers.utils.output_capturing import _active_collector
    except ImportError:
        return False
    collected = _active_collector.get()
    return isinstance(collected, dict) and any("attentions" in k for k in collected)


def _needs_eager_fallback(module: Any, kwargs: dict[str, Any]) -> bool:
    return (
        _wants_output_attentions(module, kwargs)
        or kwargs.get("s_aux") is not None
        or _softcap_value(module, kwargs) is not None
        or kwargs.get("position_bias") is not None
    )


def _has_unsupported_attention_modifier(module: Any, layer: Any, kwargs: dict[str, Any]) -> bool:
    if _needs_eager_fallback(module, kwargs):
        return True
    sw = kwargs.get("sliding_window")
    if sw is None:
        sw = getattr(module, "sliding_window", None)
    return isinstance(sw, int) and sw > 0 and layer.total_seen > sw


def _common_attention_dtype(query: Any, value: Any) -> Any:
    if (
        query.is_floating_point()
        and value.is_floating_point()
        and query.element_size() < value.element_size()
    ):
        return query.dtype
    return value.dtype


def _eager_attention_fallback(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    *,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Exact FP32 eager attention supporting softcap, position_bias, s_aux, and output_attentions."""
    import torch
    import torch.nn.functional as F

    key = key.to(query.device) if key.device != query.device else key
    value = value.to(query.device) if value.device != query.device else value
    b, h_q, q_len, d = query.shape
    h_kv = int(key.shape[1])
    kv_len = int(key.shape[2])
    if h_kv > 0 and h_q != h_kv and h_q % h_kv == 0:
        n_rep = h_q // h_kv
        key_states = (
            key[:, :, None, :, :]
            .expand(b, h_kv, n_rep, kv_len, key.shape[3])
            .reshape(b, h_q, kv_len, key.shape[3])
        )
        value_states = (
            value[:, :, None, :, :]
            .expand(b, h_kv, n_rep, value.shape[2], value.shape[3])
            .reshape(b, h_q, value.shape[2], value.shape[3])
        )
    else:
        key_states = key
        value_states = value

    scale = float(scaling) if scaling is not None else (d**-0.5)
    attn_weights = torch.matmul(query.float(), key_states.float().transpose(-2, -1)) * scale
    softcap = _softcap_value(module, kwargs)
    if softcap is not None:
        attn_weights = torch.tanh(attn_weights / softcap) * softcap
    pos_bias = kwargs.get("position_bias")
    if pos_bias is not None:
        pb = pos_bias.to(device=attn_weights.device, dtype=torch.float32)
        attn_weights = attn_weights + (pb[..., :kv_len] if pb.shape[-1] > kv_len else pb)

    eff_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    if attention_mask is not None:
        mask = attention_mask.to(device=attn_weights.device)
        mask = mask[..., :kv_len] if mask.shape[-1] > kv_len else mask
        attn_weights = (
            attn_weights.masked_fill(~mask, -float("inf"))
            if mask.dtype == torch.bool
            else (attn_weights + mask.float())
        )
    elif eff_causal and q_len > 1:
        q_pos = torch.arange(q_len, device=attn_weights.device)[:, None] + max(0, kv_len - q_len)
        k_pos = torch.arange(kv_len, device=attn_weights.device)[None, :]
        attn_weights = attn_weights.masked_fill(
            ~(k_pos <= q_pos).view(1, 1, q_len, kv_len), -float("inf")
        )

    s_aux = kwargs.get("s_aux")
    if s_aux is not None:
        sinks = s_aux.to(device=attn_weights.device, dtype=torch.float32)
        if sinks.ndim == 1:
            sinks = sinks.reshape(1, -1, 1, 1).expand(b, -1, q_len, 1)
        elif sinks.ndim == 2:
            sinks = sinks.reshape(1, -1, 1, sinks.shape[-1]).expand(b, -1, q_len, -1)
        combined = torch.cat([attn_weights, sinks], dim=-1)
        probs = F.softmax(
            combined - combined.max(dim=-1, keepdim=True).values, dim=-1, dtype=torch.float32
        )[..., :kv_len]
    else:
        probs = torch.nan_to_num(F.softmax(attn_weights, dim=-1, dtype=torch.float32), nan=0.0)

    if dropout > 0.0 and getattr(module, "training", False):
        probs = F.dropout(probs, p=dropout, training=True)
    out_dtype = _common_attention_dtype(query, value_states)
    attn_output = (
        torch.matmul(probs, value_states.float()).to(out_dtype).transpose(1, 2).contiguous()
    )
    return attn_output, (probs.to(out_dtype) if _wants_output_attentions(module, kwargs) else None)


def _compressed_kv_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Registered ``ALL_ATTENTION_FUNCTIONS`` handler for fused compressed KV decode."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if isinstance(key, _QuantizedLayerView):
        layer = key.layer
        can_fuse = (
            query.device.type == "cuda"
            and layer.device == query.device
            and query.ndim == 4
            and query.shape[2] == 1
            and query.shape[0] == layer.batch_size
            and query.shape[-1] == layer.head_dim
            and attention_mask is None
            and dropout == 0.0
            and layer.num_kv_heads > 0
            and query.shape[1] % layer.num_kv_heads == 0
            and layer.can_use_fused_triton()
            and not _has_unsupported_attention_modifier(module, layer, kwargs)
        )
        if can_fuse:
            scale = scaling if scaling is not None else (query.shape[-1] ** -0.5)
            out = _fused_quantized_decode_attention(query, layer, float(scale))
            if out is not None:
                if layer.stats_counter is not None:
                    layer.stats_counter["fused_decode_calls"] += 1
                return out, None
        k_full, v_full = layer.dequantize_full_kv()
        key = k_full.to(query.device) if k_full.device != query.device else k_full
        value = v_full.to(query.device) if v_full.device != query.device else v_full
        if layer.stats_counter is not None:
            layer.stats_counter["deq_sdpa_calls"] += 1

    if _needs_eager_fallback(module, kwargs):
        return _eager_attention_fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )
    if query.dtype != value.dtype or key.dtype != value.dtype:
        common = _common_attention_dtype(query, value)
        query = query.to(common) if query.dtype != common else query
        key = key.to(common) if key.dtype != common else key
        value = value.to(common) if value.dtype != common else value
    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


def register_compressed_kv_attention() -> str:
    """Idempotently register the compressed KV attention backend with ``transformers``."""
    global _ATTENTION_REGISTERED
    if _ATTENTION_REGISTERED:
        return ATTN_IMPL_NAME
    with _ATTN_LOCK:
        if _ATTENTION_REGISTERED:
            return ATTN_IMPL_NAME
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register(ATTN_IMPL_NAME, _compressed_kv_attention_forward)
        ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_IMPL_NAME, sdpa_mask)
        _ATTENTION_REGISTERED = True
    return ATTN_IMPL_NAME
