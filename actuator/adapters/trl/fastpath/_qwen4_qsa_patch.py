"""Qwen4 QSA chunked indexer (3D bmm) and structural duck-typing attention patcher."""

from __future__ import annotations

import math
import sys
from typing import Any, Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES: int = 256 * 1024 * 1024
_ATTN_STATE_ATTR = "_actuator_qwen4_qsa_attn_state"
_INDEXER_STATE_ATTR = "_actuator_qwen4_qsa_indexer_state"


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _default_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    if cos is None or sin is None:
        raise ValueError("cos and sin position embeddings must be provided")
    cos_u = cos.to(dtype=q.dtype).unsqueeze(unsqueeze_dim)
    sin_u = sin.to(dtype=q.dtype).unsqueeze(unsqueeze_dim)
    rotary_dim = cos_u.shape[-1]

    q_rope = q[..., :rotary_dim]
    q_nope = q[..., rotary_dim:]
    q_rotated = torch.cat(((q_rope * cos_u) + (_rotate_half(q_rope) * sin_u), q_nope), dim=-1)
    if k is None:
        return q_rotated

    cos_k = cos_u if k.dtype == q.dtype else cos.to(dtype=k.dtype).unsqueeze(unsqueeze_dim)
    sin_k = sin_u if k.dtype == q.dtype else sin.to(dtype=k.dtype).unsqueeze(unsqueeze_dim)
    k_rope = k[..., :rotary_dim]
    k_nope = k[..., rotary_dim:]
    k_rotated = torch.cat(((k_rope * cos_k) + (_rotate_half(k_rope) * sin_k), k_nope), dim=-1)
    return q_rotated, k_rotated


def _resolve_rope_fn(module: nn.Module) -> Any:
    mod = sys.modules.get(type(module).__module__)
    fn = getattr(mod, "apply_rotary_pos_emb", None) if mod is not None else None
    return fn if callable(fn) else _default_apply_rotary_pos_emb


def _prepare_compression_groups(
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Group valid tokens into non-overlapping pools of ``group_size`` (cache=None path)."""
    batch_size, seq_length, dim = states.shape
    candidate_length = attention_mask.shape[-1] - 1 if attention_mask.ndim == 1 else seq_length
    num_candidates = (candidate_length + group_size - 1) // group_size

    counts = torch.atleast_2d(attention_mask[..., -(seq_length + 1) :])
    past_groups = counts[:, :1] // group_size
    window = states.new_zeros(batch_size, (num_candidates + 1) * group_size, dim)
    slots = (counts[:, 1:] - 1 - past_groups * group_size).clamp_min(0).long()
    valid = counts.diff(dim=1) > 0

    window.scatter_add_(
        1,
        slots[..., None].expand_as(states),
        states.masked_fill(~valid[..., None], 0),
    )
    return window.unflatten(1, (-1, group_size))[:, :-1]


class _QSAIndexPlan(NamedTuple):
    """Query-independent QSA indexer state shared across query chunks (first 6 fields are tensors)."""

    q: torch.Tensor
    first_group: torch.Tensor
    complete_groups: torch.Tensor
    query_counts: torch.Tensor
    k_t_fp32: torch.Tensor
    attn_mask_2d: torch.Tensor
    group_size: int
    token_budget: int
    topk_k: int
    scale_denom: float


_PLAN_TENSOR_FIELDS = 6


def _build_qsa_index_plan(
    indexer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
) -> _QSAIndexPlan:
    """Precompute indexer state shared across query chunks (call under ``torch.no_grad``)."""
    index_n_heads = int(indexer.index_n_heads)
    index_kv_heads = int(indexer.index_kv_heads)
    index_head_dim = int(indexer.index_head_dim)
    token_budget = int(indexer.token_budget)
    group_size = int(indexer.compress_ratio)
    if index_kv_heads != 1:
        raise ValueError(f"QSA indexer requires index_kv_heads == 1, got {index_kv_heads}")
    if group_size < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {group_size}")
    if token_budget < 0:
        raise ValueError(f"token_budget must be >= 0, got {token_budget}")

    batch_size, seq_length, _ = hidden_states.shape
    device = hidden_states.device
    if attention_mask is None:
        attention_mask = (
            torch.arange(seq_length + 1, device=device, dtype=torch.long)
            .unsqueeze(0)
            .expand(batch_size, -1)
            .contiguous()
        )

    attn_mask_2d = torch.atleast_2d(attention_mask)
    if attn_mask_2d.shape[0] == 1 and batch_size > 1:
        attn_mask_2d = attn_mask_2d.expand(batch_size, -1)
    if attn_mask_2d.shape[0] != batch_size:
        raise ValueError(
            (
                f"attention_mask batch size {attn_mask_2d.shape[0]} does not match "
                f"hidden_states batch size {batch_size}"
            )
        )
    if attn_mask_2d.shape[1] < seq_length + 1:
        raise ValueError(
            (
                f"cumulative QSA attention_mask length {attn_mask_2d.shape[1]} must be >= "
                f"seq_length + 1 ({seq_length + 1})"
            )
        )
    attn_mask_2d = attn_mask_2d.contiguous()

    rope_fn = _resolve_rope_fn(indexer)
    hidden_shape = (batch_size, seq_length, -1, index_head_dim)
    cos, sin = position_embeddings
    qk = indexer.index_qk_proj(hidden_states)
    q, k = torch.split(
        qk, [index_n_heads * index_head_dim, index_kv_heads * index_head_dim], dim=-1
    )
    del qk

    q = rope_fn(indexer.q_layernorm(q.reshape(*hidden_shape)), cos=cos, sin=sin, unsqueeze_dim=2)
    k = k.reshape(*hidden_shape).squeeze(2)

    rope_dim = cos.shape[-1]
    states = torch.cat((k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1)
    groups = _prepare_compression_groups(states, attention_mask, group_size=group_size)
    del states

    keys, cos_groups, sin_groups = groups.split([index_head_dim, rope_dim, rope_dim], dim=-1)
    k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k_comp = rope_fn(
        k_comp.unsqueeze(2), cos=cos_groups[:, :, 0], sin=sin_groups[:, :, 0], unsqueeze_dim=2
    ).squeeze(2)
    del groups, keys, cos_groups, sin_groups, k

    k_t_fp32 = k_comp.transpose(-1, -2).float()
    num_groups = int(k_comp.shape[1])
    del k_comp

    counts = attn_mask_2d[:, -(seq_length + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]

    return _QSAIndexPlan(
        q=q,
        first_group=sequence_starts // group_size,
        complete_groups=query_counts // group_size,
        query_counts=query_counts,
        k_t_fp32=k_t_fp32,
        attn_mask_2d=attn_mask_2d,
        group_size=group_size,
        token_budget=token_budget,
        topk_k=min(token_budget // group_size, num_groups),
        scale_denom=math.sqrt(index_head_dim),
    )


def _qsa_index_rows(plan: _QSAIndexPlan, start: int, end: int) -> torch.Tensor:
    """Compute exact ``int32`` index rows ``[B, end - start, K]`` under FP32 no-grad."""
    with torch.no_grad(), torch.autocast(device_type=plan.q.device.type, enabled=False):
        return _qsa_index_rows_fp32(plan, start, end)


def _qsa_index_rows_fp32(plan: _QSAIndexPlan, start: int, end: int) -> torch.Tensor:
    group_size = plan.group_size
    token_budget = plan.token_budget
    batch_size = plan.q.shape[0]
    device = plan.q.device
    candidates = torch.arange(plan.k_t_fp32.shape[-1], device=device)
    offsets = torch.arange(group_size, device=device)

    q_slice = plan.q[:, start:end, :, :].float()
    chunk_len = end - start
    n_heads = int(q_slice.shape[2])
    head_dim = int(q_slice.shape[3])
    num_groups = int(plan.k_t_fp32.shape[-1])
    # 3D bmm [B, C*H, D] @ [B, D, N] avoids broadcast-expanding keys across chunk C.
    q_2d = q_slice.reshape(batch_size, chunk_len * n_heads, head_dim)
    k_t = plan.k_t_fp32.squeeze(1) if plan.k_t_fp32.ndim == 4 else plan.k_t_fp32
    scores_chunk = torch.bmm(q_2d, k_t).view(batch_size, chunk_len, n_heads, num_groups)
    scores_chunk.relu_()
    scores_chunk = scores_chunk.sum(dim=-2) / plan.scale_denom

    fg = plan.first_group[:, start:end, :]
    cg = plan.complete_groups[:, start:end, :]
    qc = plan.query_counts[:, start:end, :]
    scores_chunk = scores_chunk.masked_fill((candidates < fg) | (candidates >= cg), float("-inf"))

    if plan.topk_k > 0:
        top_scores, selected_groups = scores_chunk.topk(plan.topk_k, dim=-1)
        selected_groups = selected_groups.masked_fill(top_scores == float("-inf"), -1)
        indices = (selected_groups[..., None] * group_size + offsets).flatten(-2).clamp_min(-1)
    else:
        indices = scores_chunk.new_empty((batch_size, chunk_len, 0), dtype=torch.long)

    if indices.shape[-1] < token_budget:
        indices = F.pad(indices, (0, token_budget - indices.shape[-1]), value=-1)

    if group_size > 1:
        tail_ranks = cg * group_size + offsets[:-1]
        indices = torch.cat((indices, tail_ranks.masked_fill(tail_ranks >= qc, -1)), dim=-1)

    mask_offset = plan.attn_mask_2d[:, :1, None].to(torch.int32)
    mapped = (
        torch.searchsorted(
            plan.attn_mask_2d, indices.flatten(1), right=True, out_int32=True
        ).reshape_as(indices)
        - 1
        + mask_offset
    )
    return mapped.masked_fill(indices < 0, -1)


def chunked_qsa_indexer_forward(
    indexer: nn.Module,
    hidden_states: torch.Tensor,
    position_embeddings: tuple[torch.Tensor, torch.Tensor],
    attention_mask: torch.Tensor | None,
    cache: Any = None,
    *,
    q_chunk: int = 1024,
    original_forward: Any = None,
    **kwargs: Any,
) -> torch.Tensor:
    """Memory-bounded exact replacement for ``Qwen4MoeTextQSAIndexer.forward``."""
    if isinstance(q_chunk, bool) or not isinstance(q_chunk, int) or q_chunk < 1:
        raise ValueError(f"q_chunk must be a positive int, got {q_chunk!r}")

    if cache is None and kwargs.get("past_key_values") is not None:
        cache = kwargs["past_key_values"]

    if cache is not None:
        if original_forward is not None:
            forwarded = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            return original_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **forwarded,
            )
        raise ValueError(
            "chunked_qsa_indexer_forward requires cache=None unless original_forward is provided"
        )

    index_kv_heads = int(indexer.index_kv_heads)
    token_budget = int(indexer.token_budget)
    group_size = int(indexer.compress_ratio)
    if index_kv_heads != 1:
        if original_forward is not None:
            forwarded = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            return original_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
                **forwarded,
            )
        raise ValueError(f"QSA indexer requires index_kv_heads == 1, got {index_kv_heads}")
    if group_size < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {group_size}")
    if token_budget < 0:
        raise ValueError(f"token_budget must be >= 0, got {token_budget}")

    with torch.no_grad():
        batch_size, seq_length, _ = hidden_states.shape
        device = hidden_states.device
        out_width = token_budget + (group_size - 1)
        if batch_size == 0 or seq_length == 0:
            return torch.empty(
                (batch_size, seq_length, out_width), dtype=torch.int32, device=device
            )
        plan = _build_qsa_index_plan(indexer, hidden_states, position_embeddings, attention_mask)
        out_indices = torch.empty(
            (batch_size, seq_length, out_width), dtype=torch.int32, device=device
        )
        for start in range(0, seq_length, q_chunk):
            end = min(seq_length, start + q_chunk)
            out_indices[:, start:end, :] = _qsa_index_rows(plan, start, end)
        return out_indices


def _linear_dims(module: Any) -> tuple[int | None, int | None]:
    target = getattr(module, "base_layer", module)
    in_f = getattr(target, "in_features", None)
    out_f = getattr(target, "out_features", None)
    return (
        int(in_f) if isinstance(in_f, int) else None,
        int(out_f) if isinstance(out_f, int) else None,
    )


def _is_qsa_indexer(module: Any) -> bool:
    if not isinstance(module, nn.Module):
        return False
    for attr in ("index_qk_proj", "q_layernorm", "k_layernorm"):
        if not callable(getattr(module, attr, None)):
            return False
    for attr in (
        "token_budget",
        "compress_ratio",
        "index_n_heads",
        "index_kv_heads",
        "index_head_dim",
    ):
        val = getattr(module, attr, None)
        if isinstance(val, bool) or not isinstance(val, int):
            return False
    return int(module.compress_ratio) >= 1 and int(module.index_kv_heads) == 1


def _is_qsa_attention_module(module: Any) -> bool:
    if not isinstance(module, nn.Module) or not _is_qsa_indexer(getattr(module, "indexer", None)):
        return False
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
        if not callable(getattr(module, attr, None)):
            return False
    head_dim = getattr(module, "head_dim", None)
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim < 1:
        return False
    _, q_out = _linear_dims(module.q_proj)
    o_in, _ = _linear_dims(module.o_proj)
    return not (q_out is not None and o_in is not None and q_out != 2 * o_in)


def discover_qsa_attention_modules(model: nn.Module) -> list[nn.Module]:
    """Structurally discover all Qwen4-style QSA attention modules in ``model``."""
    found: list[nn.Module] = []
    seen: set[int] = set()
    for mod in model.modules():
        if id(mod) not in seen and _is_qsa_attention_module(mod):
            seen.add(id(mod))
            found.append(mod)
    return found


def _save_orig_forward(mod: nn.Module, state_attr: str) -> dict[str, Any]:
    existing = mod.__dict__.get(state_attr)
    if isinstance(existing, dict):
        return existing
    state = {
        "had_instance": "forward" in mod.__dict__,
        "orig_instance": mod.__dict__.get("forward"),
        "orig_bound": mod.forward,
    }
    setattr(mod, state_attr, state)
    return state


def _restore_orig_forward(mod: nn.Module, state_attr: str) -> bool:
    state = mod.__dict__.pop(state_attr, None)
    if not isinstance(state, dict):
        return False
    if state["had_instance"]:
        mod.forward = state["orig_instance"]
    else:
        mod.__dict__.pop("forward", None)
    return True


def _make_patched_indexer_forward(indexer: nn.Module, orig_bound: Any, *, q_chunk: int) -> Any:
    def _patched_indexer_forward(
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> torch.Tensor:
        return chunked_qsa_indexer_forward(
            indexer,
            hidden_states=hidden_states,
            position_embeddings=position_embeddings,
            attention_mask=attention_mask,
            cache=cache,
            q_chunk=q_chunk,
            original_forward=orig_bound,
            **kwargs,
        )

    return _patched_indexer_forward


def _resolve_attn_q_chunk(
    setting: int | Literal["auto"] | None,
    *,
    batch_size: int,
    seq_len: int,
    index_width: int,
    default_q_chunk: int,
    max_table_bytes: int,
    triton_usable: bool,
) -> int | None:
    if batch_size <= 0 or seq_len <= 0 or index_width <= 0 or setting is None:
        return None
    if setting == "auto":
        table_bytes = batch_size * seq_len * index_width * 4
        return int(default_q_chunk) if (triton_usable and table_bytes > max_table_bytes) else None
    return int(setting)


def _make_patched_attention_forward(
    attn: nn.Module,
    orig_bound_forward: Any,
    *,
    attn_state: dict[str, Any],
) -> Any:
    rope_fn = _resolve_rope_fn(attn)

    def _patched_attention_forward(
        hidden_states: torch.Tensor,
        position_embeddings: tuple[torch.Tensor, torch.Tensor],
        attention_mask: torch.Tensor | None = None,
        cache: Any = None,
        **kwargs: Any,
    ) -> tuple[torch.Tensor, torch.Tensor | None]:
        from actuator.adapters.trl.fastpath.qwen4_qsa import (
            _chunked_qsa_sparse_attention,
            _qsa_triton_usable,
            qsa_sparse_attention,
        )

        active_cache = cache if cache is not None else kwargs.get("past_key_values")
        output_attentions = bool(
            kwargs.get("output_attentions", False)
            or getattr(getattr(attn, "config", None), "output_attentions", False)
        )
        dropout_p = float(getattr(attn, "attention_dropout", 0.0)) if attn.training else 0.0

        if (
            active_cache is not None
            or output_attentions
            or dropout_p > 0.0
            or hidden_states.ndim != 3
        ):
            forwarded = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            if active_cache is not None:
                forwarded["cache"] = active_cache
            return orig_bound_forward(
                hidden_states, position_embeddings, attention_mask=attention_mask, **forwarded
            )

        input_shape = hidden_states.shape[:-1]
        head_dim = int(attn.head_dim)
        hidden_shape = (*input_shape, -1, head_dim)

        query_states, gate = torch.chunk(
            attn.q_proj(hidden_states).view(*input_shape, -1, head_dim * 2), 2, dim=-1
        )
        gate = gate.reshape(*input_shape, -1)
        query_states = attn.q_norm(query_states.view(hidden_shape)).transpose(1, 2)
        key_states = attn.k_norm(attn.k_proj(hidden_states).view(hidden_shape)).transpose(1, 2)
        value_states = attn.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)

        cos, sin = position_embeddings
        query_states, key_states = rope_fn(query_states, key_states, cos, sin)

        scaling = float(getattr(attn, "scaling", head_dim**-0.5))
        index_width = int(attn.indexer.token_budget) + int(attn.indexer.compress_ratio) - 1
        eff_attn_q_chunk = _resolve_attn_q_chunk(
            attn_state.get("attn_q_chunk"),
            batch_size=int(input_shape[0]),
            seq_len=int(input_shape[1]),
            index_width=index_width,
            default_q_chunk=int(attn_state.get("q_chunk", 1024)),
            max_table_bytes=int(
                attn_state.get("attn_q_chunk_max_table_bytes", DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES)
            ),
            triton_usable=_qsa_triton_usable(query_states, key_states),
        )

        if eff_attn_q_chunk is not None:
            with torch.no_grad():
                plan = _build_qsa_index_plan(
                    attn.indexer, hidden_states, position_embeddings, attention_mask
                )
            attn_output = _chunked_qsa_sparse_attention(
                query_states,
                key_states,
                value_states,
                plan,
                scaling=scaling,
                q_chunk=eff_attn_q_chunk,
            )
            del plan
        else:
            indexer_kwargs = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            topk_indices = attn.indexer(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
                **indexer_kwargs,
            )
            attn_output = qsa_sparse_attention(
                query_states, key_states, value_states, topk_indices, scaling=scaling, dropout_p=0.0
            )

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn.o_proj(attn_output * torch.sigmoid(gate))
        return attn_output, None

    return _patched_attention_forward


def patch_qwen4_qsa_fastpath(
    model: nn.Module,
    *,
    q_chunk: int = 1024,
    attn_q_chunk: int | Literal["auto"] | None = "auto",
    attn_q_chunk_max_table_bytes: int = DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES,
) -> dict[str, Any]:
    """Patch all discovered QSA attention + indexer modules in ``model`` in place."""
    if isinstance(q_chunk, bool) or not isinstance(q_chunk, int) or q_chunk < 1:
        raise ValueError(f"q_chunk must be a positive int, got {q_chunk!r}")
    if attn_q_chunk is not None and attn_q_chunk != "auto":
        if isinstance(attn_q_chunk, bool) or not isinstance(attn_q_chunk, int) or attn_q_chunk < 1:
            raise ValueError(
                f"attn_q_chunk must be 'auto', None, or a positive int, got {attn_q_chunk!r}"
            )
    if (
        isinstance(attn_q_chunk_max_table_bytes, bool)
        or not isinstance(attn_q_chunk_max_table_bytes, int)
        or attn_q_chunk_max_table_bytes < 1
    ):
        raise ValueError(
            "attn_q_chunk_max_table_bytes must be a positive int, "
            f"got {attn_q_chunk_max_table_bytes!r}"
        )

    modules = discover_qsa_attention_modules(model)
    if not modules:
        return {"active": False, "modules": 0, "why_not": "no QSA attention modules found on model"}

    for attn in modules:
        idx_state = _save_orig_forward(attn.indexer, _INDEXER_STATE_ATTR)
        attn.indexer.forward = _make_patched_indexer_forward(
            attn.indexer, idx_state["orig_bound"], q_chunk=q_chunk
        )
        attn_state = _save_orig_forward(attn, _ATTN_STATE_ATTR)
        attn_state["q_chunk"] = int(q_chunk)
        attn_state["attn_q_chunk"] = attn_q_chunk
        attn_state["attn_q_chunk_max_table_bytes"] = int(attn_q_chunk_max_table_bytes)
        attn.forward = _make_patched_attention_forward(
            attn, attn_state["orig_bound"], attn_state=attn_state
        )

    return {
        "active": True,
        "modules": len(modules),
        "why_not": None,
        "q_chunk": int(q_chunk),
        "attn_q_chunk": attn_q_chunk,
        "attn_q_chunk_max_table_bytes": int(attn_q_chunk_max_table_bytes),
    }


def unpatch_qwen4_qsa_fastpath(model: nn.Module) -> dict[str, Any]:
    """Restore original forward methods on all modules patched by :func:`patch_qwen4_qsa_fastpath`."""
    restored_attn = 0
    restored_indexer = 0
    for mod in model.modules():
        if _restore_orig_forward(mod, _ATTN_STATE_ATTR):
            restored_attn += 1
        if _restore_orig_forward(mod, _INDEXER_STATE_ATTR):
            restored_indexer += 1
    return {"restored": restored_attn, "restored_indexers": restored_indexer}
