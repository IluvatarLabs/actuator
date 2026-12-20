"""Exact, memory-bounded QSA fastpath for Qwen4-architecture attention.

Stock Hugging Face ``Qwen4MoeTextQSAIndexer`` + ``Qwen4MoeTextAttention`` materialize:

1. An ``[B, T, H_idx, T / group_size]`` FP32 indexer score tensor (17.2 GiB at ``T=65,536``);
2. A dense 4D ``[B, 1, T, T]`` boolean selection mask via ``build_attention_mask_from_topk``
   (4.3 GiB at ``T=65,536``), forcing SDPA out of FlashAttention into an ``O(T^2)`` fallback.

This module replaces both paths with mathematically identical, ``O(T * K)`` memory-bounded
equivalents:

- :func:`chunked_qsa_indexer_forward`: precomputes compressed keys and ``O(T)`` cumulative/packed
  mask bounds once, then scores and selects ``topk`` groups in bounded query chunks (``q_chunk``),
  producing bit-for-bit identical ``int32`` indices with ``-1`` sentinels.
- :func:`qsa_sparse_attention`: exact indexed sparse attention with a lazy-compiled GQA-tiled
  Triton CUDA forward + backward autograd kernel (loading each selected KV token once per KV head)
  and a chunked differentiable PyTorch fallback for CPU / non-CUDA / unsupported shapes.
- ``patch_qwen4_qsa_fastpath(..., attn_q_chunk=...)``: table-free chunked attention that rebuilds
  index rows ``attn_q_chunk`` queries at a time in forward and backward (auto-enabled by default
  when ``B * T * K * 4`` exceeds :data:`DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES`, with explicit int
  or ``None`` override), so the full ``[B, T, K]`` ``int32`` table (~30 GiB per layer near 1M) is
  never materialized or saved.
- :func:`patch_qwen4_qsa_fastpath` / :func:`unpatch_qwen4_qsa_fastpath`: structural duck-typing
  patcher (no model-name whitelists) compatible with PEFT LoRA wrappers and gradient checkpointing.

Triton is imported lazily on first CUDA invocation so CPU-only environments import cleanly.
"""

from __future__ import annotations

import math
import sys
from typing import Any, Literal, NamedTuple

import torch
import torch.nn as nn
import torch.nn.functional as F

__all__ = [
    "DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES",
    "chunked_qsa_indexer_forward",
    "discover_qsa_attention_modules",
    "patch_qwen4_qsa_fastpath",
    "qsa_sparse_attention",
    "unpatch_qwen4_qsa_fastpath",
]

DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES: int = 256 * 1024 * 1024
"""Default ``[B, T, K]`` ``int32`` table ceiling (256 MiB) above which ``attn_q_chunk='auto'``
switches to table-free chunked QSA attention on CUDA."""

_ATTN_STATE_ATTR = "_actuator_qwen4_qsa_attn_state"
_INDEXER_STATE_ATTR = "_actuator_qwen4_qsa_indexer_state"

_TRITON_KERNELS: tuple[Any, Any] | None = None
_TRITON_UNAVAILABLE: bool = False


# ---------------------------------------------------------------------------
# RoPE & Compression-Group Helpers (Exact Match to HF Qwen4 QSA)
# ---------------------------------------------------------------------------


def _rotate_half(x: torch.Tensor) -> torch.Tensor:
    """Rotate half the hidden dimensions of ``x`` for RoPE."""
    half = x.shape[-1] // 2
    return torch.cat((-x[..., half:], x[..., :half]), dim=-1)


def _default_apply_rotary_pos_emb(
    q: torch.Tensor,
    k: torch.Tensor | None = None,
    cos: torch.Tensor | None = None,
    sin: torch.Tensor | None = None,
    unsqueeze_dim: int = 1,
) -> torch.Tensor | tuple[torch.Tensor, torch.Tensor]:
    """Apply (possibly partial) rotary position embeddings to ``q`` and optional ``k``."""
    if cos is None or sin is None:
        raise ValueError("cos and sin position embeddings must be provided")
    cos_u = cos.to(dtype=q.dtype).unsqueeze(unsqueeze_dim)
    sin_u = sin.to(dtype=q.dtype).unsqueeze(unsqueeze_dim)
    rotary_dim = cos_u.shape[-1]

    q_rope, q_nope = q[..., :rotary_dim], q[..., rotary_dim:]
    q_rope = (q_rope * cos_u) + (_rotate_half(q_rope) * sin_u)
    q_rotated = torch.cat((q_rope, q_nope), dim=-1)

    if k is not None:
        cos_k = cos_u if k.dtype == q.dtype else cos.to(dtype=k.dtype).unsqueeze(unsqueeze_dim)
        sin_k = sin_u if k.dtype == q.dtype else sin.to(dtype=k.dtype).unsqueeze(unsqueeze_dim)
        k_rope, k_nope = k[..., :rotary_dim], k[..., rotary_dim:]
        k_rope = (k_rope * cos_k) + (_rotate_half(k_rope) * sin_k)
        k_rotated = torch.cat((k_rope, k_nope), dim=-1)
        return q_rotated, k_rotated
    return q_rotated


def _resolve_rope_fn(module: nn.Module) -> Any:
    """Use the module's own ``apply_rotary_pos_emb`` when defined, else the exact default."""
    mod = sys.modules.get(type(module).__module__)
    fn = getattr(mod, "apply_rotary_pos_emb", None) if mod is not None else None
    return fn if callable(fn) else _default_apply_rotary_pos_emb


def _prepare_compression_groups(
    states: torch.Tensor,
    attention_mask: torch.Tensor,
    group_size: int,
) -> torch.Tensor:
    """Group valid tokens into non-overlapping pools of ``group_size`` (cache=None path).

    Matches ``transformers.models.qwen4_moe.modeling_qwen4_moe.prepare_compression_groups``
    for normal, padded, and packed cumulative attention masks.
    """
    batch_size, seq_length, dim = states.shape

    # Packed 1D masks reserve extra capacity for alignment in their negative prefix.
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

    groups = window.unflatten(1, (-1, group_size))
    return groups[:, :-1]


# ---------------------------------------------------------------------------
# Component A: Chunked Exact QSA Indexer
# ---------------------------------------------------------------------------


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
    """Exact, memory-bounded replacement for ``Qwen4MoeTextQSAIndexer.forward``.

    Produces bit-for-bit identical ``int32`` ``topk_indices`` of shape
    ``[B, T, token_budget + compress_ratio - 1]`` with ``-1`` sentinels across normal,
    padded, and packed sequences while bounding peak score memory to
    ``[B, q_chunk, index_n_heads, num_groups]`` FP32.
    """
    if isinstance(q_chunk, bool) or not isinstance(q_chunk, int) or q_chunk < 1:
        raise ValueError(f"q_chunk must be a positive int, got {q_chunk!r}")

    if cache is None and kwargs.get("past_key_values") is not None:
        cache = kwargs["past_key_values"]

    if cache is not None:
        if original_forward is not None:
            forwarded_kwargs = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            return original_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=cache,
                **forwarded_kwargs,
            )
        raise ValueError(
            "chunked_qsa_indexer_forward requires cache=None unless original_forward is provided"
        )

    index_kv_heads = int(indexer.index_kv_heads)
    token_budget = int(indexer.token_budget)
    group_size = int(indexer.compress_ratio)

    if index_kv_heads != 1:
        if original_forward is not None:
            forwarded_kwargs = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            return original_forward(
                hidden_states=hidden_states,
                position_embeddings=position_embeddings,
                attention_mask=attention_mask,
                cache=None,
                **forwarded_kwargs,
            )
        raise ValueError(f"QSA indexer requires index_kv_heads == 1, got {index_kv_heads}")

    if group_size < 1:
        raise ValueError(f"compress_ratio must be >= 1, got {group_size}")
    if token_budget < 0:
        raise ValueError(f"token_budget must be >= 0, got {token_budget}")

    # Output is non-differentiable int32 indices; always avoid retaining autograd activations.
    with torch.no_grad():
        batch_size, seq_length, _ = hidden_states.shape
        device = hidden_states.device
        out_width = token_budget + (group_size - 1)

        if batch_size == 0 or seq_length == 0:
            return torch.empty((batch_size, seq_length, out_width), dtype=torch.int32, device=device)

        plan = _build_qsa_index_plan(indexer, hidden_states, position_embeddings, attention_mask)
        out_indices = torch.empty(
            (batch_size, seq_length, out_width), dtype=torch.int32, device=device
        )
        for start in range(0, seq_length, q_chunk):
            end = min(seq_length, start + q_chunk)
            out_indices[:, start:end, :] = _qsa_index_rows(plan, start, end)

        return out_indices


class _QSAIndexPlan(NamedTuple):
    """Query-independent QSA indexer state shared by every query chunk (``cache=None`` path).

    The first six fields are tensors (in this order, so ``plan[:6]`` / ``plan[6:]`` split tensors
    from scalars for ``save_for_backward``); none of them requires grad.
    """

    q: torch.Tensor  # [B, T, index_n_heads, index_head_dim] RoPE'd indexer queries
    first_group: torch.Tensor  # [B, T, 1] first selectable group of each query's sequence
    complete_groups: torch.Tensor  # [B, T, 1] complete groups visible to each query
    query_counts: torch.Tensor  # [B, T, 1] cumulative valid-token rank of each query
    k_t_fp32: torch.Tensor  # [B, index_head_dim, num_groups] FP32 compressed keys
    attn_mask_2d: torch.Tensor  # [B, L] cumulative-count attention mask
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
    """Compute the indexer state shared across query chunks once (call under ``torch.no_grad``).

    Requires a non-empty ``[B, T, hidden]`` input and an indexer with ``index_kv_heads == 1``.
    """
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
            f"attention_mask batch size {attn_mask_2d.shape[0]} does not match hidden_states batch size {batch_size}"
        )
    if attn_mask_2d.shape[1] < seq_length + 1:
        raise ValueError(
            f"cumulative QSA attention_mask length {attn_mask_2d.shape[1]} must be >= seq_length + 1 ({seq_length + 1})"
        )
    attn_mask_2d = attn_mask_2d.contiguous()

    rope_fn = _resolve_rope_fn(indexer)
    hidden_shape = (batch_size, seq_length, -1, index_head_dim)

    cos, sin = position_embeddings
    qk = indexer.index_qk_proj(hidden_states)
    q, k = torch.split(
        qk,
        [index_n_heads * index_head_dim, index_kv_heads * index_head_dim],
        dim=-1,
    )
    del qk

    q = indexer.q_layernorm(q.reshape(*hidden_shape))
    q = rope_fn(q, cos=cos, sin=sin, unsqueeze_dim=2)
    k = k.reshape(*hidden_shape).squeeze(2)

    rope_dim = cos.shape[-1]
    states = torch.cat(
        (k, cos.expand(batch_size, -1, -1), sin.expand(batch_size, -1, -1)), dim=-1
    )
    groups = _prepare_compression_groups(states, attention_mask, group_size=group_size)
    del states

    keys, cos_groups, sin_groups = groups.split([index_head_dim, rope_dim, rope_dim], dim=-1)
    k_comp = indexer.k_layernorm(keys.float().mean(dim=2).to(k.dtype))
    k_comp = rope_fn(
        k_comp.unsqueeze(2),
        cos=cos_groups[:, :, 0],
        sin=sin_groups[:, :, 0],
        unsqueeze_dim=2,
    ).squeeze(2)
    del groups, keys, cos_groups, sin_groups, k

    # [B, index_head_dim, num_groups] FP32 compressed keys reused across query chunks (3D for zero-broadcast bmm).
    k_t_fp32 = k_comp.transpose(-1, -2).float()
    num_groups = int(k_comp.shape[1])
    del k_comp

    # O(T) causal and packed-sequence group boundaries precomputed once across full T.
    counts = attn_mask_2d[:, -(seq_length + 1) :, None]
    increments = counts.diff(dim=1)
    query_counts = counts[:, 1:].masked_fill(increments == 0, 0)

    # A jump > 1 in cumulative counts marks a new packed sequence boundary.
    sequence_starts = torch.where(increments > 1, query_counts - 1, 0).cummax(dim=1)[0]
    first_group = sequence_starts // group_size
    complete_groups = query_counts // group_size

    return _QSAIndexPlan(
        q=q,
        first_group=first_group,
        complete_groups=complete_groups,
        query_counts=query_counts,
        k_t_fp32=k_t_fp32,
        attn_mask_2d=attn_mask_2d,
        group_size=group_size,
        token_budget=token_budget,
        topk_k=min(token_budget // group_size, num_groups),
        scale_denom=math.sqrt(index_head_dim),
    )


def _qsa_index_rows(plan: _QSAIndexPlan, start: int, end: int) -> torch.Tensor:
    """Exact ``int32`` index rows ``[B, end - start, token_budget + group_size - 1]`` for queries ``[start, end)``.

    Scores, masks, and selects identically to the unchunked indexer for those rows; returned KV
    indices are absolute positions over the full sequence. Scoring always runs under ``no_grad``
    in FP32 with autocast off so backward recomputation chooses the exact same top-k rows.
    """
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
    # Flatten [B, C, H, D] -> [B, C * H, D] and run 3D bmm against [B, D, N] so keys are never
    # broadcast-expanded across the chunk dimension C.
    q_2d = q_slice.reshape(batch_size, chunk_len * n_heads, head_dim)
    k_t = plan.k_t_fp32.squeeze(1) if plan.k_t_fp32.ndim == 4 else plan.k_t_fp32
    scores_chunk = torch.bmm(q_2d, k_t).view(batch_size, chunk_len, n_heads, num_groups)
    scores_chunk.relu_()
    scores_chunk = scores_chunk.sum(dim=-2) / plan.scale_denom

    fg = plan.first_group[:, start:end, :]
    cg = plan.complete_groups[:, start:end, :]
    qc = plan.query_counts[:, start:end, :]

    invalid = (candidates < fg) | (candidates >= cg)
    scores_chunk = scores_chunk.masked_fill(invalid, float("-inf"))

    if plan.topk_k > 0:
        top_scores, selected_groups = scores_chunk.topk(plan.topk_k, dim=-1)
        selected_groups = selected_groups.masked_fill(top_scores == float("-inf"), -1)
        indices = (
            (selected_groups[..., None] * group_size + offsets)
            .flatten(-2)
            .clamp_min(-1)
        )
    else:
        indices = scores_chunk.new_empty((batch_size, end - start, 0), dtype=torch.long)

    if indices.shape[-1] < token_budget:
        indices = F.pad(indices, (0, token_budget - indices.shape[-1]), value=-1)

    if group_size > 1:
        tail_ranks = cg * group_size + offsets[:-1]
        indices = torch.cat((indices, tail_ranks.masked_fill(tail_ranks >= qc, -1)), dim=-1)

    # 3D (B, 1, 1) per-row offset broadcasts cleanly across [B, C, K] for asymmetric B >= 2 batches.
    mask_offset = plan.attn_mask_2d[:, :1, None].to(torch.int32)
    mapped = (
        torch.searchsorted(
            plan.attn_mask_2d, indices.flatten(1), right=True, out_int32=True
        ).reshape_as(indices)
        - 1
        + mask_offset
    )
    return mapped.masked_fill(indices < 0, -1)


# ---------------------------------------------------------------------------
# Component B: Exact Indexed Sparse Attention (Triton CUDA + PyTorch Fallback)
# ---------------------------------------------------------------------------


def _next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else 1 << (n - 1).bit_length()


def _get_triton_kernels() -> tuple[Any, Any] | None:
    """Lazily compile Triton forward and backward kernels on first CUDA use."""
    global _TRITON_KERNELS, _TRITON_UNAVAILABLE
    if _TRITON_UNAVAILABLE:
        return None
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    try:
        import triton
        import triton.language as tl
    except ImportError:
        _TRITON_UNAVAILABLE = True
        return None

    @triton.jit(
        do_not_specialize=[
            "stride_q_b",
            "stride_q_h",
            "stride_q_t",
            "stride_k_b",
            "stride_k_h",
            "stride_k_t",
            "stride_v_b",
            "stride_v_h",
            "stride_v_t",
            "stride_idx_b",
            "stride_idx_t",
            "stride_o_b",
            "stride_o_h",
            "stride_o_t",
            "stride_l_b",
            "stride_l_h",
            "stride_l_t",
            "T_kv",
            "K_sel",
        ]
    )
    def _qsa_sparse_attn_fwd_kernel(
        Q,
        K,
        V,
        IDX,
        Out,
        L,
        sm_scale,
        stride_q_b,
        stride_q_h,
        stride_q_t,
        stride_q_d,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_k_d,
        stride_v_b,
        stride_v_h,
        stride_v_t,
        stride_v_d,
        stride_idx_b,
        stride_idx_t,
        stride_idx_k,
        stride_o_b,
        stride_o_h,
        stride_o_t,
        stride_o_d,
        stride_l_b,
        stride_l_h,
        stride_l_t,
        T_kv,
        K_sel,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_hkv = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_g = tl.arange(0, G_PAD).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM_PAD).to(tl.int64)
        g_mask = offs_g < G
        d_mask = offs_d < HEAD_DIM
        q_h_offs = pid_hkv * G + offs_g

        q_ptrs = (
            Q
            + pid_b * stride_q_b
            + q_h_offs[:, None] * stride_q_h
            + pid_t * stride_q_t
            + offs_d[None, :] * stride_q_d
        )
        q = tl.load(q_ptrs, mask=g_mask[:, None] & d_mask[None, :], other=0.0)

        m_i = tl.full([G_PAD], float("-inf"), dtype=tl.float32)
        l_i = tl.zeros([G_PAD], dtype=tl.float32)
        acc = tl.zeros([G_PAD, HEAD_DIM_PAD], dtype=tl.float32)

        idx_row_ptr = IDX + pid_b * stride_idx_b + pid_t * stride_idx_t
        k_base = K + pid_b * stride_k_b + pid_hkv * stride_k_h
        v_base = V + pid_b * stride_v_b + pid_hkv * stride_v_h

        for k_start in range(0, K_sel, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
            k_in_bounds = offs_k < K_sel
            raw_idx = tl.load(
                idx_row_ptr + offs_k * stride_idx_k, mask=k_in_bounds, other=-1
            ).to(tl.int64)
            valid = k_in_bounds & (raw_idx >= 0) & (raw_idx < T_kv)

            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                safe_idx = tl.where(valid, raw_idx, tl.zeros([], dtype=tl.int64))
                kv_mask = valid[:, None] & d_mask[None, :]

                k_ptrs = (
                    k_base
                    + safe_idx[:, None] * stride_k_t
                    + offs_d[None, :] * stride_k_d
                )
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * sm_scale
                qk = tl.where(valid[None, :], qk, float("-inf"))

                m_ij = tl.max(qk, axis=1)
                m_new = tl.maximum(m_i, m_ij)
                safe_m_new = tl.where(m_new > float("-inf"), m_new, 0.0)
                alpha = tl.exp(m_i - safe_m_new)
                p = tl.where(valid[None, :], tl.exp(qk - safe_m_new[:, None]), 0.0)

                l_i = l_i * alpha + tl.sum(p, axis=1)
                acc = acc * alpha[:, None]

                v_ptrs = (
                    v_base
                    + safe_idx[:, None] * stride_v_t
                    + offs_d[None, :] * stride_v_d
                )
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)
                acc += tl.dot(p.to(v.dtype), v, input_precision=DOT_PRECISION)
                m_i = m_new

        # All-masked row guard: zero output and finite 0.0 logsumexp (no NaN/Inf).
        has_valid = l_i > 0.0
        safe_l = tl.where(has_valid, l_i, 1.0)
        inv_l = tl.where(has_valid, 1.0 / safe_l, 0.0)
        out = (acc * inv_l[:, None]).to(Out.dtype.element_ty)
        lse = tl.where(has_valid, m_i + tl.log(safe_l), 0.0)

        o_ptrs = (
            Out
            + pid_b * stride_o_b
            + q_h_offs[:, None] * stride_o_h
            + pid_t * stride_o_t
            + offs_d[None, :] * stride_o_d
        )
        tl.store(o_ptrs, out, mask=g_mask[:, None] & d_mask[None, :])

        l_ptrs = (
            L
            + pid_b * stride_l_b
            + q_h_offs * stride_l_h
            + pid_t * stride_l_t
        )
        tl.store(l_ptrs, lse, mask=g_mask)

    @triton.jit(
        do_not_specialize=[
            "stride_q_b",
            "stride_q_h",
            "stride_q_t",
            "stride_k_b",
            "stride_k_h",
            "stride_k_t",
            "stride_v_b",
            "stride_v_h",
            "stride_v_t",
            "stride_o_b",
            "stride_o_h",
            "stride_o_t",
            "stride_l_b",
            "stride_l_h",
            "stride_l_t",
            "stride_do_b",
            "stride_do_h",
            "stride_do_t",
            "stride_idx_b",
            "stride_idx_t",
            "stride_dq_b",
            "stride_dq_h",
            "stride_dq_t",
            "stride_dk_b",
            "stride_dk_h",
            "stride_dk_t",
            "stride_dv_b",
            "stride_dv_h",
            "stride_dv_t",
            "T_kv",
            "K_sel",
        ]
    )
    def _qsa_sparse_attn_bwd_kernel(
        Q,
        K,
        V,
        Out,
        L,
        DO,
        IDX,
        DQ,
        DK,
        DV,
        sm_scale,
        stride_q_b,
        stride_q_h,
        stride_q_t,
        stride_q_d,
        stride_k_b,
        stride_k_h,
        stride_k_t,
        stride_k_d,
        stride_v_b,
        stride_v_h,
        stride_v_t,
        stride_v_d,
        stride_o_b,
        stride_o_h,
        stride_o_t,
        stride_o_d,
        stride_l_b,
        stride_l_h,
        stride_l_t,
        stride_do_b,
        stride_do_h,
        stride_do_t,
        stride_do_d,
        stride_idx_b,
        stride_idx_t,
        stride_idx_k,
        stride_dq_b,
        stride_dq_h,
        stride_dq_t,
        stride_dq_d,
        stride_dk_b,
        stride_dk_h,
        stride_dk_t,
        stride_dk_d,
        stride_dv_b,
        stride_dv_h,
        stride_dv_t,
        stride_dv_d,
        T_kv,
        K_sel,
        G: tl.constexpr,
        G_PAD: tl.constexpr,
        HEAD_DIM: tl.constexpr,
        HEAD_DIM_PAD: tl.constexpr,
        BLOCK_K: tl.constexpr,
        DOT_PRECISION: tl.constexpr,
        COMPUTE_DQ: tl.constexpr,
        COMPUTE_DK: tl.constexpr,
        COMPUTE_DV: tl.constexpr,
    ):
        pid_t = tl.program_id(0).to(tl.int64)
        pid_hkv = tl.program_id(1).to(tl.int64)
        pid_b = tl.program_id(2).to(tl.int64)

        offs_g = tl.arange(0, G_PAD).to(tl.int64)
        offs_d = tl.arange(0, HEAD_DIM_PAD).to(tl.int64)
        g_mask = offs_g < G
        d_mask = offs_d < HEAD_DIM
        q_h_offs = pid_hkv * G + offs_g
        gd_mask = g_mask[:, None] & d_mask[None, :]

        q_ptrs = (
            Q
            + pid_b * stride_q_b
            + q_h_offs[:, None] * stride_q_h
            + pid_t * stride_q_t
            + offs_d[None, :] * stride_q_d
        )
        o_ptrs = (
            Out
            + pid_b * stride_o_b
            + q_h_offs[:, None] * stride_o_h
            + pid_t * stride_o_t
            + offs_d[None, :] * stride_o_d
        )
        do_ptrs = (
            DO
            + pid_b * stride_do_b
            + q_h_offs[:, None] * stride_do_h
            + pid_t * stride_do_t
            + offs_d[None, :] * stride_do_d
        )
        l_ptrs = (
            L
            + pid_b * stride_l_b
            + q_h_offs * stride_l_h
            + pid_t * stride_l_t
        )

        q = tl.load(q_ptrs, mask=gd_mask, other=0.0)
        o = tl.load(o_ptrs, mask=gd_mask, other=0.0)
        do = tl.load(do_ptrs, mask=gd_mask, other=0.0)
        lse = tl.load(l_ptrs, mask=g_mask, other=0.0)

        delta = tl.sum(do.to(tl.float32) * o.to(tl.float32), axis=1)
        dq_acc = tl.zeros([G_PAD, HEAD_DIM_PAD], dtype=tl.float32)

        idx_row_ptr = IDX + pid_b * stride_idx_b + pid_t * stride_idx_t
        k_base = K + pid_b * stride_k_b + pid_hkv * stride_k_h
        v_base = V + pid_b * stride_v_b + pid_hkv * stride_v_h
        dk_base = DK + pid_b * stride_dk_b + pid_hkv * stride_dk_h
        dv_base = DV + pid_b * stride_dv_b + pid_hkv * stride_dv_h

        for k_start in range(0, K_sel, BLOCK_K):
            offs_k = k_start + tl.arange(0, BLOCK_K).to(tl.int64)
            k_in_bounds = offs_k < K_sel
            raw_idx = tl.load(
                idx_row_ptr + offs_k * stride_idx_k, mask=k_in_bounds, other=-1
            ).to(tl.int64)
            valid = k_in_bounds & (raw_idx >= 0) & (raw_idx < T_kv)

            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                safe_idx = tl.where(valid, raw_idx, tl.zeros([], dtype=tl.int64))
                kv_mask = valid[:, None] & d_mask[None, :]

                k_ptrs = (
                    k_base
                    + safe_idx[:, None] * stride_k_t
                    + offs_d[None, :] * stride_k_d
                )
                v_ptrs = (
                    v_base
                    + safe_idx[:, None] * stride_v_t
                    + offs_d[None, :] * stride_v_d
                )
                k = tl.load(k_ptrs, mask=kv_mask, other=0.0)
                v = tl.load(v_ptrs, mask=kv_mask, other=0.0)

                qk = tl.dot(q, tl.trans(k), input_precision=DOT_PRECISION) * sm_scale
                qk = tl.where(valid[None, :], qk, float("-inf"))
                p = tl.where(
                    valid[None, :] & g_mask[:, None],
                    tl.exp(qk - lse[:, None]),
                    0.0,
                )

                dp = tl.dot(do, tl.trans(v), input_precision=DOT_PRECISION)
                ds = p * (dp - delta[:, None])

                if COMPUTE_DQ:
                    dq_acc += tl.dot(ds.to(k.dtype), k, input_precision=DOT_PRECISION)

                if COMPUTE_DV:
                    dv_tile = tl.dot(
                        tl.trans(p.to(do.dtype)), do, input_precision=DOT_PRECISION
                    )
                    dv_ptrs = (
                        dv_base
                        + safe_idx[:, None] * stride_dv_t
                        + offs_d[None, :] * stride_dv_d
                    )
                    tl.atomic_add(dv_ptrs, dv_tile, mask=kv_mask, sem="relaxed")

                if COMPUTE_DK:
                    dk_tile = (
                        tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=DOT_PRECISION)
                        * sm_scale
                    )
                    dk_ptrs = (
                        dk_base
                        + safe_idx[:, None] * stride_dk_t
                        + offs_d[None, :] * stride_dk_d
                    )
                    tl.atomic_add(dk_ptrs, dk_tile, mask=kv_mask, sem="relaxed")

        if COMPUTE_DQ:
            dq_out = (dq_acc * sm_scale).to(DQ.dtype.element_ty)
            dq_ptrs = (
                DQ
                + pid_b * stride_dq_b
                + q_h_offs[:, None] * stride_dq_h
                + pid_t * stride_dq_t
                + offs_d[None, :] * stride_dq_d
            )
            tl.store(dq_ptrs, dq_out, mask=gd_mask)

    _TRITON_KERNELS = (_qsa_sparse_attn_fwd_kernel, _qsa_sparse_attn_bwd_kernel)
    return _TRITON_KERNELS


def _triton_tile_config(
    g_pad: int,
    d_pad: int,
    *,
    is_fp32: bool,
    is_backward: bool,
) -> tuple[int, str | None, int, int]:
    """Select bounded (block_k, dot_precision, num_warps, num_stages) for SMEM-safe launches."""
    if d_pad >= 256 and (is_fp32 or g_pad >= 32):
        block_k = 16
    elif is_backward and d_pad >= 256:
        block_k = 32
    else:
        block_k = 64
    dot_precision = "ieee" if is_fp32 else None
    num_warps = 8 if d_pad >= 256 else 4
    num_stages = 1 if d_pad >= 256 else 2
    return block_k, dot_precision, num_warps, num_stages


def _ensure_unit_last_stride(tensor: torch.Tensor) -> torch.Tensor:
    return tensor if tensor.stride(-1) == 1 else tensor.contiguous()


def _launch_qsa_fwd(
    fwd_kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    idx: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    scaling: float,
) -> None:
    """Launch the forward kernel over the ``T_q`` rows of ``q`` / ``idx`` / ``out`` / ``lse``."""
    batch_size, n_q_heads, t_q, head_dim = q.shape
    _, n_kv_heads, t_kv, _ = k.shape
    k_sel = idx.shape[-1]
    gqa_group = n_q_heads // n_kv_heads

    g_pad = max(16, _next_power_of_two(gqa_group))
    d_pad = max(16, _next_power_of_two(head_dim))
    block_k, dot_precision, num_warps, num_stages = _triton_tile_config(
        g_pad, d_pad, is_fp32=(q.dtype == torch.float32), is_backward=False
    )

    grid = (t_q, n_kv_heads, batch_size)
    with torch.cuda.device(q.device):
        fwd_kernel[grid](
            q,
            k,
            v,
            idx,
            out,
            lse,
            float(scaling),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            idx.stride(0),
            idx.stride(1),
            idx.stride(2),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            t_kv,
            k_sel,
            G=gqa_group,
            G_PAD=g_pad,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=d_pad,
            BLOCK_K=block_k,
            DOT_PRECISION=dot_precision,
            num_warps=num_warps,
            num_stages=num_stages,
        )


def _launch_qsa_bwd(
    bwd_kernel: Any,
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    out: torch.Tensor,
    lse: torch.Tensor,
    do: torch.Tensor,
    idx: torch.Tensor,
    dq: torch.Tensor,
    dk_fp32: torch.Tensor,
    dv_fp32: torch.Tensor,
    scaling: float,
    *,
    needs_dq: bool,
    needs_dk: bool,
    needs_dv: bool,
) -> None:
    """Launch the backward kernel over the ``T_q`` rows of ``q`` / ``out`` / ``lse`` / ``do`` / ``idx`` / ``dq``."""
    batch_size, n_q_heads, t_q, head_dim = q.shape
    _, n_kv_heads, t_kv, _ = k.shape
    k_sel = idx.shape[-1]
    gqa_group = n_q_heads // n_kv_heads

    g_pad = max(16, _next_power_of_two(gqa_group))
    d_pad = max(16, _next_power_of_two(head_dim))
    block_k, dot_precision, num_warps, num_stages = _triton_tile_config(
        g_pad, d_pad, is_fp32=(q.dtype == torch.float32), is_backward=True
    )

    grid = (t_q, n_kv_heads, batch_size)
    with torch.cuda.device(q.device):
        bwd_kernel[grid](
            q,
            k,
            v,
            out,
            lse,
            do,
            idx,
            dq,
            dk_fp32,
            dv_fp32,
            float(scaling),
            q.stride(0),
            q.stride(1),
            q.stride(2),
            q.stride(3),
            k.stride(0),
            k.stride(1),
            k.stride(2),
            k.stride(3),
            v.stride(0),
            v.stride(1),
            v.stride(2),
            v.stride(3),
            out.stride(0),
            out.stride(1),
            out.stride(2),
            out.stride(3),
            lse.stride(0),
            lse.stride(1),
            lse.stride(2),
            do.stride(0),
            do.stride(1),
            do.stride(2),
            do.stride(3),
            idx.stride(0),
            idx.stride(1),
            idx.stride(2),
            dq.stride(0),
            dq.stride(1),
            dq.stride(2),
            dq.stride(3),
            dk_fp32.stride(0),
            dk_fp32.stride(1),
            dk_fp32.stride(2),
            dk_fp32.stride(3),
            dv_fp32.stride(0),
            dv_fp32.stride(1),
            dv_fp32.stride(2),
            dv_fp32.stride(3),
            t_kv,
            k_sel,
            G=gqa_group,
            G_PAD=g_pad,
            HEAD_DIM=head_dim,
            HEAD_DIM_PAD=d_pad,
            BLOCK_K=block_k,
            DOT_PRECISION=dot_precision,
            COMPUTE_DQ=needs_dq,
            COMPUTE_DK=needs_dk,
            COMPUTE_DV=needs_dv,
            num_warps=num_warps,
            num_stages=num_stages,
        )


class _QSASparseAttentionFn(torch.autograd.Function):
    """Differentiable Triton CUDA kernel for exact indexed QSA sparse attention."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        topk_indices: torch.Tensor,
        scaling: float,
    ) -> torch.Tensor:
        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        fwd_kernel, _ = kernels

        q = _ensure_unit_last_stride(query)
        k = _ensure_unit_last_stride(key)
        v = _ensure_unit_last_stride(value)
        idx = _ensure_unit_last_stride(topk_indices)

        batch_size, n_q_heads, t_q, head_dim = q.shape
        _, _, t_kv, _ = k.shape
        k_sel = idx.shape[-1]

        # Allocate output as [B, T_q, H_q, D] transposed so O.transpose(1, 2) is contiguous.
        out = torch.empty((batch_size, t_q, n_q_heads, head_dim), dtype=q.dtype, device=q.device)
        out = out.transpose(1, 2)
        lse = torch.empty((batch_size, n_q_heads, t_q), dtype=torch.float32, device=q.device)

        if batch_size == 0 or t_q == 0 or t_kv == 0 or k_sel == 0:
            out.zero_()
            lse.zero_()
            ctx.save_for_backward(q, k, v, out, lse, idx)
            ctx.scaling = float(scaling)
            return out

        _launch_qsa_fwd(fwd_kernel, q, k, v, idx, out, lse, scaling)

        ctx.save_for_backward(q, k, v, out, lse, idx)
        ctx.scaling = float(scaling)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        q, k, v, out, lse, idx = ctx.saved_tensors
        scaling = ctx.scaling

        needs_dq = bool(ctx.needs_input_grad[0])
        needs_dk = bool(ctx.needs_input_grad[1])
        needs_dv = bool(ctx.needs_input_grad[2])

        if not (needs_dq or needs_dk or needs_dv):
            return None, None, None, None, None

        batch_size, _, t_q, _ = q.shape
        _, _, t_kv, _ = k.shape
        k_sel = idx.shape[-1]

        if batch_size == 0 or t_q == 0 or t_kv == 0 or k_sel == 0:
            dq = torch.zeros_like(q) if needs_dq else None
            dk = torch.zeros_like(k) if needs_dk else None
            dv = torch.zeros_like(v) if needs_dv else None
            return dq, dk, dv, None, None

        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        _, bwd_kernel = kernels

        do = _ensure_unit_last_stride(grad_output.to(q.dtype))
        dq = torch.empty_like(q) if needs_dq else q
        dummy_fp32 = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=k.device)
        dk_fp32 = (
            torch.zeros(k.shape, dtype=torch.float32, device=k.device) if needs_dk else dummy_fp32
        )
        dv_fp32 = (
            torch.zeros(v.shape, dtype=torch.float32, device=v.device) if needs_dv else dummy_fp32
        )

        _launch_qsa_bwd(
            bwd_kernel,
            q,
            k,
            v,
            out,
            lse,
            do,
            idx,
            dq,
            dk_fp32,
            dv_fp32,
            scaling,
            needs_dq=needs_dq,
            needs_dk=needs_dk,
            needs_dv=needs_dv,
        )

        return (
            dq if needs_dq else None,
            dk_fp32.to(k.dtype) if needs_dk else None,
            dv_fp32.to(v.dtype) if needs_dv else None,
            None,
            None,
        )


class _ChunkedQSASparseAttentionFn(torch.autograd.Function):
    """Indexed sparse attention that builds QSA index rows one query chunk at a time.

    Forward and backward each rebuild a chunk's ``[B, q_chunk, K]`` index rows from the saved
    :class:`_QSAIndexPlan` right before launching that chunk's kernel, so no ``[B, T, K]`` table is
    ever built or saved. ``dK`` / ``dV`` accumulate in one FP32 buffer across all chunks, matching
    :class:`_QSASparseAttentionFn`.
    """

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
        scaling: float,
        q_chunk: int,
        plan_scalars: tuple[Any, ...],
        *plan_tensors: torch.Tensor,
    ) -> torch.Tensor:
        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        fwd_kernel, _ = kernels
        plan = _QSAIndexPlan(*plan_tensors, *plan_scalars)

        q = _ensure_unit_last_stride(query)
        k = _ensure_unit_last_stride(key)
        v = _ensure_unit_last_stride(value)
        batch_size, n_q_heads, t_q, head_dim = q.shape
        t_kv = k.shape[2]
        out_width = plan.token_budget + (plan.group_size - 1)

        out = torch.empty((batch_size, t_q, n_q_heads, head_dim), dtype=q.dtype, device=q.device)
        out = out.transpose(1, 2)
        lse = torch.empty((batch_size, n_q_heads, t_q), dtype=torch.float32, device=q.device)

        if batch_size == 0 or t_q == 0 or t_kv == 0 or out_width == 0:
            out.zero_()
            lse.zero_()
            ctx.save_for_backward(q, k, v, out, lse, *plan_tensors)
            ctx.plan_scalars = tuple(plan_scalars)
            ctx.scaling = float(scaling)
            ctx.q_chunk = int(q_chunk)
            return out

        for start in range(0, t_q, q_chunk):
            end = min(t_q, start + q_chunk)
            idx = _ensure_unit_last_stride(_qsa_index_rows(plan, start, end))
            _launch_qsa_fwd(
                fwd_kernel,
                q[:, :, start:end],
                k,
                v,
                idx,
                out[:, :, start:end],
                lse[:, :, start:end],
                scaling,
            )
            del idx

        ctx.save_for_backward(q, k, v, out, lse, *plan_tensors)
        ctx.plan_scalars = tuple(plan_scalars)
        ctx.scaling = float(scaling)
        ctx.q_chunk = int(q_chunk)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        q, k, v, out, lse, *plan_tensors = ctx.saved_tensors
        no_grads = (None,) * (3 + len(plan_tensors))

        needs_dq = bool(ctx.needs_input_grad[0])
        needs_dk = bool(ctx.needs_input_grad[1])
        needs_dv = bool(ctx.needs_input_grad[2])
        if not (needs_dq or needs_dk or needs_dv):
            return (None, None, None, *no_grads)

        plan = _QSAIndexPlan(*plan_tensors, *ctx.plan_scalars)
        batch_size, _, t_q, _ = q.shape
        t_kv = k.shape[2]
        out_width = plan.token_budget + (plan.group_size - 1)
        if batch_size == 0 or t_q == 0 or t_kv == 0 or out_width == 0:
            dq = torch.zeros_like(q) if needs_dq else None
            dk = torch.zeros_like(k) if needs_dk else None
            dv = torch.zeros_like(v) if needs_dv else None
            return (dq, dk, dv, *no_grads)

        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        _, bwd_kernel = kernels

        do = _ensure_unit_last_stride(grad_output.to(q.dtype))
        dq = torch.empty_like(q) if needs_dq else q
        dummy_fp32 = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=k.device)
        dk_fp32 = (
            torch.zeros(k.shape, dtype=torch.float32, device=k.device) if needs_dk else dummy_fp32
        )
        dv_fp32 = (
            torch.zeros(v.shape, dtype=torch.float32, device=v.device) if needs_dv else dummy_fp32
        )

        with torch.no_grad():
            for start in range(0, t_q, ctx.q_chunk):
                end = min(t_q, start + ctx.q_chunk)
                idx = _ensure_unit_last_stride(_qsa_index_rows(plan, start, end))
                _launch_qsa_bwd(
                    bwd_kernel,
                    q[:, :, start:end],
                    k,
                    v,
                    out[:, :, start:end],
                    lse[:, :, start:end],
                    do[:, :, start:end],
                    idx,
                    dq[:, :, start:end],
                    dk_fp32,
                    dv_fp32,
                    ctx.scaling,
                    needs_dq=needs_dq,
                    needs_dk=needs_dk,
                    needs_dv=needs_dv,
                )
                del idx

        return (
            dq if needs_dq else None,
            dk_fp32.to(k.dtype) if needs_dk else None,
            dv_fp32.to(v.dtype) if needs_dv else None,
            *no_grads,
        )


def _qsa_triton_usable(query: torch.Tensor, key: torch.Tensor) -> bool:
    """Whether the Triton kernels support these (already shape-validated) ``[B, H, T, D]`` Q/K."""
    head_dim = query.shape[-1]
    gqa_group = query.shape[1] // key.shape[1]
    g_pad = max(16, _next_power_of_two(gqa_group))
    d_pad = max(16, _next_power_of_two(head_dim))
    fp32_tile_ok = (query.dtype != torch.float32) or (g_pad * d_pad <= 8192)
    gqa_tile_ok = (head_dim <= 128) or (gqa_group <= 32)
    return (
        query.is_cuda
        and query.dtype in (torch.float16, torch.bfloat16, torch.float32)
        and 1 <= head_dim <= 256
        and 1 <= gqa_group <= 64
        and fp32_tile_ok
        and gqa_tile_ok
        and _get_triton_kernels() is not None
    )


def _chunked_qsa_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    plan: _QSAIndexPlan,
    *,
    scaling: float,
    q_chunk: int,
) -> torch.Tensor:
    """Exact :func:`qsa_sparse_attention` over the plan's index rows without a ``[B, T, K]`` table."""
    if isinstance(q_chunk, bool) or not isinstance(q_chunk, int) or q_chunk < 1:
        raise ValueError(f"q_chunk must be a positive int, got {q_chunk!r}")
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"Expected 4D Q/K/V tensors [B, H, T, D], got Q={tuple(query.shape)}, "
            f"K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if key.shape != value.shape:
        raise ValueError(f"key and value shapes must match: {tuple(key.shape)} vs {tuple(value.shape)}")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            f"Q/K/V dtypes must match: Q={query.dtype}, K={key.dtype}, V={value.dtype}"
        )
    if key.device != query.device or value.device != query.device:
        raise ValueError("query, key, and value must be on the same device")
    batch_size, n_q_heads, t_q, head_dim = query.shape
    b_k, n_kv_heads, _, d_k = key.shape
    if b_k != batch_size or d_k != head_dim:
        raise ValueError(
            f"Incompatible Q/K shapes: Q={tuple(query.shape)}, K={tuple(key.shape)}"
        )
    if n_kv_heads < 1 or n_q_heads < n_kv_heads or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(
            f"H_q ({n_q_heads}) must be a positive multiple of H_kv ({n_kv_heads})"
        )
    if plan.q.shape[0] != batch_size or plan.q.shape[1] != t_q:
        raise ValueError(
            f"QSA index plan prefix {tuple(plan.q.shape[:2])} must match (B, T_q)={(batch_size, t_q)}"
        )
    if not _qsa_triton_usable(query, key):
        raise NotImplementedError(
            "QSA chunked attention (attn_q_chunk) needs the Triton CUDA kernel: CUDA fp16/bf16/fp32 "
            f"Q/K/V with head_dim <= 256 and a supported GQA group; got Q={tuple(query.shape)} "
            f"{query.dtype} on {query.device}, K={tuple(key.shape)}. Patch with attn_q_chunk=None."
        )
    return _ChunkedQSASparseAttentionFn.apply(
        query,
        key,
        value,
        float(scaling),
        int(q_chunk),
        tuple(plan[_PLAN_TENSOR_FIELDS:]),
        *plan[:_PLAN_TENSOR_FIELDS],
    )


class _ZeroAttentionFn(torch.autograd.Function):
    """Exact zero output and zero gradients for empty sparse attention without FP16 reduction overflow."""

    @staticmethod
    def forward(
        ctx: Any,
        query: torch.Tensor,
        key: torch.Tensor,
        value: torch.Tensor,
    ) -> torch.Tensor:
        ctx.q_meta = (query.shape, query.dtype, query.device)
        ctx.k_meta = (key.shape, key.dtype, key.device)
        ctx.v_meta = (value.shape, value.dtype, value.device)
        return torch.zeros_like(query)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        del grad_output
        return tuple(
            torch.zeros(shape, dtype=dtype, device=device) if needed else None
            for (shape, dtype, device), needed in zip(
                (ctx.q_meta, ctx.k_meta, ctx.v_meta),
                ctx.needs_input_grad,
                strict=True,
            )
        )


def _qsa_sparse_attention_fallback(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    scaling: float,
    *,
    q_chunk: int = 64,
) -> torch.Tensor:
    """Chunked differentiable PyTorch exact gather fallback for CPU / non-Triton execution."""
    batch_size, n_q_heads, t_q, head_dim = query.shape
    _, n_kv_heads, t_kv, _ = key.shape
    k_sel = topk_indices.shape[-1]

    if batch_size == 0 or t_q == 0 or t_kv == 0 or k_sel == 0:
        return _ZeroAttentionFn.apply(query, key, value)

    gqa_group = n_q_heads // n_kv_heads
    acc_dtype = torch.float64 if query.dtype == torch.float64 else torch.float32
    q_grouped = query.view(batch_size, n_kv_heads, gqa_group, t_q, head_dim)

    chunks: list[torch.Tensor] = []
    for start in range(0, t_q, q_chunk):
        end = min(t_q, start + q_chunk)
        chunk_len = end - start

        idx_c = topk_indices[:, start:end, :]
        valid = (idx_c >= 0) & (idx_c < t_kv)
        safe_idx = idx_c.clamp(0, t_kv - 1).long()

        gather_idx = safe_idx.reshape(batch_size, 1, chunk_len * k_sel, 1).expand(
            batch_size, n_kv_heads, chunk_len * k_sel, head_dim
        )
        k_sel_t = key.gather(2, gather_idx).view(batch_size, n_kv_heads, chunk_len, k_sel, head_dim)
        v_sel_t = value.gather(2, gather_idx).view(
            batch_size, n_kv_heads, chunk_len, k_sel, head_dim
        )

        # [B, H_kv, C, G, D] @ [B, H_kv, C, D, K] -> [B, H_kv, C, G, K]
        q_c = q_grouped[:, :, :, start:end, :].permute(0, 1, 3, 2, 4)
        scores = (
            torch.matmul(q_c.to(acc_dtype), k_sel_t.to(acc_dtype).transpose(-1, -2)) * scaling
        )

        valid_exp = valid[:, None, :, None, :]
        row_has_valid = valid_exp.any(dim=-1, keepdim=True)

        # Replace all-masked rows with finite zeros BEFORE softmax so autograd never sees 0 * NaN.
        masked_scores = scores.masked_fill(~valid_exp, float("-inf"))
        safe_scores = torch.where(row_has_valid, masked_scores, torch.zeros_like(masked_scores))
        probs = torch.softmax(safe_scores, dim=-1) * row_has_valid.to(acc_dtype)

        out_c = torch.matmul(probs.to(v_sel_t.dtype), v_sel_t)
        out_c = out_c.permute(0, 1, 3, 2, 4).reshape(batch_size, n_q_heads, chunk_len, head_dim)
        chunks.append(out_c)

    return chunks[0] if len(chunks) == 1 else torch.cat(chunks, dim=2)


def qsa_sparse_attention(
    query: torch.Tensor,
    key: torch.Tensor,
    value: torch.Tensor,
    topk_indices: torch.Tensor,
    scaling: float | None = None,
    *,
    q_chunk_fallback: int = 64,
    dropout_p: float = 0.0,
) -> torch.Tensor:
    """Exact indexed sparse attention over ``topk_indices`` with ``-1`` invalid sentinels.

    When valid indices within each ``(b, t_q)`` row are unique (as guaranteed by the Qwen4
    QSA indexer), this is mathematically identical to dense boolean-masked attention over
    ``build_selection_mask(topk_indices, T_kv)``. Duplicate valid indices within the same row
    are scored and summed independently per slot rather than deduplicated.

    Args:
        query: Query tensor of shape ``[B, H_q, T_q, D]``.
        key: Key tensor of shape ``[B, H_kv, T_kv, D]``.
        value: Value tensor of shape ``[B, H_kv, T_kv, D]``.
        topk_indices: Selected KV indices of shape ``[B, T_q, K]`` (``int32`` or ``int64``),
            where values ``< 0`` or ``>= T_kv`` are masked out. Valid entries per row should
            be unique for exact equivalence to boolean-mask attention.
        scaling: Dot-product scale factor (defaults to ``D ** -0.5``).
        q_chunk_fallback: Query chunk size for the CPU / non-Triton PyTorch fallback.
        dropout_p: Must be ``0.0`` (non-zero attention dropout is explicitly rejected rather
            than silently ignored).

    Returns:
        Attention output tensor of shape ``[B, H_q, T_q, D]`` in ``query.dtype``.
    """
    if float(dropout_p) != 0.0:
        raise NotImplementedError(
            f"qsa_sparse_attention only supports dropout_p == 0.0, got {dropout_p!r}"
        )
    if isinstance(q_chunk_fallback, bool) or not isinstance(q_chunk_fallback, int) or q_chunk_fallback < 1:
        raise ValueError(f"q_chunk_fallback must be a positive int, got {q_chunk_fallback!r}")

    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"Expected 4D Q/K/V tensors [B, H, T, D], got Q={tuple(query.shape)}, "
            f"K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if topk_indices.ndim != 3:
        raise ValueError(
            f"Expected 3D topk_indices [B, T_q, K], got {tuple(topk_indices.shape)}"
        )
    if key.shape != value.shape:
        raise ValueError(f"key and value shapes must match: {tuple(key.shape)} vs {tuple(value.shape)}")
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            f"Q/K/V dtypes must match: Q={query.dtype}, K={key.dtype}, V={value.dtype}"
        )
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_indices must be int32 or int64, got {topk_indices.dtype}")
    if key.device != query.device or value.device != query.device or topk_indices.device != query.device:
        raise ValueError("query, key, value, and topk_indices must be on the same device")

    batch_size, n_q_heads, t_q, head_dim = query.shape
    b_k, n_kv_heads, _, d_k = key.shape
    if b_k != batch_size or d_k != head_dim:
        raise ValueError(
            f"Incompatible Q/K shapes: Q={tuple(query.shape)}, K={tuple(key.shape)}"
        )
    if n_kv_heads < 1 or n_q_heads < n_kv_heads or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(
            f"H_q ({n_q_heads}) must be a positive multiple of H_kv ({n_kv_heads})"
        )
    if topk_indices.shape[0] != batch_size or topk_indices.shape[1] != t_q:
        raise ValueError(
            f"topk_indices prefix {tuple(topk_indices.shape[:2])} must match (B, T_q)={(batch_size, t_q)}"
        )

    scale = float(head_dim**-0.5) if scaling is None else float(scaling)
    if _qsa_triton_usable(query, key):
        return _QSASparseAttentionFn.apply(query, key, value, topk_indices, scale)

    return _qsa_sparse_attention_fallback(
        query, key, value, topk_indices, scale, q_chunk=q_chunk_fallback
    )


# ---------------------------------------------------------------------------
# Component C: Structural Duck-Typing Patcher (PEFT- & GradCkpt-Safe)
# ---------------------------------------------------------------------------


def _linear_dims(module: Any) -> tuple[int | None, int | None]:
    """Read ``(in_features, out_features)`` through plain or PEFT-wrapped linear layers."""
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
    for attr in ("token_budget", "compress_ratio", "index_n_heads", "index_kv_heads", "index_head_dim"):
        val = getattr(module, attr, None)
        if isinstance(val, bool) or not isinstance(val, int):
            return False
    return int(module.compress_ratio) >= 1 and int(module.index_kv_heads) == 1


def _is_qsa_attention_module(module: Any) -> bool:
    if not isinstance(module, nn.Module):
        return False
    indexer = getattr(module, "indexer", None)
    if not _is_qsa_indexer(indexer):
        return False
    for attr in ("q_proj", "k_proj", "v_proj", "o_proj", "q_norm", "k_norm"):
        if not callable(getattr(module, attr, None)):
            return False
    head_dim = getattr(module, "head_dim", None)
    if isinstance(head_dim, bool) or not isinstance(head_dim, int) or head_dim < 1:
        return False
    # Verify gated Q layout (`q_proj` outputs 2x `o_proj` input width) when dims are inspectable.
    _, q_out = _linear_dims(module.q_proj)
    o_in, _ = _linear_dims(module.o_proj)
    if q_out is not None and o_in is not None and q_out != 2 * o_in:
        return False
    return True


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
    had_instance = "forward" in mod.__dict__
    orig_instance = mod.__dict__.get("forward")
    orig_bound = mod.forward
    state = {
        "had_instance": had_instance,
        "orig_instance": orig_instance,
        "orig_bound": orig_bound,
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


def _make_patched_indexer_forward(
    indexer: nn.Module,
    orig_bound_forward: Any,
    *,
    q_chunk: int,
) -> Any:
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
            original_forward=orig_bound_forward,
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
    """Resolve effective ``attn_q_chunk`` for this forward call (``None`` uses the table path)."""
    if batch_size <= 0 or seq_len <= 0 or index_width <= 0:
        return None
    if setting is None:
        return None
    if setting == "auto":
        table_bytes = batch_size * seq_len * index_width * 4
        if triton_usable and table_bytes > max_table_bytes:
            return int(default_q_chunk)
        return None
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
            forwarded_kwargs = {k: v for k, v in kwargs.items() if k != "past_key_values"}
            if active_cache is not None:
                forwarded_kwargs["cache"] = active_cache
            return orig_bound_forward(
                hidden_states,
                position_embeddings,
                attention_mask=attention_mask,
                **forwarded_kwargs,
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
            # Index rows are built per query chunk inside attention (forward and backward),
            # so the [B, T, K] int32 table is never materialized or saved for backward.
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
                query_states,
                key_states,
                value_states,
                topk_indices,
                scaling=scaling,
                dropout_p=0.0,
            )

        attn_output = attn_output.transpose(1, 2).reshape(*input_shape, -1).contiguous()
        attn_output = attn_output * torch.sigmoid(gate)
        attn_output = attn.o_proj(attn_output)
        return attn_output, None

    return _patched_attention_forward


def patch_qwen4_qsa_fastpath(
    model: nn.Module,
    *,
    q_chunk: int = 1024,
    attn_q_chunk: int | Literal["auto"] | None = "auto",
    attn_q_chunk_max_table_bytes: int = DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES,
) -> dict[str, Any]:
    """Patch all discovered QSA attention + indexer modules in ``model`` in-place.

    Safe to call either before or after PEFT LoRA wrapping (projection attributes are
    resolved dynamically on each forward call) and idempotent across repeated calls.

    Args:
        model: Root model containing QSA attention modules.
        q_chunk: Query chunk size for memory-bounded indexer scoring and default chunk size
            when ``attn_q_chunk='auto'`` activates.
        attn_q_chunk: Controls table-free chunked attention:
            - ``"auto"`` (default): automatically enables table-free chunked attention with
              ``q_chunk`` rows whenever ``B * T * K * 4`` exceeds ``attn_q_chunk_max_table_bytes``
              and Triton CUDA kernels are usable, keeping the fast table path at short lengths.
            - positive ``int``: always runs table-free chunked attention with this chunk size
              (requires Triton CUDA kernels).
            - ``None``: always uses the unchunked ``[B, T, K]`` index table path.
        attn_q_chunk_max_table_bytes: Byte ceiling for ``attn_q_chunk='auto'`` (default 256 MiB).

    Returns:
        Structured fastpath report ``{"active": bool, "modules": int, "why_not": str | None}``.
    """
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
        return {
            "active": False,
            "modules": 0,
            "why_not": "no QSA attention modules found on model",
        }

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
            attn,
            attn_state["orig_bound"],
            attn_state=attn_state,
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
    return {
        "restored": restored_attn,
        "restored_indexers": restored_indexer,
    }
