"""Exact, memory-bounded QSA fastpath for Qwen4-architecture attention.

Provides lazy-compiled GQA-tiled Triton CUDA forward/backward kernels for exact indexed
sparse attention (:func:`qsa_sparse_attention`), table-free chunked attention, and
re-exports the 3D-bmm chunked indexer and structural patcher from :mod:`._qwen4_qsa_patch`.
"""

from __future__ import annotations

from typing import Any

import torch

from actuator.adapters.trl.fastpath._qwen4_qsa_patch import (
    DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES,
    _PLAN_TENSOR_FIELDS,
    _QSAIndexPlan,
    _qsa_index_rows,
    _resolve_rope_fn as _resolve_rope_fn,
    chunked_qsa_indexer_forward,
    discover_qsa_attention_modules,
    patch_qwen4_qsa_fastpath,
    unpatch_qwen4_qsa_fastpath,
)

__all__ = [
    "DEFAULT_ATTN_Q_CHUNK_MAX_TABLE_BYTES",
    "chunked_qsa_indexer_forward",
    "discover_qsa_attention_modules",
    "patch_qwen4_qsa_fastpath",
    "qsa_sparse_attention",
    "unpatch_qwen4_qsa_fastpath",
]

_TRITON_KERNELS: tuple[Any, Any] | None = None
_TRITON_UNAVAILABLE: bool = False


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
            raw_idx = tl.load(idx_row_ptr + offs_k * stride_idx_k, mask=k_in_bounds, other=-1).to(
                tl.int64
            )
            valid = k_in_bounds & (raw_idx >= 0) & (raw_idx < T_kv)

            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                safe_idx = tl.where(valid, raw_idx, tl.zeros([], dtype=tl.int64))
                kv_mask = valid[:, None] & d_mask[None, :]

                k_ptrs = k_base + safe_idx[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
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

                v_ptrs = v_base + safe_idx[:, None] * stride_v_t + offs_d[None, :] * stride_v_d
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

        l_ptrs = L + pid_b * stride_l_b + q_h_offs * stride_l_h + pid_t * stride_l_t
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
        l_ptrs = L + pid_b * stride_l_b + q_h_offs * stride_l_h + pid_t * stride_l_t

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
            raw_idx = tl.load(idx_row_ptr + offs_k * stride_idx_k, mask=k_in_bounds, other=-1).to(
                tl.int64
            )
            valid = k_in_bounds & (raw_idx >= 0) & (raw_idx < T_kv)

            if tl.sum(valid.to(tl.int32), axis=0) > 0:
                safe_idx = tl.where(valid, raw_idx, tl.zeros([], dtype=tl.int64))
                kv_mask = valid[:, None] & d_mask[None, :]

                k_ptrs = k_base + safe_idx[:, None] * stride_k_t + offs_d[None, :] * stride_k_d
                v_ptrs = v_base + safe_idx[:, None] * stride_v_t + offs_d[None, :] * stride_v_d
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
                    dv_tile = tl.dot(tl.trans(p.to(do.dtype)), do, input_precision=DOT_PRECISION)
                    dv_ptrs = (
                        dv_base + safe_idx[:, None] * stride_dv_t + offs_d[None, :] * stride_dv_d
                    )
                    tl.atomic_add(dv_ptrs, dv_tile, mask=kv_mask, sem="relaxed")

                if COMPUTE_DK:
                    dk_tile = (
                        tl.dot(tl.trans(ds.to(q.dtype)), q, input_precision=DOT_PRECISION)
                        * sm_scale
                    )
                    dk_ptrs = (
                        dk_base + safe_idx[:, None] * stride_dk_t + offs_d[None, :] * stride_dk_d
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
    with torch.cuda.device(q.device):
        fwd_kernel[(t_q, n_kv_heads, batch_size)](
            q,
            k,
            v,
            idx,
            out,
            lse,
            float(scaling),
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *idx.stride(),
            *out.stride(),
            *lse.stride(),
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
    with torch.cuda.device(q.device):
        bwd_kernel[(t_q, n_kv_heads, batch_size)](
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
            *q.stride(),
            *k.stride(),
            *v.stride(),
            *out.stride(),
            *lse.stride(),
            *do.stride(),
            *idx.stride(),
            *dq.stride(),
            *dk_fp32.stride(),
            *dv_fp32.stride(),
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


def _alloc_qsa_fwd_buffers(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    q = _ensure_unit_last_stride(query)
    k = _ensure_unit_last_stride(key)
    v = _ensure_unit_last_stride(value)
    batch_size, n_q_heads, t_q, head_dim = q.shape
    out = torch.empty(
        (batch_size, t_q, n_q_heads, head_dim), dtype=q.dtype, device=q.device
    ).transpose(1, 2)
    lse = torch.empty((batch_size, n_q_heads, t_q), dtype=torch.float32, device=q.device)
    return q, k, v, out, lse


def _prepare_qsa_bwd_buffers(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    grad_output: torch.Tensor,
    needs: tuple[bool, bool, bool],
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
    needs_dq, needs_dk, needs_dv = needs
    do = _ensure_unit_last_stride(grad_output.to(q.dtype))
    dq = torch.empty_like(q) if needs_dq else q
    dummy = torch.empty((1, 1, 1, 1), dtype=torch.float32, device=k.device)
    dk_fp32 = torch.zeros(k.shape, dtype=torch.float32, device=k.device) if needs_dk else dummy
    dv_fp32 = torch.zeros(v.shape, dtype=torch.float32, device=v.device) if needs_dv else dummy
    return do, dq, dk_fp32, dv_fp32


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
        q, k, v, out, lse = _alloc_qsa_fwd_buffers(query, key, value)
        idx = _ensure_unit_last_stride(topk_indices)
        if q.shape[0] == 0 or q.shape[2] == 0 or k.shape[2] == 0 or idx.shape[-1] == 0:
            out.zero_()
            lse.zero_()
        else:
            _launch_qsa_fwd(kernels[0], q, k, v, idx, out, lse, scaling)
        ctx.save_for_backward(q, k, v, out, lse, idx)
        ctx.scaling = float(scaling)
        return out

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        q, k, v, out, lse, idx = ctx.saved_tensors
        needs_dq, needs_dk, needs_dv = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if not (needs_dq or needs_dk or needs_dv):
            return None, None, None, None, None
        if q.shape[0] == 0 or q.shape[2] == 0 or k.shape[2] == 0 or idx.shape[-1] == 0:
            return (
                torch.zeros_like(q) if needs_dq else None,
                torch.zeros_like(k) if needs_dk else None,
                torch.zeros_like(v) if needs_dv else None,
                None,
                None,
            )
        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        do, dq, dk_fp32, dv_fp32 = _prepare_qsa_bwd_buffers(
            q, k, v, grad_output, (needs_dq, needs_dk, needs_dv)
        )
        _launch_qsa_bwd(
            kernels[1],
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
            ctx.scaling,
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
    """Table-free chunked Triton sparse attention rebuilding index rows per chunk."""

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
        plan = _QSAIndexPlan(*plan_tensors, *plan_scalars)
        q, k, v, out, lse = _alloc_qsa_fwd_buffers(query, key, value)
        t_q = q.shape[2]
        out_width = plan.token_budget + (plan.group_size - 1)
        if q.shape[0] == 0 or t_q == 0 or k.shape[2] == 0 or out_width == 0:
            out.zero_()
            lse.zero_()
        else:
            for start in range(0, t_q, q_chunk):
                end = min(t_q, start + q_chunk)
                idx = _ensure_unit_last_stride(_qsa_index_rows(plan, start, end))
                _launch_qsa_fwd(
                    kernels[0],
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
        needs_dq, needs_dk, needs_dv = (bool(ctx.needs_input_grad[i]) for i in range(3))
        if not (needs_dq or needs_dk or needs_dv):
            return (None, None, None, *no_grads)

        plan = _QSAIndexPlan(*plan_tensors, *ctx.plan_scalars)
        t_q = q.shape[2]
        out_width = plan.token_budget + (plan.group_size - 1)
        if q.shape[0] == 0 or t_q == 0 or k.shape[2] == 0 or out_width == 0:
            return (
                torch.zeros_like(q) if needs_dq else None,
                torch.zeros_like(k) if needs_dk else None,
                torch.zeros_like(v) if needs_dv else None,
                *no_grads,
            )

        kernels = _get_triton_kernels()
        if kernels is None:
            raise RuntimeError("Triton QSA kernels are unavailable")
        do, dq, dk_fp32, dv_fp32 = _prepare_qsa_bwd_buffers(
            q, k, v, grad_output, (needs_dq, needs_dk, needs_dv)
        )
        with torch.no_grad():
            for start in range(0, t_q, ctx.q_chunk):
                end = min(t_q, start + ctx.q_chunk)
                idx = _ensure_unit_last_stride(_qsa_index_rows(plan, start, end))
                _launch_qsa_bwd(
                    kernels[1],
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


def _validate_qsa_qkv(
    query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
) -> tuple[int, int, int, int]:
    if query.ndim != 4 or key.ndim != 4 or value.ndim != 4:
        raise ValueError(
            f"Expected 4D Q/K/V tensors [B, H, T, D], got Q={tuple(query.shape)}, "
            f"K={tuple(key.shape)}, V={tuple(value.shape)}"
        )
    if key.shape != value.shape:
        raise ValueError(
            f"key and value shapes must match: {tuple(key.shape)} vs {tuple(value.shape)}"
        )
    if key.dtype != query.dtype or value.dtype != query.dtype:
        raise ValueError(
            f"Q/K/V dtypes must match: Q={query.dtype}, K={key.dtype}, V={value.dtype}"
        )
    if key.device != query.device or value.device != query.device:
        raise ValueError("query, key, and value must be on the same device")
    batch_size, n_q_heads, t_q, head_dim = query.shape
    b_k, n_kv_heads, _, d_k = key.shape
    if b_k != batch_size or d_k != head_dim:
        raise ValueError(f"Incompatible Q/K shapes: Q={tuple(query.shape)}, K={tuple(key.shape)}")
    if n_kv_heads < 1 or n_q_heads < n_kv_heads or (n_q_heads % n_kv_heads) != 0:
        raise ValueError(f"H_q ({n_q_heads}) must be a positive multiple of H_kv ({n_kv_heads})")
    return batch_size, n_q_heads, t_q, head_dim


def _qsa_triton_usable(query: torch.Tensor, key: torch.Tensor) -> bool:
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
    """Exact :func:`qsa_sparse_attention` over ``plan`` without a full ``[B, T, K]`` table."""
    if isinstance(q_chunk, bool) or not isinstance(q_chunk, int) or q_chunk < 1:
        raise ValueError(f"q_chunk must be a positive int, got {q_chunk!r}")
    batch_size, _, t_q, _ = _validate_qsa_qkv(query, key, value)
    if plan.q.shape[0] != batch_size or plan.q.shape[1] != t_q:
        raise ValueError(
            (
                f"QSA index plan prefix {tuple(plan.q.shape[:2])} must match (B, T_q)="
                f"{(batch_size, t_q)}"
            )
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
    """Exact zero output and zero gradients for empty sparse attention."""

    @staticmethod
    def forward(
        ctx: Any, query: torch.Tensor, key: torch.Tensor, value: torch.Tensor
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
                (ctx.q_meta, ctx.k_meta, ctx.v_meta), ctx.needs_input_grad, strict=True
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
        q_c = q_grouped[:, :, :, start:end, :].permute(0, 1, 3, 2, 4)
        scores = torch.matmul(q_c.to(acc_dtype), k_sel_t.to(acc_dtype).transpose(-1, -2)) * scaling
        valid_exp = valid[:, None, :, None, :]
        row_has_valid = valid_exp.any(dim=-1, keepdim=True)
        masked_scores = scores.masked_fill(~valid_exp, float("-inf"))
        safe_scores = torch.where(row_has_valid, masked_scores, torch.zeros_like(masked_scores))
        probs = torch.softmax(safe_scores, dim=-1) * row_has_valid.to(acc_dtype)
        out_c = torch.matmul(probs.to(v_sel_t.dtype), v_sel_t)
        chunks.append(
            out_c.permute(0, 1, 3, 2, 4).reshape(batch_size, n_q_heads, chunk_len, head_dim)
        )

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
    """Exact indexed sparse attention over ``topk_indices`` with ``-1`` invalid sentinels."""
    if float(dropout_p) != 0.0:
        raise NotImplementedError(
            f"qsa_sparse_attention only supports dropout_p == 0.0, got {dropout_p!r}"
        )
    if (
        isinstance(q_chunk_fallback, bool)
        or not isinstance(q_chunk_fallback, int)
        or q_chunk_fallback < 1
    ):
        raise ValueError(f"q_chunk_fallback must be a positive int, got {q_chunk_fallback!r}")
    batch_size, _, t_q, head_dim = _validate_qsa_qkv(query, key, value)
    if topk_indices.ndim != 3:
        raise ValueError(f"Expected 3D topk_indices [B, T_q, K], got {tuple(topk_indices.shape)}")
    if topk_indices.dtype not in (torch.int32, torch.int64):
        raise ValueError(f"topk_indices must be int32 or int64, got {topk_indices.dtype}")
    if topk_indices.device != query.device:
        raise ValueError("query, key, value, and topk_indices must be on the same device")
    if topk_indices.shape[0] != batch_size or topk_indices.shape[1] != t_q:
        raise ValueError(
            (
                f"topk_indices prefix {tuple(topk_indices.shape[:2])} must match (B, T_q)="
                f"{(batch_size, t_q)}"
            )
        )

    scale = float(head_dim**-0.5) if scaling is None else float(scaling)
    if _qsa_triton_usable(query, key):
        return _QSASparseAttentionFn.apply(query, key, value, topk_indices, scale)
    return _qsa_sparse_attention_fallback(
        query, key, value, topk_indices, scale, q_chunk=q_chunk_fallback
    )
