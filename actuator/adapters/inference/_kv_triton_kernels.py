"""Lazy Triton JIT Split-K decode, reduction, and exact sink/recent merge kernels.

Pure stdlib at import time; ``triton`` is imported lazily on first CUDA use.
"""

from __future__ import annotations

import threading
from typing import Any

_TRITON_LOCK = threading.Lock()
_TRITON_KERNELS: dict[str, Any] | None = None
_TRITON_UNAVAILABLE = False


def _make_int4_kernel() -> Any:
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None
    else:

        @triton.jit
        def _splitk_decode_int4_kernel(
            Q,
            K_packed,
            K_scale,
            V_packed,
            V_scale,
            Partial_O,
            Partial_LSE,
            L_q,
            sm_scale,
            num_splits,
            H_kv,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ksb,
            stride_ksh,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_vsb,
            stride_vsh,
            stride_ob,
            stride_oh,
            stride_os,
            stride_lb,
            stride_lh,
            G: tl.constexpr,
            M_PAD: tl.constexpr,
            HALF_DIM: tl.constexpr,
            BLOCK_N: tl.constexpr,
            USE_FP16_DOT: tl.constexpr,
        ):
            bh_kv = tl.program_id(0).to(tl.int64)
            split_id_i32 = tl.program_id(1)
            split_id = split_id_i32.to(tl.int64)
            b = bh_kv // H_kv
            h_kv = bh_kv % H_kv
            offs_m = tl.arange(0, M_PAD)
            mask_m = offs_m < G
            offs_m64 = offs_m.to(tl.int64)
            offs_hd = tl.arange(0, HALF_DIM)
            offs_hd64 = offs_hd.to(tl.int64)
            offs_hd_hi64 = (offs_hd + HALF_DIM).to(tl.int64)

            tokens_per_split = tl.cdiv(L_q, num_splits)
            start_n = split_id_i32 * tokens_per_split
            end_n = tl.minimum(start_n + tokens_per_split, L_q)
            g_i64 = tl.full([], G, tl.int64)
            o_base = Partial_O + b * stride_ob + (h_kv * g_i64) * stride_oh + split_id * stride_os
            l_base = Partial_LSE + b * stride_lb + (h_kv * g_i64) * stride_lh + split_id

            if start_n >= end_n:
                zeros = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_hd64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_hd_hi64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    l_base + offs_m64 * stride_lh,
                    tl.full([M_PAD], -float("inf"), dtype=tl.float32),
                    mask=mask_m,
                )
                return

            q_base = Q + b * stride_qb + (h_kv * g_i64) * stride_qh
            q_lo_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_hd64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            q_hi_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_hd_hi64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            if USE_FP16_DOT:
                q_lo = q_lo_f32.to(tl.float16)
                q_hi = q_hi_f32.to(tl.float16)
            else:
                q_lo = q_lo_f32.to(tl.bfloat16)
                q_hi = q_hi_f32.to(tl.bfloat16)
            q_zp_bias = 7.5 * (
                tl.sum(q_lo.to(tl.float32), axis=1) + tl.sum(q_hi.to(tl.float32), axis=1)
            )

            kp_base = K_packed + b * stride_kb + h_kv * stride_kh
            ks_base = K_scale + b * stride_ksb + h_kv * stride_ksh
            vp_base = V_packed + b * stride_vb + h_kv * stride_vh
            vs_base = V_scale + b * stride_vsb + h_kv * stride_vsh

            m_i = tl.full([M_PAD], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([M_PAD], dtype=tl.float32)
            acc_lo = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
            acc_hi = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
            z_i = tl.zeros([M_PAD], dtype=tl.float32)

            for cur_n in range(start_n, end_n, BLOCK_N):
                offs_n = cur_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < end_n
                offs_n64 = offs_n.to(tl.int64)
                pk = tl.load(
                    kp_base + offs_n64[:, None] * stride_kn + offs_hd64[None, :],
                    mask=mask_n[:, None],
                    other=0,
                )
                sk = tl.load(ks_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                if USE_FP16_DOT:
                    k_lo = (pk & 0x0F).to(tl.float16)
                    k_hi = ((pk >> 4) & 0x0F).to(tl.float16)
                else:
                    k_lo = (pk & 0x0F).to(tl.bfloat16)
                    k_hi = ((pk >> 4) & 0x0F).to(tl.bfloat16)

                dot_qk = tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32) + tl.dot(
                    q_hi, tl.trans(k_hi), out_dtype=tl.float32
                )
                scores = (dot_qk - q_zp_bias[:, None]) * (sm_scale * sk[None, :])
                scores = tl.where(mask_n[None, :], scores, -float("inf"))
                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(
                    tl.where(
                        mask_n[None, :] & has_valid[:, None], scores - m_new[:, None], -float("inf")
                    )
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)

                pv = tl.load(
                    vp_base + offs_n64[:, None] * stride_vn + offs_hd64[None, :],
                    mask=mask_n[:, None],
                    other=0,
                )
                sv = tl.load(vs_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                pw = p * sv[None, :]
                if USE_FP16_DOT:
                    pw_dot = pw.to(tl.float16)
                    v_lo = (pv & 0x0F).to(tl.float16)
                    v_hi = ((pv >> 4) & 0x0F).to(tl.float16)
                else:
                    pw_dot = pw.to(tl.bfloat16)
                    v_lo = (pv & 0x0F).to(tl.bfloat16)
                    v_hi = ((pv >> 4) & 0x0F).to(tl.bfloat16)
                acc_lo = acc_lo * alpha[:, None] + tl.dot(pw_dot, v_lo, out_dtype=tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(pw_dot, v_hi, out_dtype=tl.float32)
                z_i = z_i * alpha + tl.sum(pw_dot.to(tl.float32), axis=1)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out_lo = (acc_lo - 7.5 * z_i[:, None]) * inv_l[:, None]
            out_hi = (acc_hi - 7.5 * z_i[:, None]) * inv_l[:, None]
            lse = tl.where(l_i > 0.0, m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)), -float("inf"))
            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_hd64[None, :],
                out_lo,
                mask=mask_m[:, None],
            )
            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_hd_hi64[None, :],
                out_hi,
                mask=mask_m[:, None],
            )
            tl.store(l_base + offs_m64 * stride_lh, lse, mask=mask_m)

        return _splitk_decode_int4_kernel


def _make_int3_kernel() -> Any:
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None
    else:

        @triton.jit
        def _splitk_decode_int3_kernel(
            Q,
            K_packed,
            K_scale,
            V_packed,
            V_scale,
            Partial_O,
            Partial_LSE,
            L_q,
            sm_scale,
            num_splits,
            H_kv,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ksb,
            stride_ksh,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_vsb,
            stride_vsh,
            stride_ob,
            stride_oh,
            stride_os,
            stride_lb,
            stride_lh,
            G: tl.constexpr,
            M_PAD: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BYTES_PER_PLANE: tl.constexpr,
            BLOCK_N: tl.constexpr,
            USE_FP16_DOT: tl.constexpr,
        ):
            bh_kv = tl.program_id(0).to(tl.int64)
            split_id_i32 = tl.program_id(1)
            split_id = split_id_i32.to(tl.int64)
            b = bh_kv // H_kv
            h_kv = bh_kv % H_kv
            offs_m = tl.arange(0, M_PAD)
            mask_m = offs_m < G
            offs_m64 = offs_m.to(tl.int64)
            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)
            offs_b = tl.arange(0, BYTES_PER_PLANE)
            offs_b0_64 = offs_b.to(tl.int64)
            offs_b1_64 = (offs_b + BYTES_PER_PLANE).to(tl.int64)
            offs_b2_64 = (offs_b + 2 * BYTES_PER_PLANE).to(tl.int64)
            shifts = tl.arange(0, 8)[None, None, :]

            tokens_per_split = tl.cdiv(L_q, num_splits)
            start_n = split_id_i32 * tokens_per_split
            end_n = tl.minimum(start_n + tokens_per_split, L_q)
            g_i64 = tl.full([], G, tl.int64)
            o_base = Partial_O + b * stride_ob + (h_kv * g_i64) * stride_oh + split_id * stride_os
            l_base = Partial_LSE + b * stride_lb + (h_kv * g_i64) * stride_lh + split_id

            if start_n >= end_n:
                zeros = tl.zeros([M_PAD, HEAD_DIM], dtype=tl.float32)
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_d64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    l_base + offs_m64 * stride_lh,
                    tl.full([M_PAD], -float("inf"), dtype=tl.float32),
                    mask=mask_m,
                )
                return

            q_base = Q + b * stride_qb + (h_kv * g_i64) * stride_qh
            q_mat_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_d64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            if USE_FP16_DOT:
                q_mat = q_mat_f32.to(tl.float16)
            else:
                q_mat = q_mat_f32.to(tl.bfloat16)
            q_zp_bias = 3.5 * tl.sum(q_mat.to(tl.float32), axis=1)

            kp_base = K_packed + b * stride_kb + h_kv * stride_kh
            ks_base = K_scale + b * stride_ksb + h_kv * stride_ksh
            vp_base = V_packed + b * stride_vb + h_kv * stride_vh
            vs_base = V_scale + b * stride_vsb + h_kv * stride_vsh

            m_i = tl.full([M_PAD], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([M_PAD], dtype=tl.float32)
            acc = tl.zeros([M_PAD, HEAD_DIM], dtype=tl.float32)
            z_i = tl.zeros([M_PAD], dtype=tl.float32)

            for cur_n in range(start_n, end_n, BLOCK_N):
                offs_n = cur_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < end_n
                offs_n64 = offs_n.to(tl.int64)
                k_row_ptr = kp_base + offs_n64[:, None] * stride_kn
                kp0 = tl.load(k_row_ptr + offs_b0_64[None, :], mask=mask_n[:, None], other=0)
                kp1 = tl.load(k_row_ptr + offs_b1_64[None, :], mask=mask_n[:, None], other=0)
                kp2 = tl.load(k_row_ptr + offs_b2_64[None, :], mask=mask_n[:, None], other=0)
                sk = tl.load(ks_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                k_int = (
                    ((kp0[:, :, None] >> shifts) & 1)
                    | (((kp1[:, :, None] >> shifts) & 1) << 1)
                    | (((kp2[:, :, None] >> shifts) & 1) << 2)
                )
                if USE_FP16_DOT:
                    k_q = tl.reshape(k_int, (BLOCK_N, HEAD_DIM)).to(tl.float16)
                else:
                    k_q = tl.reshape(k_int, (BLOCK_N, HEAD_DIM)).to(tl.bfloat16)

                dot_qk = tl.dot(q_mat, tl.trans(k_q), out_dtype=tl.float32)
                scores = (dot_qk - q_zp_bias[:, None]) * (sm_scale * sk[None, :])
                scores = tl.where(mask_n[None, :], scores, -float("inf"))
                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(
                    tl.where(
                        mask_n[None, :] & has_valid[:, None], scores - m_new[:, None], -float("inf")
                    )
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)

                v_row_ptr = vp_base + offs_n64[:, None] * stride_vn
                vp0 = tl.load(v_row_ptr + offs_b0_64[None, :], mask=mask_n[:, None], other=0)
                vp1 = tl.load(v_row_ptr + offs_b1_64[None, :], mask=mask_n[:, None], other=0)
                vp2 = tl.load(v_row_ptr + offs_b2_64[None, :], mask=mask_n[:, None], other=0)
                sv = tl.load(vs_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                pw = p * sv[None, :]
                v_int = (
                    ((vp0[:, :, None] >> shifts) & 1)
                    | (((vp1[:, :, None] >> shifts) & 1) << 1)
                    | (((vp2[:, :, None] >> shifts) & 1) << 2)
                )
                if USE_FP16_DOT:
                    pw_dot = pw.to(tl.float16)
                    v_q = tl.reshape(v_int, (BLOCK_N, HEAD_DIM)).to(tl.float16)
                else:
                    pw_dot = pw.to(tl.bfloat16)
                    v_q = tl.reshape(v_int, (BLOCK_N, HEAD_DIM)).to(tl.bfloat16)

                acc = acc * alpha[:, None] + tl.dot(pw_dot, v_q, out_dtype=tl.float32)
                z_i = z_i * alpha + tl.sum(pw_dot.to(tl.float32), axis=1)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = (acc - 3.5 * z_i[:, None]) * inv_l[:, None]
            lse = tl.where(l_i > 0.0, m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)), -float("inf"))
            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_d64[None, :],
                out,
                mask=mask_m[:, None],
            )
            tl.store(l_base + offs_m64 * stride_lh, lse, mask=mask_m)

        return _splitk_decode_int3_kernel


def _make_reduce_and_merge_kernels() -> tuple[Any, Any] | None:
    try:
        import triton
        import triton.language as tl
    except ImportError:
        return None
    else:

        @triton.jit
        def _splitk_reduce_kernel(
            Partial_O,
            Partial_LSE,
            Out_O,
            Out_LSE,
            num_splits,
            H_q,
            stride_pob,
            stride_poh,
            stride_pos,
            stride_plb,
            stride_plh,
            stride_oob,
            stride_ooh,
            stride_olb,
            HEAD_DIM: tl.constexpr,
            MAX_SPLITS_PAD: tl.constexpr,
        ):
            bh = tl.program_id(0).to(tl.int64)
            b = bh // H_q
            h = bh % H_q
            offs_s = tl.arange(0, MAX_SPLITS_PAD)
            mask_s = offs_s < num_splits
            offs_s64 = offs_s.to(tl.int64)
            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)

            lse_s = tl.load(
                Partial_LSE + b * stride_plb + h * stride_plh + offs_s64,
                mask=mask_s,
                other=-float("inf"),
            ).to(tl.float32)
            m = tl.max(lse_s, axis=0)
            has_valid = m > -float("inf")
            w = tl.exp(tl.where(mask_s & has_valid, lse_s - m, -float("inf")))
            denom = tl.sum(w, axis=0)
            po = tl.load(
                Partial_O
                + b * stride_pob
                + h * stride_poh
                + offs_s64[:, None] * stride_pos
                + offs_d64[None, :],
                mask=mask_s[:, None],
                other=0.0,
            ).to(tl.float32)
            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            o_merged = tl.sum(w[:, None] * po, axis=0) * inv_denom
            lse_merged = tl.where(
                denom > 0.0, m + tl.log(tl.where(denom > 0.0, denom, 1.0)), -float("inf")
            )
            tl.store(Out_O + b * stride_oob + h * stride_ooh + offs_d64, o_merged)
            tl.store(Out_LSE + b * stride_olb + h, lse_merged)

        @triton.jit
        def _sr_attn_merge_kernel(
            Q_raw,
            Exact_K,
            Exact_V,
            O_quant,
            LSE_quant,
            Out,
            exact_len,
            sm_scale,
            H_q,
            G,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_oqb,
            stride_oqh,
            stride_lqb,
            stride_outb,
            stride_outh,
            HEAD_DIM: tl.constexpr,
            BLOCK_SR: tl.constexpr,
        ):
            bh = tl.program_id(0).to(tl.int64)
            b = bh // H_q
            h_q = bh % H_q
            h_kv = h_q // G
            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)
            q = tl.load(Q_raw + b * stride_qb + h_q * stride_qh + offs_d64).to(tl.float32)
            lse_q = tl.load(LSE_quant + b * stride_lqb + h_q).to(tl.float32)
            has_q = lse_q > -float("inf")
            o_q = tl.load(O_quant + b * stride_oqb + h_q * stride_oqh + offs_d64).to(tl.float32)

            m_i = lse_q
            l_i = tl.where(has_q, 1.0, 0.0)
            acc = tl.where(has_q, o_q, 0.0)
            kb_base = Exact_K + b * stride_kb + h_kv * stride_kh
            vb_base = Exact_V + b * stride_vb + h_kv * stride_vh

            for cur_n in range(0, exact_len, BLOCK_SR):
                offs_n = cur_n + tl.arange(0, BLOCK_SR)
                mask_n = offs_n < exact_len
                offs_n64 = offs_n.to(tl.int64)
                k = tl.load(
                    kb_base + offs_n64[:, None] * stride_kn + offs_d64[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k * q[None, :], axis=1) * sm_scale
                scores = tl.where(mask_n, scores, -float("inf"))
                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(tl.where(mask_n & has_valid, scores - m_new, -float("inf")))
                l_i = l_i * alpha + tl.sum(p, axis=0)
                v = tl.load(
                    vb_base + offs_n64[:, None] * stride_vn + offs_d64[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = (acc * inv_l).to(Out.dtype.element_ty)
            tl.store(Out + b * stride_outb + h_q * stride_outh + offs_d64, out)

        return _splitk_reduce_kernel, _sr_attn_merge_kernel


def _get_triton_kernels() -> dict[str, Any] | None:
    """Lazily import Triton and compile the Split-K decode kernels on first CUDA use."""
    global _TRITON_KERNELS, _TRITON_UNAVAILABLE
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    if _TRITON_UNAVAILABLE:
        return None
    with _TRITON_LOCK:
        if _TRITON_KERNELS is not None:
            return _TRITON_KERNELS
        if _TRITON_UNAVAILABLE:
            return None
        pair = _make_reduce_and_merge_kernels()
        if pair is None:
            _TRITON_UNAVAILABLE = True
            return None
        reduce_k, merge_k = pair
        _TRITON_KERNELS = {
            "int4": _make_int4_kernel(),
            "int3": _make_int3_kernel(),
            "reduce": reduce_k,
            "merge": merge_k,
        }
        return _TRITON_KERNELS
