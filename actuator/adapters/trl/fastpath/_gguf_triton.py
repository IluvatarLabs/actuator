"""Triton kernels that decode packed GGUF blocks, and multiply by them without decoding first."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def _u16_le(ptr, off):
    return tl.load(ptr + off).to(tl.int32) | (tl.load(ptr + off + 1).to(tl.int32) << 8)


@triton.jit
def _f16_le(ptr, off):
    lo = tl.load(ptr + off).to(tl.uint16)
    hi = tl.load(ptr + off + 1).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _f16_le_masked(ptr, off, mask):
    lo = tl.load(ptr + off, mask=mask, other=0).to(tl.uint16)
    hi = tl.load(ptr + off + 1, mask=mask, other=0).to(tl.uint16)
    return (lo | (hi << 8)).to(tl.float16, bitcast=True).to(tl.float32)


@triton.jit
def _kquant_scale_min(src_ptr, base, g: tl.constexpr):
    if g < 2:
        sc_a = tl.load(src_ptr + base + 4 + (2 * g)).to(tl.int32) & 0x3F
        mn_a = tl.load(src_ptr + base + 8 + (2 * g)).to(tl.int32) & 0x3F
        sc_b = tl.load(src_ptr + base + 4 + (2 * g + 1)).to(tl.int32) & 0x3F
        mn_b = tl.load(src_ptr + base + 8 + (2 * g + 1)).to(tl.int32) & 0x3F
        return sc_a, mn_a, sc_b, mn_b
    k0 = 2 * g - 4
    k1 = k0 + 1
    b2_0 = tl.load(src_ptr + base + 12 + k0).to(tl.int32)
    b0_0 = tl.load(src_ptr + base + 4 + k0).to(tl.int32)
    b1_0 = tl.load(src_ptr + base + 8 + k0).to(tl.int32)
    b2_1 = tl.load(src_ptr + base + 12 + k1).to(tl.int32)
    b0_1 = tl.load(src_ptr + base + 4 + k1).to(tl.int32)
    b1_1 = tl.load(src_ptr + base + 8 + k1).to(tl.int32)
    return (
        (b2_0 & 0x0F) | ((b0_0 >> 2) & 0x30),
        (b2_0 >> 4) | ((b1_0 >> 2) & 0x30),
        (b2_1 & 0x0F) | ((b0_1 >> 2) & 0x30),
        (b2_1 >> 4) | ((b1_1 >> 2) & 0x30),
    )


@triton.jit
def _store_hi_lo(dst_ptr, out_base, j, v_lo, v_hi, mask):
    tl.store(
        dst_ptr + out_base[:, None] + j[None, :],
        v_lo.to(dst_ptr.dtype.element_ty),
        mask=mask[:, None],
    )
    tl.store(
        dst_ptr + out_base[:, None] + 16 + j[None, :],
        v_hi.to(dst_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@triton.jit
def dequant_q4_0_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 18
    d = _f16_le_masked(src_ptr, base, mask)
    j = tl.arange(0, 16)
    qs = tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
    _store_hi_lo(
        dst_ptr,
        b_idx.to(tl.int64) * 32,
        j,
        ((qs & 0x0F) - 8).to(tl.float32) * d[:, None],
        ((qs >> 4) - 8).to(tl.float32) * d[:, None],
        mask,
    )


@triton.jit
def dequant_q4_1_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 20
    d = _f16_le_masked(src_ptr, base, mask)
    m = _f16_le_masked(src_ptr, base + 2, mask)
    j = tl.arange(0, 16)
    qs = tl.load(src_ptr + base[:, None] + 4 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
    _store_hi_lo(
        dst_ptr,
        b_idx.to(tl.int64) * 32,
        j,
        (qs & 0x0F).to(tl.float32) * d[:, None] + m[:, None],
        (qs >> 4).to(tl.float32) * d[:, None] + m[:, None],
        mask,
    )


@triton.jit
def dequant_q8_0_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 34
    d = _f16_le_masked(src_ptr, base, mask)
    j = tl.arange(0, 32)
    qs = (
        tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0)
        .to(tl.int8, bitcast=True)
        .to(tl.float32)
    )
    tl.store(
        dst_ptr + (b_idx.to(tl.int64) * 32)[:, None] + j[None, :],
        (qs * d[:, None]).to(dst_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@triton.jit
def dequant_iq4_nl_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 18
    d = _f16_le_masked(src_ptr, base, mask)
    j = tl.arange(0, 16)
    qs = tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
    _store_hi_lo(
        dst_ptr,
        b_idx.to(tl.int64) * 32,
        j,
        tl.load(lut_ptr + (qs & 0x0F)) * d[:, None],
        tl.load(lut_ptr + (qs >> 4)) * d[:, None],
        mask,
    )


@triton.jit
def dequant_mxfp4_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 17
    e = tl.load(src_ptr + base, mask=mask, other=0).to(tl.int32)
    bits = tl.where(e < 2, 0x00200000 << tl.minimum(e, 1), tl.maximum(e - 1, 0) << 23)
    d = tl.where(e == 255, 0x7FC00000, bits).to(tl.float32, bitcast=True)
    j = tl.arange(0, 16)
    qs = tl.load(src_ptr + base[:, None] + 1 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
    _store_hi_lo(
        dst_ptr,
        b_idx.to(tl.int64) * 32,
        j,
        tl.load(lut_ptr + (qs & 0x0F)) * d[:, None],
        tl.load(lut_ptr + (qs >> 4)) * d[:, None],
        mask,
    )


@triton.jit
def dequant_f8_e4m3_b32_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
    b_idx = tl.program_id(0) * BLOCK_N + tl.arange(0, BLOCK_N)
    mask = b_idx < n_blocks
    base = b_idx.to(tl.int64) * 33
    e = tl.load(src_ptr + base, mask=mask, other=0).to(tl.int32)
    bits = tl.where(e == 0, 0x00400000, tl.where(e == 255, 0x7FC00000, e << 23))
    d = bits.to(tl.float32, bitcast=True)
    j = tl.arange(0, 32)
    codes = tl.load(src_ptr + base[:, None] + 1 + j[None, :], mask=mask[:, None], other=0).to(
        tl.int32
    )
    tl.store(
        dst_ptr + (b_idx.to(tl.int64) * 32)[:, None] + j[None, :],
        (tl.load(lut_ptr + codes) * d[:, None]).to(dst_ptr.dtype.element_ty),
        mask=mask[:, None],
    )


@triton.jit
def dequant_q4_k_kernel(src_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 144
    d = _f16_le(src_ptr, base)
    dmin = _f16_le(src_ptr, base + 2)
    out_base = bid * 256
    j32 = tl.arange(0, 32)
    for g in tl.static_range(0, 4):
        q_bytes = tl.load(src_ptr + base + 16 + g * 32 + j32).to(tl.int32)
        sc_a, mn_a, sc_b, mn_b = _kquant_scale_min(src_ptr, base, g)
        v_lo = d * sc_a.to(tl.float32) * (q_bytes & 0x0F).to(tl.float32) - dmin * mn_a.to(
            tl.float32
        )
        v_hi = d * sc_b.to(tl.float32) * (q_bytes >> 4).to(tl.float32) - dmin * mn_b.to(tl.float32)
        tl.store(dst_ptr + out_base + g * 64 + j32, v_lo.to(dst_ptr.dtype.element_ty))
        tl.store(dst_ptr + out_base + g * 64 + 32 + j32, v_hi.to(dst_ptr.dtype.element_ty))


@triton.jit
def dequant_q5_k_kernel(src_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 176
    d = _f16_le(src_ptr, base)
    dmin = _f16_le(src_ptr, base + 2)
    out_base = bid * 256
    j32 = tl.arange(0, 32)
    qh = tl.load(src_ptr + base + 16 + j32).to(tl.int32)
    for g in tl.static_range(0, 4):
        q_bytes = tl.load(src_ptr + base + 48 + g * 32 + j32).to(tl.int32)
        sc_a, mn_a, sc_b, mn_b = _kquant_scale_min(src_ptr, base, g)
        q_lo = (q_bytes & 0x0F) | (((qh >> (2 * g)) & 1) << 4)
        q_hi = (q_bytes >> 4) | (((qh >> (2 * g + 1)) & 1) << 4)
        v_lo = d * sc_a.to(tl.float32) * q_lo.to(tl.float32) - dmin * mn_a.to(tl.float32)
        v_hi = d * sc_b.to(tl.float32) * q_hi.to(tl.float32) - dmin * mn_b.to(tl.float32)
        tl.store(dst_ptr + out_base + g * 64 + j32, v_lo.to(dst_ptr.dtype.element_ty))
        tl.store(dst_ptr + out_base + g * 64 + 32 + j32, v_hi.to(dst_ptr.dtype.element_ty))


@triton.jit
def dequant_q3_k_kernel(src_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 110
    d = _f16_le(src_ptr, base + 108)
    out_base = bid * 256
    j32 = tl.arange(0, 32)
    hmask = tl.load(src_ptr + base + j32).to(tl.int32)
    for half in tl.static_range(0, 2):
        qs = tl.load(src_ptr + base + 32 + half * 32 + j32).to(tl.int32)
        for m in tl.static_range(0, 4):
            sb = half * 4 + m
            s_lo = 2 * sb
            s_hi = s_lo + 1
            if s_lo < 8:
                l_lo = tl.load(src_ptr + base + 96 + s_lo).to(tl.int32) & 0x0F
                l_hi = tl.load(src_ptr + base + 96 + s_hi).to(tl.int32) & 0x0F
            else:
                l_lo = (tl.load(src_ptr + base + 96 + (s_lo - 8)).to(tl.int32) >> 4) & 0x0F
                l_hi = (tl.load(src_ptr + base + 96 + (s_hi - 8)).to(tl.int32) >> 4) & 0x0F
            h_lo = (
                tl.load(src_ptr + base + 104 + (s_lo % 4)).to(tl.int32) >> (2 * (s_lo // 4))
            ) & 0x03
            h_hi = (
                tl.load(src_ptr + base + 104 + (s_hi % 4)).to(tl.int32) >> (2 * (s_hi // 4))
            ) & 0x03
            sc = tl.where(
                j32 < 16,
                ((l_lo | (h_lo << 4)) - 32).to(tl.float32),
                ((l_hi | (h_hi << 4)) - 32).to(tl.float32),
            )
            q = (((qs >> (2 * m)) & 3) - ((((hmask >> sb) & 1) ^ 1) << 2)).to(tl.float32)
            tl.store(dst_ptr + out_base + sb * 32 + j32, (d * sc * q).to(dst_ptr.dtype.element_ty))


@triton.jit
def dequant_iq1_m_kernel(src_ptr, grid_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 56
    s0 = _u16_le(src_ptr, base + 48)
    s1 = _u16_le(src_ptr, base + 50)
    s2 = _u16_le(src_ptr, base + 52)
    s3 = _u16_le(src_ptr, base + 54)
    d_bits = ((s0 & 0xF000) >> 12) | ((s1 & 0xF000) >> 8) | ((s2 & 0xF000) >> 4) | (s3 & 0xF000)
    d = d_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
    out_base = bid * 256
    j8 = tl.arange(0, 8)
    for w in tl.static_range(0, 4):
        sw = s0 if w == 0 else (s1 if w == 1 else (s2 if w == 2 else s3))
        for sub in tl.static_range(0, 4):
            sc_idx = w * 4 + sub
            dl = d * (2.0 * ((sw >> (3 * sub)) & 7).to(tl.float32) + 1.0)
            qh_b = tl.load(src_ptr + base + 32 + sc_idx).to(tl.int32)
            qs0 = tl.load(src_ptr + base + 2 * sc_idx).to(tl.int32)
            qs1 = tl.load(src_ptr + base + 2 * sc_idx + 1).to(tl.int32)
            g0 = qs0 | ((qh_b & 7) << 8)
            v0 = dl * (
                tl.load(grid_ptr + g0.to(tl.int64) * 8 + j8)
                + tl.where((qh_b & 8) == 0, 0.125, -0.125)
            )
            tl.store(dst_ptr + out_base + sc_idx * 16 + j8, v0.to(dst_ptr.dtype.element_ty))
            g1 = qs1 | (((qh_b >> 4) & 7) << 8)
            v1 = dl * (
                tl.load(grid_ptr + g1.to(tl.int64) * 8 + j8)
                + tl.where(((qh_b >> 4) & 8) == 0, 0.125, -0.125)
            )
            tl.store(dst_ptr + out_base + sc_idx * 16 + 8 + j8, v1.to(dst_ptr.dtype.element_ty))


@triton.jit
def dequant_iq2_xs_kernel(src_ptr, grid_ptr, ksigns_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 74
    d = _f16_le(src_ptr, base)
    out_base = bid * 256
    j8 = tl.arange(0, 8)
    for ib in tl.static_range(0, 16):
        sc_b = tl.load(src_ptr + base + 66 + (ib // 2)).to(tl.int32)
        db = d * (0.5 + ((sc_b >> ((ib & 1) * 4)) & 0x0F).to(tl.float32)) * 0.25
        for l_idx in tl.static_range(0, 2):
            q16 = _u16_le(src_ptr, base + 2 + (ib * 2 + l_idx) * 2)
            s_byte = tl.load(ksigns_ptr + (q16 >> 9)).to(tl.int32)
            signs = tl.where(((s_byte >> j8) & 1) == 0, 1.0, -1.0)
            vals = db * tl.load(grid_ptr + (q16 & 511).to(tl.int64) * 8 + j8) * signs
            tl.store(
                dst_ptr + out_base + ib * 16 + l_idx * 8 + j8, vals.to(dst_ptr.dtype.element_ty)
            )


@triton.jit
def dequant_q6_k_kernel(src_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 210
    d = _f16_le(src_ptr, base + 208)
    out_base = bid * 256
    j32 = tl.arange(0, 32)
    is_hi = j32 // 16
    for half in tl.static_range(0, 2):
        ql_off = base + half * 64
        qh_off = base + 128 + half * 32
        sc_off = base + 192 + half * 8
        ql0 = tl.load(src_ptr + ql_off + j32).to(tl.int32)
        ql1 = tl.load(src_ptr + ql_off + 32 + j32).to(tl.int32)
        qh = tl.load(src_ptr + qh_off + j32).to(tl.int32)
        hb = out_base + half * 128
        for k in tl.static_range(0, 4):
            ql = ql0 if (k % 2 == 0) else ql1
            qn = (ql & 0x0F) if (k < 2) else (ql >> 4)
            q = (qn | (((qh >> (2 * k)) & 0x03) << 4)) - 32
            sc = tl.load(src_ptr + sc_off + 2 * k + is_hi).to(tl.int8, bitcast=True).to(tl.float32)
            tl.store(
                dst_ptr + hb + k * 32 + j32,
                (d * sc * q.to(tl.float32)).to(dst_ptr.dtype.element_ty),
            )


@triton.jit
def dequant_iq4_xs_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 136
    d = _f16_le(src_ptr, base)
    scales_h = _u16_le(src_ptr, base + 2)
    out_base = bid * 256
    j16 = tl.arange(0, 16)
    for ib in tl.static_range(0, 8):
        sl = (tl.load(src_ptr + base + 4 + (ib // 2)).to(tl.int32) >> ((ib & 1) * 4)) & 0x0F
        sh = (scales_h >> (2 * ib)) & 0x03
        dl = d * ((sl | (sh << 4)) - 32).to(tl.float32)
        qs = tl.load(src_ptr + base + 8 + ib * 16 + j16).to(tl.int32)
        tl.store(
            dst_ptr + out_base + ib * 32 + j16,
            (tl.load(lut_ptr + (qs & 0x0F)) * dl).to(dst_ptr.dtype.element_ty),
        )
        tl.store(
            dst_ptr + out_base + ib * 32 + 16 + j16,
            (tl.load(lut_ptr + (qs >> 4)) * dl).to(dst_ptr.dtype.element_ty),
        )


@triton.jit
def dequant_iq1_s_kernel(src_ptr, grid_ptr, dst_ptr, n_blocks):
    bid = tl.program_id(0).to(tl.int64)
    if bid >= n_blocks:
        return
    base = bid * 50
    d = _f16_le(src_ptr, base)
    out_base = bid * 256
    j8 = tl.arange(0, 8)
    for ib in tl.static_range(0, 8):
        qh = _u16_le(src_ptr, base + 34 + ib * 2)
        dl = d * (2.0 * ((qh >> 12) & 7).to(tl.float32) + 1.0)
        delta = tl.where((qh & 0x8000) == 0, 0.125, -0.125)
        for l_idx in tl.static_range(0, 4):
            qs_b = tl.load(src_ptr + base + 2 + ib * 4 + l_idx).to(tl.int32)
            g_idx = qs_b | (((qh >> (3 * l_idx)) & 7) << 8)
            vals = dl * (tl.load(grid_ptr + g_idx.to(tl.int64) * 8 + j8) + delta)
            tl.store(
                dst_ptr + out_base + ib * 32 + l_idx * 8 + j8, vals.to(dst_ptr.dtype.element_ty)
            )


@triton.jit
def gemv_q4_0_kernel(x_ptr, w_ptr, out_ptr, M, N, K, stride_xm, stride_om, BLOCK_M: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    m_idx = tl.arange(0, BLOCK_M)
    mask_m = m_idx < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    n_blocks_k = K // 32
    row_base = n * n_blocks_k * 18
    j16 = tl.arange(0, 16)
    for kb in range(n_blocks_k):
        b_off = row_base + kb * 18
        d = _f16_le(w_ptr, b_off)
        qs = tl.load(w_ptr + b_off + 2 + j16).to(tl.int32)
        w_lo = ((qs & 0x0F) - 8).to(tl.float32) * d
        w_hi = ((qs >> 4) - 8).to(tl.float32) * d
        x_base = m_idx.to(tl.int64)[:, None] * stride_xm + kb * 32
        x_lo = tl.load(x_ptr + x_base + j16[None, :], mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        x_hi = tl.load(x_ptr + x_base + 16 + j16[None, :], mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        acc += tl.sum(x_lo * w_lo[None, :] + x_hi * w_hi[None, :], axis=1)
    tl.store(
        out_ptr + m_idx.to(tl.int64) * stride_om + n,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m,
    )


@triton.jit
def gemv_q8_0_kernel(x_ptr, w_ptr, out_ptr, M, N, K, stride_xm, stride_om, BLOCK_M: tl.constexpr):
    n = tl.program_id(0).to(tl.int64)
    if n >= N:
        return
    m_idx = tl.arange(0, BLOCK_M)
    mask_m = m_idx < M
    acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
    n_blocks_k = K // 32
    row_base = n * n_blocks_k * 34
    j32 = tl.arange(0, 32)
    for kb in range(n_blocks_k):
        b_off = row_base + kb * 34
        d = _f16_le(w_ptr, b_off)
        w_val = tl.load(w_ptr + b_off + 2 + j32).to(tl.int8, bitcast=True).to(tl.float32) * d
        x_base = m_idx.to(tl.int64)[:, None] * stride_xm + kb * 32
        x_val = tl.load(x_ptr + x_base + j32[None, :], mask=mask_m[:, None], other=0.0).to(
            tl.float32
        )
        acc += tl.sum(x_val * w_val[None, :], axis=1)
    tl.store(
        out_ptr + m_idx.to(tl.int64) * stride_om + n,
        acc.to(out_ptr.dtype.element_ty),
        mask=mask_m,
    )
