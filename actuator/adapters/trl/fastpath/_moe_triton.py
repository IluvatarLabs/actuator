"""Triton kernels for products with stacks of experts, MXFP4 packed or dense."""

from __future__ import annotations

import triton
import triton.language as tl


@triton.jit
def code_bits(nibble):
    # An e2m1 code (sign, two exponent bits, one mantissa bit) as the bits of the same
    # value in bfloat16: exponent field moved up by 126; the code for 0.5, whose exponent
    # field is 0, written as 0.5 (0x3F00); zero as zero; the sign in the top bit.
    magnitude = nibble & 7
    bits = tl.where(magnitude > 1, (magnitude << 6) + 16128, magnitude * 16128)
    return (bits | ((nibble & 8) << 12)).to(tl.uint16).to(tl.bfloat16, bitcast=True)


@triton.jit
def decode(packed, exponent, ROWS: tl.constexpr, COLS: tl.constexpr):
    # packed: (ROWS, COLS // 2) bytes, exponent: (ROWS, COLS // 32) e8m0 scales, both
    # int32. Value 2j of a row is byte j's low half, 2j + 1 its high half; each 32 values
    # share a scale, 2 ** (scale - 127), applied as 2 ** (clamped - 127) and an exact
    # 0.5 or 2 for the scales 0 and 255.
    values = tl.join(code_bits(packed & 15), code_bits(packed >> 4))
    values = tl.reshape(values, (ROWS, COLS // 32, 32))
    clamped = tl.minimum(tl.maximum(exponent, 1), 254)
    factor = (clamped << 7).to(tl.uint16).to(tl.bfloat16, bitcast=True)
    edge = tl.where(exponent == 0, 0.5, tl.where(exponent == 255, 2.0, 1.0))
    values = values * factor[:, :, None] * edge.to(tl.bfloat16)[:, :, None]
    return tl.reshape(values, (ROWS, COLS))


@triton.jit
def decode_asm(packed, scale):
    # Inline-PTX bf16x2 FMA decode on sm_80+ CUDA (mxfp4_gemm.py:67-121): packed and scale
    # arrive as uint8; 4 consecutive bytes share one scale and pack into one 32-bit lane.
    R: tl.constexpr = packed.shape[0]
    CB: tl.constexpr = packed.shape[1]
    CG: tl.constexpr = scale.shape[1]
    sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
    lo, hi = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 t, u, s, f, g, z;
        and.b32 s, $5, 0xFF;
        min.u32 f, s, 128;
        add.u32 f, f, 126;
        shl.b32 f, f, 7;
        prmt.b32 f, f, 0, 0x1010;
        max.u32 g, s, 128;
        sub.u32 g, g, 1;
        shl.b32 g, g, 7;
        prmt.b32 g, g, 0, 0x1010;
        mov.b32 z, 0x80008000;
        prmt.b32 t, $4, 0, 0x4140;
        and.b32 u, t, 0x00070007;
        shl.b32 u, u, 6;
        and.b32 $0, t, 0x00080008;
        shl.b32 $0, $0, 12;
        or.b32 $0, $0, u;
        fma.rn.bf16x2 $0, $0, f, z;
        fma.rn.bf16x2 $0, $0, g, z;
        and.b32 u, t, 0x00700070;
        shl.b32 u, u, 2;
        and.b32 $2, t, 0x00800080;
        shl.b32 $2, $2, 8;
        or.b32 $2, $2, u;
        fma.rn.bf16x2 $2, $2, f, z;
        fma.rn.bf16x2 $2, $2, g, z;
        prmt.b32 t, $4, 0, 0x4342;
        and.b32 u, t, 0x00070007;
        shl.b32 u, u, 6;
        and.b32 $1, t, 0x00080008;
        shl.b32 $1, $1, 12;
        or.b32 $1, $1, u;
        fma.rn.bf16x2 $1, $1, f, z;
        fma.rn.bf16x2 $1, $1, g, z;
        and.b32 u, t, 0x00700070;
        shl.b32 u, u, 2;
        and.b32 $3, t, 0x00800080;
        shl.b32 $3, $3, 8;
        or.b32 $3, $3, u;
        fma.rn.bf16x2 $3, $3, f, z;
        fma.rn.bf16x2 $3, $3, g, z;
        }
        """,
        constraints="=r,=r,=r,=r,r,r",
        args=[packed, sc],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=4,
    )
    return tl.reshape(tl.join(lo, hi), (R, CB * 2))


@triton.jit
def decode_cvt(packed, scale):
    # Blackwell hardware convert (PTX 9.2 cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0,
    # mxfp4_gemm.py:124-173): scale 255 decodes at 254 and doubles to match 2^128.
    R: tl.constexpr = packed.shape[0]
    CB: tl.constexpr = packed.shape[1]
    CG: tl.constexpr = scale.shape[1]
    sc = tl.reshape(tl.broadcast_to(scale[:, :, None], (R, CG, 16)), (R, CB))
    lo, hi = tl.inline_asm_elementwise(
        asm="""
        {
        .reg .b32 s, t1, t2, t3, c0, c1, c2, c3, z, two;
        .reg .b16 s2, h0, h1, h2, h3;
        .reg .b8 q0, q1, q2, q3;
        .reg .pred p;
        and.b32 s, $5, 0xFF;
        setp.eq.u32 p, s, 255;
        min.u32 s, s, 254;
        prmt.b32 s, s, 0, 0x0000;
        cvt.u16.u32 s2, s;
        shr.b32 t1, $4, 8;
        shr.b32 t2, $4, 16;
        shr.b32 t3, $4, 24;
        cvt.u16.u32 h0, $4;
        cvt.u16.u32 h1, t1;
        cvt.u16.u32 h2, t2;
        cvt.u16.u32 h3, t3;
        cvt.u8.u16 q0, h0;
        cvt.u8.u16 q1, h1;
        cvt.u8.u16 q2, h2;
        cvt.u8.u16 q3, h3;
        cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c0, q0, s2;
        cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c1, q1, s2;
        cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c2, q2, s2;
        cvt.rn.bf16x2.e2m1x2.scaled::n2::ue8m0 c3, q3, s2;
        prmt.b32 $0, c0, c1, 0x5410;
        prmt.b32 $2, c0, c1, 0x7632;
        prmt.b32 $1, c2, c3, 0x5410;
        prmt.b32 $3, c2, c3, 0x7632;
        mov.b32 z, 0x80008000;
        mov.b32 two, 0x40004000;
        @p fma.rn.bf16x2 $0, $0, two, z;
        @p fma.rn.bf16x2 $1, $1, two, z;
        @p fma.rn.bf16x2 $2, $2, two, z;
        @p fma.rn.bf16x2 $3, $3, two, z;
        }
        """,
        constraints="=r,=r,=r,=r,r,r",
        args=[packed, sc],
        dtype=(tl.bfloat16, tl.bfloat16),
        is_pure=True,
        pack=4,
    )
    return tl.reshape(tl.join(lo, hi), (R, CB * 2))


@triton.jit
def probe_decode(blocks_ptr, scales_ptr, out_ptr, MODE: tl.constexpr):
    r = tl.program_id(0) * 64 + tl.arange(0, 64)
    packed = tl.load(blocks_ptr + r[:, None] * 16 + tl.arange(0, 16)[None, :])
    scale = tl.load(scales_ptr + r[:, None] + tl.arange(0, 1)[None, :])
    if MODE == 2:
        w = decode_cvt(packed, scale)
    elif MODE == 1:
        w = decode_asm(packed, scale)
    else:
        w = decode(packed.to(tl.int32), scale.to(tl.int32), 64, 32)
    tl.store(out_ptr + r[:, None] * 32 + tl.arange(0, 32)[None, :], w)


@triton.jit
def grouped(
    x,
    blocks,
    scales,
    out,
    counts,
    sizes,
    strides,
    TILE: tl.constexpr,
    TRANSPOSE: tl.constexpr,
    DECODE: tl.constexpr,
):
    E, R, G, K, N = sizes
    stride_x, stride_out = strides
    EXPERTS: tl.constexpr = TILE[0]
    BLOCK_M: tl.constexpr = TILE[1]
    BLOCK_N: tl.constexpr = TILE[2]
    BLOCK_K: tl.constexpr = TILE[3]
    # This program's expert and tile of rows, from the counts: tiles are numbered expert
    # after expert, ceil(count / BLOCK_M) each; a program past the last tile returns.
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert_ids = tl.arange(0, EXPERTS)
    rows = tl.load(counts + expert_ids, mask=expert_ids < E, other=0)
    tiles = (rows + BLOCK_M - 1) // BLOCK_M
    tiles_end = tl.cumsum(tiles, 0)
    e = tl.sum((tiles_end <= pid_m).to(tl.int32), 0)
    if e >= E:
        return
    mine = expert_ids == e
    row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
    row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
    tile_start = tl.sum(tl.where(mine, tiles_end - tiles, 0), 0)
    offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < row_end
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    x_rows = x + offs_m.to(tl.int64)[:, None] * stride_x
    first_row = e.to(tl.int64) * R
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    if TRANSPOSE:
        # out[m, n] = sum_k x[m, k] P[e, n, k]: K = 32 G inputs, N = R outputs; the tile's
        # packed rows are its outputs.
        packed_rows = first_row + offs_n
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            a = tl.load(
                x_rows + offs_k[None, :],
                mask=mask_m[:, None] & (offs_k[None, :] < K),
                other=0.0,
            )
            offs_b = k0 // 2 + tl.arange(0, BLOCK_K // 2)
            packed = tl.load(
                blocks + packed_rows[:, None] * (G * 16) + offs_b[None, :],
                mask=mask_n[:, None] & (offs_b[None, :] < G * 16),
                other=0,
            )
            offs_g = k0 // 32 + tl.arange(0, BLOCK_K // 32)
            exponent = tl.load(
                scales + packed_rows[:, None] * G + offs_g[None, :],
                mask=mask_n[:, None] & (offs_g[None, :] < G),
                other=127,
            )
            if DECODE == 2:
                weights = decode_cvt(packed, exponent)
            elif DECODE == 1:
                weights = decode_asm(packed, exponent)
            else:
                weights = decode(packed.to(tl.int32), exponent.to(tl.int32), BLOCK_N, BLOCK_K)
            acc = tl.dot(a, tl.trans(weights), acc)
    else:
        # out[m, c] = sum_r x[m, r] P[e, r, c]: K = R, N = 32 G; the tile's packed rows are
        # the reduction's.
        offs_b = pid_n * (BLOCK_N // 2) + tl.arange(0, BLOCK_N // 2)
        offs_g = pid_n * (BLOCK_N // 32) + tl.arange(0, BLOCK_N // 32)
        for k0 in range(0, K, BLOCK_K):
            offs_k = k0 + tl.arange(0, BLOCK_K)
            mask_k = offs_k < K
            a = tl.load(x_rows + offs_k[None, :], mask=mask_m[:, None] & mask_k[None, :], other=0.0)
            packed_rows = first_row + offs_k
            packed = tl.load(
                blocks + packed_rows[:, None] * (G * 16) + offs_b[None, :],
                mask=mask_k[:, None] & (offs_b[None, :] < G * 16),
                other=0,
            )
            exponent = tl.load(
                scales + packed_rows[:, None] * G + offs_g[None, :],
                mask=mask_k[:, None] & (offs_g[None, :] < G),
                other=127,
            )
            if DECODE > 0:
                weights = decode_asm(packed, exponent)
            else:
                weights = decode(packed.to(tl.int32), exponent.to(tl.int32), BLOCK_K, BLOCK_N)
            acc = tl.dot(a, weights, acc)
    out_at = out + offs_m.to(tl.int64)[:, None] * stride_out + offs_n[None, :]
    tl.store(out_at, acc.to(out.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def grouped_gemm(a_ptr, b_ptr, c_ptr, counts_ptr, sizes, strides, TILE: tl.constexpr):
    E, K, N = sizes
    stride_am, stride_ak, stride_be, stride_bk, stride_bn, stride_cm = strides
    EXPERTS: tl.constexpr = TILE[0]
    BLOCK_M: tl.constexpr = TILE[1]
    BLOCK_N: tl.constexpr = TILE[2]
    BLOCK_K: tl.constexpr = TILE[3]
    pid_m = tl.program_id(0)
    pid_n = tl.program_id(1)
    expert_ids = tl.arange(0, EXPERTS)
    rows = tl.load(counts_ptr + expert_ids, mask=expert_ids < E, other=0)
    tiles = (rows + BLOCK_M - 1) // BLOCK_M
    tiles_end = tl.cumsum(tiles, 0)
    e = tl.sum((tiles_end <= pid_m).to(tl.int32), 0)
    if e >= E:
        return
    mine = expert_ids == e
    row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
    row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
    tile_start = tl.sum(tl.where(mine, tiles_end - tiles, 0), 0)
    offs_m = row_start + (pid_m - tile_start) * BLOCK_M + tl.arange(0, BLOCK_M)
    mask_m = offs_m < row_end
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_n = offs_n < N
    offs_m64 = offs_m.to(tl.int64)
    b_base = b_ptr + e.to(tl.int64) * stride_be
    acc = tl.zeros((BLOCK_M, BLOCK_N), dtype=tl.float32)
    for k0 in range(0, K, BLOCK_K):
        offs_k = k0 + tl.arange(0, BLOCK_K)
        mask_k = offs_k < K
        a = tl.load(
            a_ptr + offs_m64[:, None] * stride_am + offs_k[None, :] * stride_ak,
            mask=mask_m[:, None] & mask_k[None, :],
            other=0.0,
        )
        b = tl.load(
            b_base + offs_k[:, None] * stride_bk + offs_n[None, :] * stride_bn,
            mask=mask_k[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc = tl.dot(a, b, acc)
    out_at = c_ptr + offs_m64[:, None] * stride_cm + offs_n[None, :]
    tl.store(out_at, acc.to(c_ptr.dtype.element_ty), mask=mask_m[:, None] & mask_n[None, :])


@triton.jit
def grouped_wgrad(x_ptr, g_ptr, dw_ptr, counts_ptr, sizes, strides, TILE: tl.constexpr):
    E, K, N = sizes
    stride_xm = strides[0]
    stride_gm = strides[1]
    stride_de = strides[2]
    stride_dk = strides[3]
    stride_dn = strides[4]
    EXPERTS: tl.constexpr = TILE[0]
    BLOCK_M: tl.constexpr = TILE[1]
    BLOCK_N: tl.constexpr = TILE[2]
    BLOCK_K: tl.constexpr = TILE[3]
    # dw[e, k, n] = sum_{m in expert e} x[m, k] * g[m, n]; zero for an empty expert.
    e = tl.program_id(0)
    pid_k = tl.program_id(1)
    pid_n = tl.program_id(2)
    expert_ids = tl.arange(0, EXPERTS)
    rows = tl.load(counts_ptr + expert_ids, mask=expert_ids < E, other=0)
    mine = expert_ids == e
    row_end = tl.sum(tl.where(mine, tl.cumsum(rows, 0), 0), 0)
    row_start = row_end - tl.sum(tl.where(mine, rows, 0), 0)
    offs_k = pid_k * BLOCK_K + tl.arange(0, BLOCK_K)
    offs_n = pid_n * BLOCK_N + tl.arange(0, BLOCK_N)
    mask_k = offs_k < K
    mask_n = offs_n < N
    acc = tl.zeros((BLOCK_K, BLOCK_N), dtype=tl.float32)
    for m0 in range(row_start, row_end, BLOCK_M):
        offs_m = m0 + tl.arange(0, BLOCK_M)
        mask_m = offs_m < row_end
        offs_m64 = offs_m.to(tl.int64)
        x = tl.load(
            x_ptr + offs_m64[None, :] * stride_xm + offs_k[:, None],
            mask=mask_k[:, None] & mask_m[None, :],
            other=0.0,
        )
        g = tl.load(
            g_ptr + offs_m64[:, None] * stride_gm + offs_n[None, :],
            mask=mask_m[:, None] & mask_n[None, :],
            other=0.0,
        )
        acc = tl.dot(x, g, acc)
    dw_at = (
        dw_ptr
        + e.to(tl.int64) * stride_de
        + offs_k[:, None] * stride_dk
        + offs_n[None, :] * stride_dn
    )
    tl.store(dw_at, acc.to(dw_ptr.dtype.element_ty), mask=mask_k[:, None] & mask_n[None, :])
