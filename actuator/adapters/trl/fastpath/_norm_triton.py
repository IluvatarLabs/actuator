"""Triton kernels for RMSNorm, one launch each way."""

import triton
import triton.language as tl


@triton.jit
def rms_norm_forward(
    x_ptr,
    w_ptr,
    y_ptr,
    eps,
    WIDTH: tl.constexpr,
    BLOCK: tl.constexpr,
    OFFSET: tl.constexpr,
    FIRST: tl.constexpr,
):
    cols = tl.arange(0, BLOCK)
    live = cols < WIDTH
    at = tl.program_id(0).to(tl.int64) * WIDTH + cols
    x = tl.load(x_ptr + at, mask=live, other=0.0)
    xf = x.to(tl.float32)
    n = xf * tl.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / WIDTH) + eps)
    if FIRST:
        n = n.to(x.dtype).to(tl.float32)
    w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
    if OFFSET != 0.0:
        w = w + OFFSET
    tl.store(y_ptr + at, (w * n).to(y_ptr.dtype.element_ty), mask=live)


@triton.jit(do_not_specialize=["rows"])
def rms_norm_backward(
    dy_ptr,
    x_ptr,
    w_ptr,
    dx_ptr,
    dw_ptr,
    rows,
    eps,
    SHAPE: tl.constexpr,
    HOW: tl.constexpr,
    WEIGHT_GRAD: tl.constexpr,
):
    WIDTH: tl.constexpr = SHAPE[0]
    BLOCK: tl.constexpr = SHAPE[1]
    OFFSET: tl.constexpr = HOW[0]
    FIRST: tl.constexpr = HOW[1]
    cols = tl.arange(0, BLOCK)
    live = cols < WIDTH
    w = tl.load(w_ptr + cols, mask=live, other=0.0).to(tl.float32)
    if OFFSET != 0.0:
        w = w + OFFSET
    dw = tl.zeros((BLOCK,), dtype=tl.float32)
    for row in tl.range(tl.program_id(0), rows, tl.num_programs(0)):
        at = row.to(tl.int64) * WIDTH + cols
        x = tl.load(x_ptr + at, mask=live, other=0.0)
        xf = x.to(tl.float32)
        dy = tl.load(dy_ptr + at, mask=live, other=0.0).to(tl.float32)
        r = tl.rsqrt(tl.sum(xf * xf, axis=0) * (1.0 / WIDTH) + eps)
        n = xf * r
        g = dy * w
        dx = r * (g - n * (tl.sum(g * n, axis=0) * (1.0 / WIDTH)))
        tl.store(dx_ptr + at, dx.to(dx_ptr.dtype.element_ty), mask=live)
        if WEIGHT_GRAD:
            if FIRST:
                dw += dy * n.to(x.dtype).to(tl.float32)
            else:
                dw += dy * n
    if WEIGHT_GRAD:
        tl.store(dw_ptr + tl.program_id(0) * WIDTH + cols, dw, mask=live)
