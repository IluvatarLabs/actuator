"""Triton kernels for the gated MLP's activation product, one launch each way."""

import triton
import triton.language as tl
from triton.language.extra.libdevice import tanh

BLOCK = 1024


@triton.jit
def act_mul_forward(e_ptr, u_ptr, h_ptr, n, GELU: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    e = tl.load(e_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    f = (
        0.5 * e * (1.0 + tanh(0.7978845608028654 * (e + 0.044715 * (e * e * e))))
        if GELU
        else e * tl.sigmoid(e)
    )
    f = f.to(h_ptr.dtype.element_ty).to(tl.float32)
    tl.store(h_ptr + offsets, (f * u).to(h_ptr.dtype.element_ty), mask=mask)


@triton.jit
def act_mul_backward(dh_ptr, e_ptr, u_ptr, n, GELU: tl.constexpr, BLOCK: tl.constexpr):
    offsets = tl.program_id(0).to(tl.int64) * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    dh = tl.load(dh_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    e = tl.load(e_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(u_ptr + offsets, mask=mask, other=0.0).to(tl.float32)
    if GELU:
        t = tanh(0.7978845608028654 * (e + 0.044715 * (e * e * e)))
        f = (0.5 * e * (1.0 + t)).to(dh_ptr.dtype.element_ty).to(tl.float32)
        slope = 0.5 * (1.0 + t) + 0.5 * e * (1.0 - t * t) * 0.7978845608028654 * (
            1.0 + 3.0 * 0.044715 * e * e
        )
        de = dh * u * slope
    else:
        sigma = tl.sigmoid(e)
        f = (e * sigma).to(dh_ptr.dtype.element_ty).to(tl.float32)
        de = dh * u * sigma * (1.0 + e * (1.0 - sigma))
    tl.store(dh_ptr + offsets, (f * u).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(e_ptr + offsets, (dh * f).to(dh_ptr.dtype.element_ty), mask=mask)
    tl.store(u_ptr + offsets, de.to(dh_ptr.dtype.element_ty), mask=mask)
