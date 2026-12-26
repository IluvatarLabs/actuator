"""Triton seed kernels, read as text (never imported) by ``synthesize.kernel_source``, which cuts one
marked section, renames its function to ``run_kernel``, and sets the constants below per variant."""

import torch
import triton
import triton.language as tl

NUM_WARPS = 4
NUM_STAGES = 1
BLOCK_SIZE = 1024
ROWS = 1
EVICT = ""


def _launch(knobs):
    return {
        "num_warps": int(knobs.get("num_warps", NUM_WARPS)),
        "num_stages": int(knobs.get("num_stages", NUM_STAGES)),
    }


# kernel: rmsnorm
@triton.jit
def _rmsnorm(xp, wp, op, s, M, N, eps, B: tl.constexpr, R: tl.constexpr, E: tl.constexpr):
    r0 = tl.program_id(0) * R
    c = tl.arange(0, B)
    m = c < N
    w = tl.load(wp + c, mask=m, other=0.0).to(tl.float32)
    for i in range(R):
        r = r0 + i
        if r < M:
            x = tl.load(xp + r * s + c, mask=m, other=0.0, eviction_policy=E).to(tl.float32)
            inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)
            y = (x * inv).to(op.dtype.element_ty).to(tl.float32) * w
            tl.store(op + r * s + c, y.to(op.dtype.element_ty), mask=m)


def rmsnorm(x, weight, eps=1e-6, **kw):
    x2 = x.contiguous().view(-1, x.shape[-1])
    out = torch.empty_like(x2)
    rows, n = x2.shape
    w = weight.contiguous()
    fixed = {"B": triton.next_power_of_2(n), "R": ROWS, "E": EVICT}
    _rmsnorm[(triton.cdiv(rows, ROWS),)](
        x2, w, out, x2.stride(0), rows, n, float(eps), **fixed, **_launch(kw)
    )
    return out.view(x.shape)


# kernel: rmsnorm:aten
def rmsnorm_aten(x, weight, eps=1e-6, **kw):
    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, float(eps))


# kernel: layernorm
@triton.jit
def _layernorm(xp, wp, bp, op, s, N, eps, B: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, B)
    m = c < N
    x = tl.load(xp + r * s + c, mask=m, other=0.0).to(tl.float32)
    d = tl.where(m, x - tl.sum(x, axis=0) / N, 0.0)
    inv = tl.rsqrt(tl.sum(d * d, axis=0) / N + eps)
    w = tl.load(wp + c, mask=m, other=0.0).to(tl.float32)
    b = tl.load(bp + c, mask=m, other=0.0).to(tl.float32)
    tl.store(op + r * s + c, (d * inv * w + b).to(op.dtype.element_ty), mask=m)


def layernorm(x, weight, bias, eps=1e-5, **kw):
    x2 = x.contiguous().view(-1, x.shape[-1])
    out = torch.empty_like(x2)
    rows, n = x2.shape
    w = weight.contiguous()
    b = bias.contiguous()
    block = triton.next_power_of_2(n)
    _layernorm[(rows,)](x2, w, b, out, x2.stride(0), n, float(eps), B=block, **_launch(kw))
    return out.view(x.shape)


# kernel: softmax
@triton.jit
def _softmax(xp, op, s, N, B: tl.constexpr):
    r = tl.program_id(0)
    c = tl.arange(0, B)
    m = c < N
    x = tl.load(xp + r * s + c, mask=m, other=-float("inf")).to(tl.float32)
    ex = tl.exp(x - tl.max(x, axis=0))
    tl.store(op + r * s + c, (ex / tl.sum(ex, axis=0)).to(op.dtype.element_ty), mask=m)


def softmax(x, **kw):
    x2 = x.contiguous().view(-1, x.shape[-1])
    out = torch.empty_like(x2)
    rows, n = x2.shape
    _softmax[(rows,)](x2, out, x2.stride(0), n, B=triton.next_power_of_2(n), **_launch(kw))
    return out.view(x.shape)


# kernel: silu_mul
@triton.jit
def _silu_mul(gp, up, op, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    g = tl.load(gp + i, mask=m, other=0.0).to(tl.float32)
    u = tl.load(up + i, mask=m, other=0.0).to(tl.float32)
    y = (g * tl.sigmoid(g)).to(op.dtype.element_ty).to(tl.float32) * u
    tl.store(op + i, y.to(op.dtype.element_ty), mask=m)


def silu_mul(gate, up, **kw):
    g = gate.contiguous()
    out = torch.empty_like(g)
    n = g.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    _silu_mul[grid](g, up.contiguous(), out, n, B=BLOCK_SIZE, **_launch(kw))
    return out


# kernel: gelu_tanh
@triton.jit
def _gelu_tanh(xp, op, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    x = tl.load(xp + i, mask=m, other=0.0).to(tl.float32)
    t = 0.7978845608028654 * (x + 0.044715 * x * x * x)
    e2 = tl.exp(2.0 * tl.minimum(tl.maximum(t, -20.0), 20.0))
    y = 0.5 * x * (1.0 + (e2 - 1.0) / (e2 + 1.0))
    tl.store(op + i, y.to(op.dtype.element_ty), mask=m)


def gelu_tanh(x, **kw):
    xc = x.contiguous()
    out = torch.empty_like(xc)
    n = xc.numel()
    _gelu_tanh[(triton.cdiv(n, BLOCK_SIZE),)](xc, out, n, B=BLOCK_SIZE, **_launch(kw))
    return out


# kernel: scale_add
@triton.jit
def _scale_add(xp, yp, op, a, b, n, B: tl.constexpr):
    i = tl.program_id(0) * B + tl.arange(0, B)
    m = i < n
    x = tl.load(xp + i, mask=m, other=0.0).to(tl.float32)
    y = tl.load(yp + i, mask=m, other=0.0).to(tl.float32)
    tl.store(op + i, (a * x + b * y).to(op.dtype.element_ty), mask=m)


def scale_add(x, y, alpha=0.5, beta=1.0, **kw):
    xc = x.contiguous()
    out = torch.empty_like(xc)
    n = xc.numel()
    grid = (triton.cdiv(n, BLOCK_SIZE),)
    ab = (float(alpha), float(beta))
    _scale_add[grid](xc, y.contiguous(), out, *ab, n, B=BLOCK_SIZE, **_launch(kw))
    return out
