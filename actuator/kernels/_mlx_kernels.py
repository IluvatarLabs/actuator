"""MLX kernel sources, read as text (never imported): ``kernel_source`` cuts one marked section and
renames its function to ``run_kernel``. ``family`` is the trusted reference; ``family:tag`` a seed."""

import math

import mlx.core as mx


# kernel: dequantize_g64
def dequantize_g64(qweight, scales, **kwargs):
    o, i = qweight.shape
    groups = qweight.astype(scales.dtype).reshape(o, i // 64, 64)
    return (groups * mx.expand_dims(scales, axis=-1)).reshape(o, i)


# kernel: quantize_g64
def quantize_g64(weight, **kwargs):
    o, i = weight.shape
    g = weight.astype(mx.float32).reshape(o, i // 64, 64)
    sc = mx.maximum(mx.max(mx.abs(g), axis=-1, keepdims=True), 1e-6) / 127.0
    q = mx.clip(mx.round(g / sc), -127.0, 127.0).reshape(o, i).astype(mx.int8)
    return q, mx.squeeze(sc, axis=-1).astype(weight.dtype)


# kernel: topk8
def topk8(logits, **kwargs):
    xf = logits.astype(mx.float32)
    idx = mx.argsort(-xf, axis=-1)[..., :8]
    w = mx.softmax(mx.take_along_axis(xf, idx, axis=-1), axis=-1)
    return w.astype(logits.dtype), idx.astype(mx.int32)


# kernel: kv_append
def kv_append(kv_cache, new_kv, slot_indices, **kwargs):
    out = mx.array(kv_cache)
    out[slot_indices] = new_kv
    return out


# kernel: gemv
def gemv(x, weight, **kwargs):
    return mx.matmul(x, mx.swapaxes(weight, -1, -2))


# kernel: gemm
def gemm(a, b, **kwargs):
    return mx.matmul(a, b)


# kernel: softmax
def softmax(x, **kwargs):
    return mx.softmax(x.astype(mx.float32), axis=-1).astype(x.dtype)


# kernel: rope
def rope(x, cos, sin, **kwargs):
    x1, x2 = mx.split(x, 2, axis=-1)
    return mx.concatenate([x1 * cos - x2 * sin, x2 * cos + x1 * sin], axis=-1)


# kernel: causal_attn
def causal_attn(q, k, v, **kwargs):
    kf = mx.swapaxes(k.astype(mx.float32), -1, -2)
    sc = mx.matmul(q.astype(mx.float32), kf) / math.sqrt(float(q.shape[-1]))
    m = mx.triu(mx.full((q.shape[-2], k.shape[-2]), -1e9, dtype=mx.float32), k=1)
    return mx.matmul(mx.softmax(sc + m, axis=-1), v.astype(mx.float32)).astype(q.dtype)


# kernel: gelu_tanh
def gelu_tanh(x, **kwargs):
    xf = x.astype(mx.float32)
    inner = math.sqrt(2.0 / math.pi) * (xf + 0.044715 * xf * xf * xf)
    return (0.5 * xf * (1.0 + mx.tanh(inner))).astype(x.dtype)


# kernel: scale_add
def scale_add(x, y, alpha=0.5, beta=1.0, **kwargs):
    return (float(alpha) * x + float(beta) * y).astype(x.dtype)


# kernel: silu_mul
def silu_mul(gate, up, **kwargs):
    gf = gate.astype(mx.float32)
    return ((gf * mx.sigmoid(gf)) * up.astype(mx.float32)).astype(gate.dtype)


# kernel: vec_dot
def vec_dot(a, b, **kwargs):
    return mx.sum(a.astype(mx.float32) * b.astype(mx.float32), axis=-1).astype(a.dtype)


# kernel: rmsnorm
def rmsnorm(x, weight, eps=1e-6, **kwargs):
    xf = x.astype(mx.float32)
    inv = mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + float(eps))
    return (xf * inv).astype(x.dtype) * weight


# kernel: layernorm
def layernorm(x, weight, bias, eps=1e-5, **kwargs):
    xf = x.astype(mx.float32)
    d = xf - mx.mean(xf, axis=-1, keepdims=True)
    v = mx.mean(d**2, axis=-1, keepdims=True)
    return ((d * mx.rsqrt(v + float(eps))).astype(x.dtype) * weight + bias).astype(x.dtype)


# kernel: rmsnorm:fast
def rmsnorm_fast(x, weight, eps=1e-6, **kwargs):
    return mx.fast.rms_norm(x, weight, float(eps))


# kernel: layernorm:fast
def layernorm_fast(x, weight, bias, eps=1e-5, **kwargs):
    return mx.fast.layer_norm(x, weight, bias, float(eps))
