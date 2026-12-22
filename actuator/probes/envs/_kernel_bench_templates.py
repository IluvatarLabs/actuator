"""Reference operator implementations, PyTorch templates, and shape catalog for ``env:kernel-bench``.

100% pure stdlib (zero ``torch`` or ``triton`` imports). All 15 pure-Python reference ops are real
top-level Python functions rendered to standalone source strings via :func:`inspect.getsource`.
"""

from __future__ import annotations

import inspect
import math
from collections.abc import Callable
from typing import Any

KERNEL_BENCH_FAMILIES: tuple[str, ...] = (
    "dequantize_g64",
    "quantize_g64",
    "topk8",
    "kv_append",
    "gemv",
    "gemm",
    "softmax",
    "rope",
    "causal_attn",
    "gelu_tanh",
    "scale_add",
    "silu_mul",
    "vec_dot",
    "rmsnorm",
    "layernorm",
)

# Concise PyTorch reference templates (<= 8 lines each; zero torch import).
_PYTORCH_REFERENCE_TEMPLATES: dict[str, str] = {
    "dequantize_g64": (
        "def reference_torch(qweight, scales):\n"
        "    # qweight: [out_dim, in_dim] int8/int4 values, scales: [out_dim, in_dim // 64]\n"
        "    out_dim, in_dim = qweight.shape\n"
        "    grouped = qweight.to(scales.dtype).view(out_dim, in_dim // 64, 64)\n"
        "    return (grouped * scales.unsqueeze(-1)).view(out_dim, in_dim)\n"
    ),
    "quantize_g64": (
        "def reference_torch(weight):\n"
        "    # Symmetric per-group-64 INT8 quantization\n"
        "    out_dim, in_dim = weight.shape\n"
        "    g = weight.float().view(out_dim, in_dim // 64, 64)\n"
        "    scales = g.abs().amax(dim=-1, keepdim=True).clamp_min(1e-6) / 127.0\n"
        "    q = torch.clamp(torch.round(g / scales), -127, 127).view(out_dim, in_dim)\n"
        "    return q, scales.squeeze(-1)\n"
    ),
    "topk8": (
        "def reference_torch(logits):\n"
        "    vals, idx = torch.topk(logits.float(), k=8, dim=-1)\n"
        "    weights = torch.softmax(vals, dim=-1).to(logits.dtype)\n"
        "    return weights, idx\n"
    ),
    "kv_append": (
        "def reference_torch(kv_cache, new_kv, slot_indices):\n"
        "    out = kv_cache.clone()\n"
        "    out[slot_indices] = new_kv\n"
        "    return out\n"
    ),
    "gemv": (
        "def reference_torch(x, weight):\n    return torch.matmul(x, weight.transpose(-1, -2))\n"
    ),
    "gemm": "def reference_torch(a, b):\n    return torch.matmul(a, b)\n",
    "softmax": "def reference_torch(x):\n    return torch.softmax(x.float(), dim=-1).to(x.dtype)\n",
    "rope": (
        "def reference_torch(x, cos, sin):\n"
        "    half = x.shape[-1] // 2\n"
        "    x1, x2 = x[..., :half], x[..., half:]\n"
        "    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)\n"
    ),
    "causal_attn": (
        "def reference_torch(q, k, v):\n    return "
        "torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)\n"
    ),
    "gelu_tanh": (
        "def reference_torch(x):\n    return torch.nn.functional.gelu(x, approximate='tanh')\n"
    ),
    "scale_add": "def reference_torch(x, y, alpha=0.5, beta=1.0):\n    return alpha * x + beta * y\n",
    "silu_mul": "def reference_torch(gate, up):\n    return torch.nn.functional.silu(gate) * up\n",
    "vec_dot": (
        "def reference_torch(a, b):\n    return (a.float() * b.float()).sum(dim=-1).to(a.dtype)\n"
    ),
    "rmsnorm": (
        "def reference_torch(x, weight, eps=1e-6):\n"
        "    xf = x.float()\n"
        "    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)\n"
        "    return (xf * rms).to(x.dtype) * weight\n"
    ),
    "layernorm": (
        "def reference_torch(x, weight, bias, eps=1e-5):\n    return "
        "torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps=eps)\n"
    ),
}

# 4 deterministic shapes per family = 60 tasks total.
_FAMILY_SHAPE_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "dequantize_g64": (
        {
            "label": "small_4b_proj",
            "inputs": [([1024, 1024], "int8"), ([1024, 16], "fp16")],
            "outputs": [([1024, 1024], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "qkv_8b",
            "inputs": [([4096, 4096], "int8"), ([4096, 64], "fp16")],
            "outputs": [([4096, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "mlp_up_8b",
            "inputs": [([14336, 4096], "int4"), ([14336, 64], "bf16")],
            "outputs": [([14336, 4096], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "moe_expert_prime",
            "inputs": [([2048, 3072], "int4"), ([2048, 48], "fp16")],
            "outputs": [([2048, 3072], "fp16")],
            "dtype": "fp16",
        },
    ),
    "quantize_g64": (
        {
            "label": "small_proj",
            "inputs": [([1024, 1024], "fp16")],
            "outputs": [([1024, 1024], "int8"), ([1024, 16], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "hidden_4096",
            "inputs": [([4096, 4096], "bf16")],
            "outputs": [([4096, 4096], "int8"), ([4096, 64], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "mlp_gate",
            "inputs": [([11008, 4096], "fp16")],
            "outputs": [([11008, 4096], "int8"), ([11008, 64], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "act_prefill",
            "inputs": [([512, 5120], "fp16")],
            "outputs": [([512, 5120], "int8"), ([512, 80], "fp16")],
            "dtype": "fp16",
        },
    ),
    "topk8": (
        {
            "label": "decode_b1_e64",
            "inputs": [([1, 64], "fp16")],
            "outputs": [([1, 8], "fp16"), ([1, 8], "int32")],
            "dtype": "fp16",
        },
        {
            "label": "decode_b8_e128",
            "inputs": [([8, 128], "bf16")],
            "outputs": [([8, 8], "bf16"), ([8, 8], "int32")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_512_e128",
            "inputs": [([512, 128], "fp16")],
            "outputs": [([512, 8], "fp16"), ([512, 8], "int32")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_2048_e256",
            "inputs": [([2048, 256], "bf16")],
            "outputs": [([2048, 8], "bf16"), ([2048, 8], "int32")],
            "dtype": "bf16",
        },
    ),
    "kv_append": (
        {
            "label": "decode_b1_h8",
            "inputs": [([4096, 8, 128], "fp16"), ([1, 8, 128], "fp16"), ([1], "int32")],
            "outputs": [([4096, 8, 128], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "decode_b16_h8",
            "inputs": [([8192, 8, 128], "bf16"), ([16, 8, 128], "bf16"), ([16], "int32")],
            "outputs": [([8192, 8, 128], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_512_h8",
            "inputs": [([16384, 8, 128], "fp16"), ([512, 8, 128], "fp16"), ([512], "int32")],
            "outputs": [([16384, 8, 128], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_2048_h4",
            "inputs": [([32768, 4, 128], "bf16"), ([2048, 4, 128], "bf16"), ([2048], "int32")],
            "outputs": [([32768, 4, 128], "bf16")],
            "dtype": "bf16",
        },
    ),
    "gemv": (
        {
            "label": "m1_4096x4096",
            "inputs": [([1, 4096], "fp16")],
            "weights": [([4096, 4096], "fp16")],
            "outputs": [([1, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "m1_4096x14336",
            "inputs": [([1, 4096], "bf16")],
            "weights": [([14336, 4096], "bf16")],
            "outputs": [([1, 14336], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "m4_5120x5120",
            "inputs": [([4, 5120], "fp16")],
            "weights": [([5120, 5120], "fp16")],
            "outputs": [([4, 5120], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "m8_4096x32000",
            "inputs": [([8, 4096], "bf16")],
            "weights": [([32000, 4096], "bf16")],
            "outputs": [([8, 32000], "bf16")],
            "dtype": "bf16",
        },
    ),
    "gemm": (
        {
            "label": "prefill_256_4096",
            "inputs": [([256, 4096], "fp16")],
            "weights": [([4096, 4096], "fp16")],
            "outputs": [([256, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_mlp",
            "inputs": [([512, 4096], "bf16")],
            "weights": [([4096, 14336], "bf16")],
            "outputs": [([512, 14336], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_1024_down",
            "inputs": [([1024, 14336], "fp16")],
            "weights": [([14336, 4096], "fp16")],
            "outputs": [([1024, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_2048_proj",
            "inputs": [([2048, 3072], "bf16")],
            "weights": [([3072, 3072], "bf16")],
            "outputs": [([2048, 3072], "bf16")],
            "dtype": "bf16",
        },
    ),
    "softmax": (
        {
            "label": "attn_row_512",
            "inputs": [([32, 512, 512], "fp16")],
            "outputs": [([32, 512, 512], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "attn_row_2048",
            "inputs": [([32, 128, 2048], "bf16")],
            "outputs": [([32, 128, 2048], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "vocab_32k_b4",
            "inputs": [([4, 32000], "fp16")],
            "outputs": [([4, 32000], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "vocab_151k_b1",
            "inputs": [([1, 151936], "bf16")],
            "outputs": [([1, 151936], "bf16")],
            "dtype": "bf16",
        },
    ),
    "rope": (
        {
            "label": "decode_b1_h32_d128",
            "inputs": [([1, 32, 1, 128], "fp16"), ([1, 64], "fp16"), ([1, 64], "fp16")],
            "outputs": [([1, 32, 1, 128], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_h32_d128",
            "inputs": [([1, 32, 512, 128], "bf16"), ([512, 64], "bf16"), ([512, 64], "bf16")],
            "outputs": [([1, 32, 512, 128], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_2048_h40_d128",
            "inputs": [([2, 40, 2048, 128], "fp16"), ([2048, 64], "fp16"), ([2048, 64], "fp16")],
            "outputs": [([2, 40, 2048, 128], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "decode_b16_h32_d64",
            "inputs": [
                ([16, 32, 1, 64], "bf16"),
                ([16, 1, 1, 32], "bf16"),
                ([16, 1, 1, 32], "bf16"),
            ],
            "outputs": [([16, 32, 1, 64], "bf16")],
            "dtype": "bf16",
        },
    ),
    "causal_attn": (
        {
            "label": "prefill_256_h16_d64",
            "inputs": [
                ([1, 16, 256, 64], "fp16"),
                ([1, 16, 256, 64], "fp16"),
                ([1, 16, 256, 64], "fp16"),
            ],
            "outputs": [([1, 16, 256, 64], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_h32_d128",
            "inputs": [
                ([1, 32, 512, 128], "bf16"),
                ([1, 32, 512, 128], "bf16"),
                ([1, 32, 512, 128], "bf16"),
            ],
            "outputs": [([1, 32, 512, 128], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_1024_h32_d128",
            "inputs": [
                ([2, 32, 1024, 128], "fp16"),
                ([2, 32, 1024, 128], "fp16"),
                ([2, 32, 1024, 128], "fp16"),
            ],
            "outputs": [([2, 32, 1024, 128], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "decode_kv2048_h32_d128",
            "inputs": [
                ([4, 32, 1, 128], "bf16"),
                ([4, 32, 2048, 128], "bf16"),
                ([4, 32, 2048, 128], "bf16"),
            ],
            "outputs": [([4, 32, 1, 128], "bf16")],
            "dtype": "bf16",
        },
    ),
    "gelu_tanh": (
        {
            "label": "decode_b1_14336",
            "inputs": [([1, 14336], "fp16")],
            "outputs": [([1, 14336], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_256_11008",
            "inputs": [([256, 11008], "bf16")],
            "outputs": [([256, 11008], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_1024_14336",
            "inputs": [([1024, 14336], "fp16")],
            "outputs": [([1024, 14336], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_2048_8192",
            "inputs": [([2048, 8192], "bf16")],
            "outputs": [([2048, 8192], "bf16")],
            "dtype": "bf16",
        },
    ),
    "scale_add": (
        {
            "label": "decode_b1_4096",
            "inputs": [([1, 4096], "fp16"), ([1, 4096], "fp16")],
            "outputs": [([1, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_4096",
            "inputs": [([512, 4096], "bf16"), ([512, 4096], "bf16")],
            "outputs": [([512, 4096], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_2048_5120",
            "inputs": [([2048, 5120], "fp16"), ([2048, 5120], "fp16")],
            "outputs": [([2048, 5120], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_4096_3072",
            "inputs": [([4096, 3072], "bf16"), ([4096, 3072], "bf16")],
            "outputs": [([4096, 3072], "bf16")],
            "dtype": "bf16",
        },
    ),
    "silu_mul": (
        {
            "label": "decode_b1_14336",
            "inputs": [([1, 14336], "fp16"), ([1, 14336], "fp16")],
            "outputs": [([1, 14336], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_11008",
            "inputs": [([512, 11008], "bf16"), ([512, 11008], "bf16")],
            "outputs": [([512, 11008], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_1024_14336",
            "inputs": [([1024, 14336], "fp16"), ([1024, 14336], "fp16")],
            "outputs": [([1024, 14336], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_2048_16384",
            "inputs": [([2048, 16384], "bf16"), ([2048, 16384], "bf16")],
            "outputs": [([2048, 16384], "bf16")],
            "dtype": "bf16",
        },
    ),
    "vec_dot": (
        {
            "label": "b32_d128",
            "inputs": [([32, 128], "fp16"), ([32, 128], "fp16")],
            "outputs": [([32], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "b256_d1024",
            "inputs": [([256, 1024], "bf16"), ([256, 1024], "bf16")],
            "outputs": [([256], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "b1024_d4096",
            "inputs": [([1024, 4096], "fp16"), ([1024, 4096], "fp16")],
            "outputs": [([1024], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "b2048_d5120",
            "inputs": [([2048, 5120], "bf16"), ([2048, 5120], "bf16")],
            "outputs": [([2048], "bf16")],
            "dtype": "bf16",
        },
    ),
    "rmsnorm": (
        {
            "label": "decode_b1_4096",
            "inputs": [([1, 4096], "fp16")],
            "weights": [([4096], "fp16")],
            "outputs": [([1, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_4096",
            "inputs": [([512, 4096], "bf16")],
            "weights": [([4096], "bf16")],
            "outputs": [([512, 4096], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_2048_5120",
            "inputs": [([2048, 5120], "fp16")],
            "weights": [([5120], "fp16")],
            "outputs": [([2048, 5120], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_4096_8192",
            "inputs": [([4096, 8192], "bf16")],
            "weights": [([8192], "bf16")],
            "outputs": [([4096, 8192], "bf16")],
            "dtype": "bf16",
        },
    ),
    "layernorm": (
        {
            "label": "decode_b1_4096",
            "inputs": [([1, 4096], "fp16")],
            "weights": [([4096], "fp16"), ([4096], "fp16")],
            "outputs": [([1, 4096], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_512_4096",
            "inputs": [([512, 4096], "bf16")],
            "weights": [([4096], "bf16"), ([4096], "bf16")],
            "outputs": [([512, 4096], "bf16")],
            "dtype": "bf16",
        },
        {
            "label": "prefill_2048_3072",
            "inputs": [([2048, 3072], "fp16")],
            "weights": [([3072], "fp16"), ([3072], "fp16")],
            "outputs": [([2048, 3072], "fp16")],
            "dtype": "fp16",
        },
        {
            "label": "prefill_4096_5120",
            "inputs": [([4096, 5120], "bf16")],
            "weights": [([5120], "bf16"), ([5120], "bf16")],
            "outputs": [([4096, 5120], "bf16")],
            "dtype": "bf16",
        },
    ),
}


# --- Real top-level pure-stdlib reference implementations (rendered via inspect.getsource) ---


def _softmax_1d(vals):
    m = max(vals)
    exps = [math.exp(max(-80.0, float(v) - m)) for v in vals]
    denom = math.fsum(exps) or 1.0
    return [e / denom for e in exps]


def _softmax_rec(x):
    if not x:
        return []
    if isinstance(x[0], (list, tuple)):
        return [_softmax_rec(sub) for sub in x]
    m = max(float(v) for v in x)
    exps = [math.exp(max(-80.0, float(v) - m)) for v in x]
    denom = math.fsum(exps) or 1.0
    return [e / denom for e in exps]


def _bget(arr, b, h, s, j):
    if isinstance(arr[0], (list, tuple)) and isinstance(arr[0][0], (list, tuple)):
        a_b = arr[b if len(arr) > 1 else 0]
        a_h = a_b[h if len(a_b) > 1 else 0]
        a_s = a_h[s if len(a_h) > 1 else 0]
        return float(a_s[j])
    a_s = arr[s if len(arr) > 1 else 0]
    return float(a_s[j])


def _gelu_rec(x):
    if isinstance(x, (list, tuple)):
        return [_gelu_rec(item) for item in x]
    v = float(x)
    return 0.5 * v * (1.0 + math.tanh(math.sqrt(2.0 / math.pi) * (v + 0.044715 * v * v * v)))


def _scale_add_rec(x, y, alpha, beta):
    if isinstance(x, (list, tuple)):
        return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
    return alpha * float(x) + beta * float(y)


def _silu_mul_rec(g, u):
    if isinstance(g, (list, tuple)):
        return [_silu_mul_rec(a, b) for a, b in zip(g, u)]
    gv = float(g)
    uv = float(u)
    sig = 1.0 / (1.0 + math.exp(-max(-60.0, min(60.0, gv))))
    return (gv * sig) * uv


def _rms_rec(x, weight, eps):
    if not x:
        return []
    if isinstance(x[0], (list, tuple)):
        return [_rms_rec(row, weight, eps) for row in x]
    ms = math.fsum(float(v) * float(v) for v in x) / len(x)
    inv = 1.0 / math.sqrt(ms + eps)
    return [(float(v) * inv) * float(w) for v, w in zip(x, weight)]


def _ln_rec(x, weight, bias, eps):
    if not x:
        return []
    if isinstance(x[0], (list, tuple)):
        return [_ln_rec(row, weight, bias, eps) for row in x]
    mean = math.fsum(float(v) for v in x) / len(x)
    var = math.fsum((float(v) - mean) ** 2 for v in x) / len(x)
    inv = 1.0 / math.sqrt(var + eps)
    return [((float(v) - mean) * inv) * float(w) + float(b) for v, w, b in zip(x, weight, bias)]


def _ref_dequantize_g64(qweight, scales, **kwargs):
    out = []
    for m, row in enumerate(qweight):
        out_row = []
        for g, sc in enumerate(scales[m]):
            s_val = float(sc)
            base = g * 64
            out_row.extend(float(row[base + j]) * s_val for j in range(64))
        out.append(out_row)
    return out


def _ref_quantize_g64(weight, **kwargs):
    q_out = []
    s_out = []
    for row in weight:
        q_row = []
        s_row = []
        for g in range(len(row) // 64):
            grp = [float(v) for v in row[g * 64 : (g + 1) * 64]]
            scale = max(max(abs(v) for v in grp), 1e-6) / 127.0
            s_row.append(scale)
            q_row.extend(float(max(-127, min(127, round(v / scale)))) for v in grp)
        q_out.append(q_row)
        s_out.append(s_row)
    return q_out, s_out


def _ref_topk8(logits, **kwargs):
    w_out = []
    i_out = []
    for row in logits:
        ranked = sorted(range(len(row)), key=lambda i: (-float(row[i]), i))[:8]
        w_out.append(_softmax_1d([float(row[i]) for i in ranked]))
        i_out.append([float(i) for i in ranked])
    return w_out, i_out


def _ref_kv_append(kv_cache, new_kv, slot_indices, **kwargs):
    out = [[[float(v) for v in head] for head in slot] for slot in kv_cache]
    for i, s_idx in enumerate(slot_indices):
        out[int(s_idx)] = [[float(v) for v in head] for head in new_kv[i]]
    return out


def _ref_gemv(x, weight, **kwargs):
    return [
        [math.fsum(float(a) * float(b) for a, b in zip(x_row, w_row)) for w_row in weight]
        for x_row in x
    ]


def _ref_gemm(a, b, **kwargs):
    k_dim = len(b)
    n_dim = len(b[0]) if k_dim else 0
    b_t = [[float(b[k][n]) for k in range(k_dim)] for n in range(n_dim)]
    return [[math.fsum(float(x) * y for x, y in zip(a_row, b_col)) for b_col in b_t] for a_row in a]


def _ref_softmax(x, **kwargs):
    return _softmax_rec(x)


def _ref_rope(x, cos, sin, **kwargs):
    out = []
    for b, b_slice in enumerate(x):
        b_out = []
        for h, h_slice in enumerate(b_slice):
            h_out = []
            for s, row in enumerate(h_slice):
                half = len(row) // 2
                first = []
                second = []
                for j in range(half):
                    x1 = float(row[j])
                    x2 = float(row[j + half])
                    c = _bget(cos, b, h, s, j)
                    sn = _bget(sin, b, h, s, j)
                    first.append(x1 * c - x2 * sn)
                    second.append(x2 * c + x1 * sn)
                h_out.append(first + second)
            b_out.append(h_out)
        out.append(b_out)
    return out


def _ref_causal_attn(q, k, v, **kwargs):
    out = []
    for b in range(len(q)):
        b_out = []
        for h in range(len(q[b])):
            qh = q[b][h]
            kh = k[b][h]
            vh = v[b][h]
            sq = len(qh)
            sk = len(kh)
            d = len(qh[0]) if sq else 0
            scale = 1.0 / math.sqrt(float(d)) if d > 0 else 1.0
            h_out = []
            for i in range(sq):
                limit = min(sk, i + 1)
                scores = [
                    math.fsum(float(qh[i][c]) * float(kh[j][c]) for c in range(d)) * scale
                    for j in range(limit)
                ]
                m = max(scores)
                exps = [math.exp(max(-80.0, sc - m)) for sc in scores]
                denom = math.fsum(exps) or 1.0
                probs = [e / denom for e in exps]
                h_out.append(
                    [math.fsum(probs[j] * float(vh[j][c]) for j in range(limit)) for c in range(d)]
                )
            b_out.append(h_out)
        out.append(b_out)
    return out


def _ref_gelu_tanh(x, **kwargs):
    return _gelu_rec(x)


def _ref_scale_add(x, y, alpha=0.5, beta=1.0, **kwargs):
    return _scale_add_rec(x, y, float(alpha), float(beta))


def _ref_silu_mul(gate, up, **kwargs):
    return _silu_mul_rec(gate, up)


def _ref_vec_dot(a, b, **kwargs):
    if a and isinstance(a[0], (list, tuple)):
        return [math.fsum(float(x) * float(y) for x, y in zip(ra, rb)) for ra, rb in zip(a, b)]
    return [math.fsum(float(x) * float(y) for x, y in zip(a, b))]


def _ref_rmsnorm(x, weight, eps=1e-6, **kwargs):
    return _rms_rec(x, weight, float(eps))


def _ref_layernorm(x, weight, bias, eps=1e-5, **kwargs):
    return _ln_rec(x, weight, bias, float(eps))


# family -> (ref_fn, helper_fns, needs_math)
_PYTHON_REF_REGISTRY: dict[str, tuple[Callable[..., Any], tuple[Callable[..., Any], ...], bool]] = {
    "dequantize_g64": (_ref_dequantize_g64, (), False),
    "quantize_g64": (_ref_quantize_g64, (), False),
    "topk8": (_ref_topk8, (_softmax_1d,), True),
    "kv_append": (_ref_kv_append, (), False),
    "gemv": (_ref_gemv, (), True),
    "gemm": (_ref_gemm, (), True),
    "softmax": (_ref_softmax, (_softmax_rec,), True),
    "rope": (_ref_rope, (_bget,), False),
    "causal_attn": (_ref_causal_attn, (), True),
    "gelu_tanh": (_ref_gelu_tanh, (_gelu_rec,), True),
    "scale_add": (_ref_scale_add, (_scale_add_rec,), False),
    "silu_mul": (_ref_silu_mul, (_silu_mul_rec,), True),
    "vec_dot": (_ref_vec_dot, (), True),
    "rmsnorm": (_ref_rmsnorm, (_rms_rec,), True),
    "layernorm": (_ref_layernorm, (_ln_rec,), True),
}

_RENDERED_PYTHON_SOURCES: dict[str, str] = {}


def reference_python_source(op_family: str) -> str:
    """Return exact prompt-faithful pure-stdlib Python reference source for ``op_family``."""
    entry = _PYTHON_REF_REGISTRY.get(op_family)
    if entry is None:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    cached = _RENDERED_PYTHON_SOURCES.get(op_family)
    if cached:
        return cached
    fn, helpers, needs_math = entry
    parts: list[str] = [
        "import math\nREPLACED_COUNT = 1\n" if needs_math else "REPLACED_COUNT = 1\n"
    ]
    for h in helpers:
        parts.append(inspect.getsource(h))
    parts.append(inspect.getsource(fn).replace(f"def {fn.__name__}(", "def run_kernel(", 1))
    src = "\n".join(parts)
    _RENDERED_PYTHON_SOURCES[op_family] = src
    return src


def reference_torch_source(op_family: str) -> str:
    """Return runnable PyTorch reference source wrapping ``_PYTORCH_REFERENCE_TEMPLATES[op_family]``."""
    if op_family not in _PYTORCH_REFERENCE_TEMPLATES:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    return (
        "import torch\n"
        "REPLACED_COUNT = 1\n\n"
        f"{_PYTORCH_REFERENCE_TEMPLATES[op_family]}\n"
        "def run_kernel(*inputs, **kwargs):\n"
        "    return reference_torch(*inputs)\n"
    )


def reference_python_op(op_family: str) -> Callable[..., Any]:
    """Prompt-faithful pure-stdlib multi-input numerical reference for parent-side CPU verification."""
    entry = _PYTHON_REF_REGISTRY.get(op_family)
    if entry is None:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    return entry[0]
