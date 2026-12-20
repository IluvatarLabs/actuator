"""Built-in ``kernel-bench`` RL environment: 15-family LLM-inference GPU kernel suite.

Covers 15 real LLM-inference bottleneck operator families with 4 deterministic
shapes per family (60 tasks total):

1. ``dequantize_g64``  — group-64 symmetric INT4/INT8 weight dequantization
2. ``quantize_g64``    — group-64 symmetric quantization with per-group scales
3. ``topk8``           — MoE router top-8 gate selection and normalized weights
4. ``kv_append``       — paged KV-cache slot append / scatter update
5. ``gemv``            — decode-regime matrix-vector multiply
6. ``gemm``            — prefill-regime general matrix multiply
7. ``softmax``         — numerically stable row-wise softmax
8. ``rope``            — rotary position embedding (half-split)
9. ``causal_attn``     — causal scaled dot-product attention (GQA-ready)
10. ``gelu_tanh``      — tanh-approximated GELU activation
11. ``scale_add``      — fused residual scale-and-add (axpby)
12. ``silu_mul``       — fused SwiGLU ``silu(gate) * up`` activation
13. ``vec_dot``        — batched inner product / logit dot product
14. ``rmsnorm``        — root-mean-square layer normalization
15. ``layernorm``      — standard layer normalization with affine scale and bias

Zero-torch invariant
--------------------
Importing this module, constructing :class:`KernelBenchEnvironment`, and calling
:meth:`KernelBenchEnvironment.tasks` are 100% pure stdlib and NEVER import
``torch`` or ``triton``. Reference PyTorch implementations are stored as strings
and evaluated lazily only inside runtime verification.

Metrics are strictly decoupled (parity is never conflated with speedup):
``compile_rate``, ``parity_rate``, ``fast_p_1_2x``, ``fast_p_1_5x``,
``fast_p_2_0x``, ``geomean_speedup``, per-family breakdowns, and paired
statistical comparison hooks backed by :mod:`actuator.eval.stats`.
"""

from __future__ import annotations

import math
import textwrap
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.eval.stats import (
    ALPHA,
    continuous_paired_test,
    paired_verdict_statistics,
)
from actuator.kernels.roofline import RooflineMeasurement, compute_bytes_touched
from actuator.kernels.verifier import (
    ADVERSARIAL_CASES,
    VerificationReceipt,
    verify_kernel_candidate,
)
from actuator.probes.envs.base import (
    EnvironmentTask,
    RolloutEnvironment,
    completion_text,
    extract_fenced_block,
    strip_think_block,
    task_row,
)

__all__ = [
    "KERNEL_BENCH_FAMILIES",
    "KernelBenchEnvironment",
    "KernelBenchGrade",
    "KernelTaskSpec",
    "build_family_case_specs",
    "build_kernel_bench_catalog",
    "reference_python_op",
    "reference_python_source",
    "reference_torch_source",
    "summarize_kernel_bench",
]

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

_SYSTEM_PROMPT = (
    "You are a GPU kernel engineer. Write a self-contained Python/Triton or CUDA "
    "kernel inside a single fenced ```python block defining `run_kernel(*inputs, **kwargs)` "
    "and `REPLACED_COUNT = 1`. Match the reference math, argument signature, and output "
    "shapes within dtype tolerances across standard, adversarial, deterministic, and "
    "edge shapes while minimizing HBM traffic."
)

_SYSTEM_PROMPT_PYTHON = (
    "You are a kernel engineer targeting the `python_array` backend. Inputs are nested "
    "Python lists of floats/ints (no torch). Write a self-contained pure-Python kernel "
    "inside a single fenced ```python block defining `REPLACED_COUNT = 1` and "
    "`run_kernel(*inputs, **kwargs)` matching the exact reference signature, math, and "
    "output shapes across standard, adversarial, deterministic, and edge shapes."
)

_SYSTEM_PROMPT_CUDA = (
    "You are a GPU kernel engineer targeting the `cuda_torch` backend. Inputs are "
    "`torch.Tensor` objects on a CUDA GPU at full catalog shapes. Write a self-contained "
    "Python/Triton or CUDA kernel inside a single fenced ```python block defining "
    "`REPLACED_COUNT = 1` and `run_kernel(*inputs, **kwargs)` matching the exact reference "
    "signature, math, and output shapes while minimizing HBM traffic."
)

# Exact reference PyTorch implementations stored strictly as strings (zero torch import!).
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
        "def reference_torch(x, weight):\n"
        "    return torch.matmul(x, weight.transpose(-1, -2))\n"
    ),
    "gemm": (
        "def reference_torch(a, b):\n"
        "    return torch.matmul(a, b)\n"
    ),
    "softmax": (
        "def reference_torch(x):\n"
        "    return torch.softmax(x.float(), dim=-1).to(x.dtype)\n"
    ),
    "rope": (
        "def reference_torch(x, cos, sin):\n"
        "    half = x.shape[-1] // 2\n"
        "    x1, x2 = x[..., :half], x[..., half:]\n"
        "    return torch.cat([x1 * cos - x2 * sin, x2 * cos + x1 * sin], dim=-1)\n"
    ),
    "causal_attn": (
        "def reference_torch(q, k, v):\n"
        "    return torch.nn.functional.scaled_dot_product_attention(q, k, v, is_causal=True)\n"
    ),
    "gelu_tanh": (
        "def reference_torch(x):\n"
        "    return torch.nn.functional.gelu(x, approximate='tanh')\n"
    ),
    "scale_add": (
        "def reference_torch(x, y, alpha=0.5, beta=1.0):\n"
        "    return alpha * x + beta * y\n"
    ),
    "silu_mul": (
        "def reference_torch(gate, up):\n"
        "    return torch.nn.functional.silu(gate) * up\n"
    ),
    "vec_dot": (
        "def reference_torch(a, b):\n"
        "    return (a.float() * b.float()).sum(dim=-1).to(a.dtype)\n"
    ),
    "rmsnorm": (
        "def reference_torch(x, weight, eps=1e-6):\n"
        "    xf = x.float()\n"
        "    rms = torch.rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + eps)\n"
        "    return (xf * rms).to(x.dtype) * weight\n"
    ),
    "layernorm": (
        "def reference_torch(x, weight, bias, eps=1e-5):\n"
        "    return torch.nn.functional.layer_norm(x, (x.shape[-1],), weight, bias, eps=eps)\n"
    ),
}

# 4 deterministic shapes per family = 60 tasks total (LLM-inference decode + prefill shapes).
_FAMILY_SHAPE_SPECS: dict[str, tuple[dict[str, Any], ...]] = {
    "dequantize_g64": (
        {"label": "small_4b_proj", "inputs": [([1024, 1024], "int8"), ([1024, 16], "fp16")], "outputs": [([1024, 1024], "fp16")], "dtype": "fp16"},
        {"label": "qkv_8b", "inputs": [([4096, 4096], "int8"), ([4096, 64], "fp16")], "outputs": [([4096, 4096], "fp16")], "dtype": "fp16"},
        {"label": "mlp_up_8b", "inputs": [([14336, 4096], "int4"), ([14336, 64], "bf16")], "outputs": [([14336, 4096], "bf16")], "dtype": "bf16"},
        {"label": "moe_expert_prime", "inputs": [([2048, 3072], "int4"), ([2048, 48], "fp16")], "outputs": [([2048, 3072], "fp16")], "dtype": "fp16"},
    ),
    "quantize_g64": (
        {"label": "small_proj", "inputs": [([1024, 1024], "fp16")], "outputs": [([1024, 1024], "int8"), ([1024, 16], "fp16")], "dtype": "fp16"},
        {"label": "hidden_4096", "inputs": [([4096, 4096], "bf16")], "outputs": [([4096, 4096], "int8"), ([4096, 64], "bf16")], "dtype": "bf16"},
        {"label": "mlp_gate", "inputs": [([11008, 4096], "fp16")], "outputs": [([11008, 4096], "int8"), ([11008, 64], "fp16")], "dtype": "fp16"},
        {"label": "act_prefill", "inputs": [([512, 5120], "fp16")], "outputs": [([512, 5120], "int8"), ([512, 80], "fp16")], "dtype": "fp16"},
    ),
    "topk8": (
        {"label": "decode_b1_e64", "inputs": [([1, 64], "fp16")], "outputs": [([1, 8], "fp16"), ([1, 8], "int32")], "dtype": "fp16"},
        {"label": "decode_b8_e128", "inputs": [([8, 128], "bf16")], "outputs": [([8, 8], "bf16"), ([8, 8], "int32")], "dtype": "bf16"},
        {"label": "prefill_512_e128", "inputs": [([512, 128], "fp16")], "outputs": [([512, 8], "fp16"), ([512, 8], "int32")], "dtype": "fp16"},
        {"label": "prefill_2048_e256", "inputs": [([2048, 256], "bf16")], "outputs": [([2048, 8], "bf16"), ([2048, 8], "int32")], "dtype": "bf16"},
    ),
    "kv_append": (
        {"label": "decode_b1_h8", "inputs": [([4096, 8, 128], "fp16"), ([1, 8, 128], "fp16"), ([1], "int32")], "outputs": [([4096, 8, 128], "fp16")], "dtype": "fp16"},
        {"label": "decode_b16_h8", "inputs": [([8192, 8, 128], "bf16"), ([16, 8, 128], "bf16"), ([16], "int32")], "outputs": [([8192, 8, 128], "bf16")], "dtype": "bf16"},
        {"label": "prefill_512_h8", "inputs": [([16384, 8, 128], "fp16"), ([512, 8, 128], "fp16"), ([512], "int32")], "outputs": [([16384, 8, 128], "fp16")], "dtype": "fp16"},
        {"label": "prefill_2048_h4", "inputs": [([32768, 4, 128], "bf16"), ([2048, 4, 128], "bf16"), ([2048], "int32")], "outputs": [([32768, 4, 128], "bf16")], "dtype": "bf16"},
    ),
    "gemv": (
        {"label": "m1_4096x4096", "inputs": [([1, 4096], "fp16")], "weights": [([4096, 4096], "fp16")], "outputs": [([1, 4096], "fp16")], "dtype": "fp16"},
        {"label": "m1_4096x14336", "inputs": [([1, 4096], "bf16")], "weights": [([14336, 4096], "bf16")], "outputs": [([1, 14336], "bf16")], "dtype": "bf16"},
        {"label": "m4_5120x5120", "inputs": [([4, 5120], "fp16")], "weights": [([5120, 5120], "fp16")], "outputs": [([4, 5120], "fp16")], "dtype": "fp16"},
        {"label": "m8_4096x32000", "inputs": [([8, 4096], "bf16")], "weights": [([32000, 4096], "bf16")], "outputs": [([8, 32000], "bf16")], "dtype": "bf16"},
    ),
    "gemm": (
        {"label": "prefill_256_4096", "inputs": [([256, 4096], "fp16")], "weights": [([4096, 4096], "fp16")], "outputs": [([256, 4096], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_mlp", "inputs": [([512, 4096], "bf16")], "weights": [([4096, 14336], "bf16")], "outputs": [([512, 14336], "bf16")], "dtype": "bf16"},
        {"label": "prefill_1024_down", "inputs": [([1024, 14336], "fp16")], "weights": [([14336, 4096], "fp16")], "outputs": [([1024, 4096], "fp16")], "dtype": "fp16"},
        {"label": "prefill_2048_proj", "inputs": [([2048, 3072], "bf16")], "weights": [([3072, 3072], "bf16")], "outputs": [([2048, 3072], "bf16")], "dtype": "bf16"},
    ),
    "softmax": (
        {"label": "attn_row_512", "inputs": [([32, 512, 512], "fp16")], "outputs": [([32, 512, 512], "fp16")], "dtype": "fp16"},
        {"label": "attn_row_2048", "inputs": [([32, 128, 2048], "bf16")], "outputs": [([32, 128, 2048], "bf16")], "dtype": "bf16"},
        {"label": "vocab_32k_b4", "inputs": [([4, 32000], "fp16")], "outputs": [([4, 32000], "fp16")], "dtype": "fp16"},
        {"label": "vocab_151k_b1", "inputs": [([1, 151936], "bf16")], "outputs": [([1, 151936], "bf16")], "dtype": "bf16"},
    ),
    "rope": (
        {"label": "decode_b1_h32_d128", "inputs": [([1, 32, 1, 128], "fp16"), ([1, 64], "fp16"), ([1, 64], "fp16")], "outputs": [([1, 32, 1, 128], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_h32_d128", "inputs": [([1, 32, 512, 128], "bf16"), ([512, 64], "bf16"), ([512, 64], "bf16")], "outputs": [([1, 32, 512, 128], "bf16")], "dtype": "bf16"},
        {"label": "prefill_2048_h40_d128", "inputs": [([2, 40, 2048, 128], "fp16"), ([2048, 64], "fp16"), ([2048, 64], "fp16")], "outputs": [([2, 40, 2048, 128], "fp16")], "dtype": "fp16"},
        {"label": "decode_b16_h32_d64", "inputs": [([16, 32, 1, 64], "bf16"), ([16, 1, 1, 32], "bf16"), ([16, 1, 1, 32], "bf16")], "outputs": [([16, 32, 1, 64], "bf16")], "dtype": "bf16"},
    ),
    "causal_attn": (
        {"label": "prefill_256_h16_d64", "inputs": [([1, 16, 256, 64], "fp16"), ([1, 16, 256, 64], "fp16"), ([1, 16, 256, 64], "fp16")], "outputs": [([1, 16, 256, 64], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_h32_d128", "inputs": [([1, 32, 512, 128], "bf16"), ([1, 32, 512, 128], "bf16"), ([1, 32, 512, 128], "bf16")], "outputs": [([1, 32, 512, 128], "bf16")], "dtype": "bf16"},
        {"label": "prefill_1024_h32_d128", "inputs": [([2, 32, 1024, 128], "fp16"), ([2, 32, 1024, 128], "fp16"), ([2, 32, 1024, 128], "fp16")], "outputs": [([2, 32, 1024, 128], "fp16")], "dtype": "fp16"},
        {"label": "decode_kv2048_h32_d128", "inputs": [([4, 32, 1, 128], "bf16"), ([4, 32, 2048, 128], "bf16"), ([4, 32, 2048, 128], "bf16")], "outputs": [([4, 32, 1, 128], "bf16")], "dtype": "bf16"},
    ),
    "gelu_tanh": (
        {"label": "decode_b1_14336", "inputs": [([1, 14336], "fp16")], "outputs": [([1, 14336], "fp16")], "dtype": "fp16"},
        {"label": "prefill_256_11008", "inputs": [([256, 11008], "bf16")], "outputs": [([256, 11008], "bf16")], "dtype": "bf16"},
        {"label": "prefill_1024_14336", "inputs": [([1024, 14336], "fp16")], "outputs": [([1024, 14336], "fp16")], "dtype": "fp16"},
        {"label": "prefill_2048_8192", "inputs": [([2048, 8192], "bf16")], "outputs": [([2048, 8192], "bf16")], "dtype": "bf16"},
    ),
    "scale_add": (
        {"label": "decode_b1_4096", "inputs": [([1, 4096], "fp16"), ([1, 4096], "fp16")], "outputs": [([1, 4096], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_4096", "inputs": [([512, 4096], "bf16"), ([512, 4096], "bf16")], "outputs": [([512, 4096], "bf16")], "dtype": "bf16"},
        {"label": "prefill_2048_5120", "inputs": [([2048, 5120], "fp16"), ([2048, 5120], "fp16")], "outputs": [([2048, 5120], "fp16")], "dtype": "fp16"},
        {"label": "prefill_4096_3072", "inputs": [([4096, 3072], "bf16"), ([4096, 3072], "bf16")], "outputs": [([4096, 3072], "bf16")], "dtype": "bf16"},
    ),
    "silu_mul": (
        {"label": "decode_b1_14336", "inputs": [([1, 14336], "fp16"), ([1, 14336], "fp16")], "outputs": [([1, 14336], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_11008", "inputs": [([512, 11008], "bf16"), ([512, 11008], "bf16")], "outputs": [([512, 11008], "bf16")], "dtype": "bf16"},
        {"label": "prefill_1024_14336", "inputs": [([1024, 14336], "fp16"), ([1024, 14336], "fp16")], "outputs": [([1024, 14336], "fp16")], "dtype": "fp16"},
        {"label": "prefill_2048_16384", "inputs": [([2048, 16384], "bf16"), ([2048, 16384], "bf16")], "outputs": [([2048, 16384], "bf16")], "dtype": "bf16"},
    ),
    "vec_dot": (
        {"label": "b32_d128", "inputs": [([32, 128], "fp16"), ([32, 128], "fp16")], "outputs": [([32], "fp16")], "dtype": "fp16"},
        {"label": "b256_d1024", "inputs": [([256, 1024], "bf16"), ([256, 1024], "bf16")], "outputs": [([256], "bf16")], "dtype": "bf16"},
        {"label": "b1024_d4096", "inputs": [([1024, 4096], "fp16"), ([1024, 4096], "fp16")], "outputs": [([1024], "fp16")], "dtype": "fp16"},
        {"label": "b2048_d5120", "inputs": [([2048, 5120], "bf16"), ([2048, 5120], "bf16")], "outputs": [([2048], "bf16")], "dtype": "bf16"},
    ),
    "rmsnorm": (
        {"label": "decode_b1_4096", "inputs": [([1, 4096], "fp16")], "weights": [([4096], "fp16")], "outputs": [([1, 4096], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_4096", "inputs": [([512, 4096], "bf16")], "weights": [([4096], "bf16")], "outputs": [([512, 4096], "bf16")], "dtype": "bf16"},
        {"label": "prefill_2048_5120", "inputs": [([2048, 5120], "fp16")], "weights": [([5120], "fp16")], "outputs": [([2048, 5120], "fp16")], "dtype": "fp16"},
        {"label": "prefill_4096_8192", "inputs": [([4096, 8192], "bf16")], "weights": [([8192], "bf16")], "outputs": [([4096, 8192], "bf16")], "dtype": "bf16"},
    ),
    "layernorm": (
        {"label": "decode_b1_4096", "inputs": [([1, 4096], "fp16")], "weights": [([4096], "fp16"), ([4096], "fp16")], "outputs": [([1, 4096], "fp16")], "dtype": "fp16"},
        {"label": "prefill_512_4096", "inputs": [([512, 4096], "bf16")], "weights": [([4096], "bf16"), ([4096], "bf16")], "outputs": [([512, 4096], "bf16")], "dtype": "bf16"},
        {"label": "prefill_2048_3072", "inputs": [([2048, 3072], "fp16")], "weights": [([3072], "fp16"), ([3072], "fp16")], "outputs": [([2048, 3072], "fp16")], "dtype": "fp16"},
        {"label": "prefill_4096_5120", "inputs": [([4096, 5120], "bf16")], "weights": [([5120], "bf16"), ([5120], "bf16")], "outputs": [([4096, 5120], "bf16")], "dtype": "bf16"},
    ),
}


@dataclass(frozen=True)
class KernelTaskSpec:
    """Deterministic specification for one ``env:kernel-bench`` task."""

    task_id: str
    op_family: str
    shape_label: str
    dtype: str
    inputs: tuple[tuple[tuple[int, ...], str], ...]
    weights: tuple[tuple[tuple[int, ...], str], ...]
    outputs: tuple[tuple[tuple[int, ...], str], ...]
    bytes_touched: int
    reference_torch_code: str

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "shape_label": self.shape_label,
            "dtype": self.dtype,
            "inputs": [[list(s), dt] for s, dt in self.inputs],
            "weights": [[list(s), dt] for s, dt in self.weights],
            "outputs": [[list(s), dt] for s, dt in self.outputs],
            "bytes_touched": self.bytes_touched,
            "reference_torch_code": self.reference_torch_code,
        }


@dataclass(frozen=True)
class KernelBenchGrade:
    """Decoupled evaluation outcome for one ``env:kernel-bench`` task."""

    task_id: str
    op_family: str
    compiled: bool
    parity_passed: bool
    speedup: float | None
    candidate_us: float | None
    baseline_us: float | None
    reward: float
    error_class: str = ""
    receipt: VerificationReceipt | None = None

    def as_dict(self) -> dict[str, Any]:
        return {
            "task_id": self.task_id,
            "op_family": self.op_family,
            "compiled": self.compiled,
            "parity_passed": self.parity_passed,
            "speedup": self.speedup,
            "candidate_us": self.candidate_us,
            "baseline_us": self.baseline_us,
            "reward": round(self.reward, 6),
            "error_class": self.error_class,
            "receipt": self.receipt.as_dict() if self.receipt else None,
        }


def build_kernel_bench_catalog(
    families: Sequence[str] | None = None,
) -> list[KernelTaskSpec]:
    """Deterministically build the 60-task (15 families x 4 shapes) benchmark catalog."""
    chosen = tuple(families) if families is not None else KERNEL_BENCH_FAMILIES
    catalog: list[KernelTaskSpec] = []
    for family in chosen:
        if family not in _FAMILY_SHAPE_SPECS:
            raise ValueError(
                f"Unknown kernel-bench op family {family!r}; expected one of {KERNEL_BENCH_FAMILIES}"
            )
        ref_code = _PYTORCH_REFERENCE_TEMPLATES[family]
        for idx, raw in enumerate(_FAMILY_SHAPE_SPECS[family]):
            inputs = tuple((tuple(s), dt) for s, dt in raw["inputs"])
            weights = tuple((tuple(s), dt) for s, dt in raw.get("weights", ()))
            outputs = tuple((tuple(s), dt) for s, dt in raw["outputs"])
            nbytes = compute_bytes_touched(inputs, outputs, weights)
            catalog.append(
                KernelTaskSpec(
                    task_id=f"kbench-{family}-{idx}",
                    op_family=family,
                    shape_label=str(raw["label"]),
                    dtype=str(raw["dtype"]),
                    inputs=inputs,
                    weights=weights,
                    outputs=outputs,
                    bytes_touched=nbytes,
                    reference_torch_code=ref_code,
                )
            )
    return catalog


# Exact pure-stdlib Python implementations matching _PYTORCH_REFERENCE_TEMPLATES
# in argument count, shapes, and numerical semantics (zero torch import!).
_PYTHON_REFERENCE_SOURCES: dict[str, str] = {
    "dequantize_g64": textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def run_kernel(qweight, scales, **kwargs):
            out = []
            for m, row in enumerate(qweight):
                s_row = scales[m]
                out_row = []
                for g, sc in enumerate(s_row):
                    s_val = float(sc)
                    base = g * 64
                    for j in range(64):
                        out_row.append(float(row[base + j]) * s_val)
                out.append(out_row)
            return out
        """
    ).lstrip(),
    "quantize_g64": textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def run_kernel(weight, **kwargs):
            q_out = []
            s_out = []
            for row in weight:
                n_groups = len(row) // 64
                q_row = []
                s_row = []
                for g in range(n_groups):
                    grp = [float(v) for v in row[g * 64:(g + 1) * 64]]
                    amax = max(max(abs(v) for v in grp), 1e-6)
                    scale = amax / 127.0
                    s_row.append(scale)
                    for v in grp:
                        q_row.append(float(max(-127, min(127, round(v / scale)))))
                q_out.append(q_row)
                s_out.append(s_row)
            return q_out, s_out
        """
    ).lstrip(),
    "topk8": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _softmax_1d(vals):
            m = max(vals)
            exps = [math.exp(max(-80.0, float(v) - m)) for v in vals]
            denom = math.fsum(exps) or 1.0
            return [e / denom for e in exps]

        def run_kernel(logits, **kwargs):
            w_out = []
            i_out = []
            for row in logits:
                ranked = sorted(range(len(row)), key=lambda i: (-float(row[i]), i))[:8]
                vals = [float(row[i]) for i in ranked]
                w_out.append(_softmax_1d(vals))
                i_out.append([float(i) for i in ranked])
            return w_out, i_out
        """
    ).lstrip(),
    "kv_append": textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def run_kernel(kv_cache, new_kv, slot_indices, **kwargs):
            out = [[[float(v) for v in head] for head in slot] for slot in kv_cache]
            for i, s_idx in enumerate(slot_indices):
                out[int(s_idx)] = [[float(v) for v in head] for head in new_kv[i]]
            return out
        """
    ).lstrip(),
    "gemv": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def run_kernel(x, weight, **kwargs):
            return [
                [math.fsum(float(a) * float(b) for a, b in zip(x_row, w_row)) for w_row in weight]
                for x_row in x
            ]
        """
    ).lstrip(),
    "gemm": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def run_kernel(a, b, **kwargs):
            k_dim = len(b)
            n_dim = len(b[0]) if k_dim else 0
            b_t = [[float(b[k][n]) for k in range(k_dim)] for n in range(n_dim)]
            return [
                [math.fsum(float(x) * y for x, y in zip(a_row, b_col)) for b_col in b_t]
                for a_row in a
            ]
        """
    ).lstrip(),
    "softmax": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _softmax_rec(x):
            if not x:
                return []
            if isinstance(x[0], (list, tuple)):
                return [_softmax_rec(sub) for sub in x]
            m = max(float(v) for v in x)
            exps = [math.exp(max(-80.0, float(v) - m)) for v in x]
            denom = math.fsum(exps) or 1.0
            return [e / denom for e in exps]

        def run_kernel(x, **kwargs):
            return _softmax_rec(x)
        """
    ).lstrip(),
    "rope": textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _bget(arr, b, h, s, j):
            # Support [S, half] or [B, H_or_1, S_or_1, half] broadcastable to [B, H, S, half]
            if isinstance(arr[0], (list, tuple)) and isinstance(arr[0][0], (list, tuple)):
                a_b = arr[b if len(arr) > 1 else 0]
                a_h = a_b[h if len(a_b) > 1 else 0]
                a_s = a_h[s if len(a_h) > 1 else 0]
                return float(a_s[j])
            a_s = arr[s if len(arr) > 1 else 0]
            return float(a_s[j])

        def run_kernel(x, cos, sin, **kwargs):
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
        """
    ).lstrip(),
    "causal_attn": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def run_kernel(q, k, v, **kwargs):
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
                        row = [
                            math.fsum(probs[j] * float(vh[j][c]) for j in range(limit))
                            for c in range(d)
                        ]
                        h_out.append(row)
                    b_out.append(h_out)
                out.append(b_out)
            return out
        """
    ).lstrip(),
    "gelu_tanh": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1
        _SQRT_2_OVER_PI = math.sqrt(2.0 / math.pi)

        def _gelu_rec(x):
            if isinstance(x, (list, tuple)):
                return [_gelu_rec(item) for item in x]
            v = float(x)
            return 0.5 * v * (1.0 + math.tanh(_SQRT_2_OVER_PI * (v + 0.044715 * v * v * v)))

        def run_kernel(x, **kwargs):
            return _gelu_rec(x)
        """
    ).lstrip(),
    "scale_add": textwrap.dedent(
        """
        REPLACED_COUNT = 1

        def _scale_add_rec(x, y, alpha, beta):
            if isinstance(x, (list, tuple)):
                return [_scale_add_rec(a, b, alpha, beta) for a, b in zip(x, y)]
            return alpha * float(x) + beta * float(y)

        def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):
            return _scale_add_rec(x, y, float(alpha), float(beta))
        """
    ).lstrip(),
    "silu_mul": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _silu_mul_rec(g, u):
            if isinstance(g, (list, tuple)):
                return [_silu_mul_rec(a, b) for a, b in zip(g, u)]
            gv = float(g)
            uv = float(u)
            clamped = max(-60.0, min(60.0, gv))
            sig = 1.0 / (1.0 + math.exp(-clamped))
            return (gv * sig) * uv

        def run_kernel(gate, up, **kwargs):
            return _silu_mul_rec(gate, up)
        """
    ).lstrip(),
    "vec_dot": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def run_kernel(a, b, **kwargs):
            if a and isinstance(a[0], (list, tuple)):
                return [
                    math.fsum(float(x) * float(y) for x, y in zip(ra, rb))
                    for ra, rb in zip(a, b)
                ]
            return [math.fsum(float(x) * float(y) for x, y in zip(a, b))]
        """
    ).lstrip(),
    "rmsnorm": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _rms_rec(x, weight, eps):
            if not x:
                return []
            if isinstance(x[0], (list, tuple)):
                return [_rms_rec(row, weight, eps) for row in x]
            ms = math.fsum(float(v) * float(v) for v in x) / len(x)
            inv = 1.0 / math.sqrt(ms + eps)
            return [(float(v) * inv) * float(w) for v, w in zip(x, weight)]

        def run_kernel(x, weight, eps=1e-6, **kwargs):
            return _rms_rec(x, weight, float(eps))
        """
    ).lstrip(),
    "layernorm": textwrap.dedent(
        """
        import math
        REPLACED_COUNT = 1

        def _ln_rec(x, weight, bias, eps):
            if not x:
                return []
            if isinstance(x[0], (list, tuple)):
                return [_ln_rec(row, weight, bias, eps) for row in x]
            mean = math.fsum(float(v) for v in x) / len(x)
            var = math.fsum((float(v) - mean) ** 2 for v in x) / len(x)
            inv = 1.0 / math.sqrt(var + eps)
            return [((float(v) - mean) * inv) * float(w) + float(b) for v, w, b in zip(x, weight, bias)]

        def run_kernel(x, weight, bias, eps=1e-5, **kwargs):
            return _ln_rec(x, weight, bias, float(eps))
        """
    ).lstrip(),
}

_COMPILED_PYTHON_OPS: dict[str, Callable[..., Any]] = {}


def reference_python_source(op_family: str) -> str:
    """Return exact prompt-faithful pure-stdlib Python reference source for ``op_family``."""
    if op_family not in _PYTHON_REFERENCE_SOURCES:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    return _PYTHON_REFERENCE_SOURCES[op_family]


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
    if op_family not in _PYTHON_REFERENCE_SOURCES:
        raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")
    cached = _COMPILED_PYTHON_OPS.get(op_family)
    if cached is not None:
        return cached
    ns: dict[str, Any] = {}
    exec(compile(_PYTHON_REFERENCE_SOURCES[op_family], f"<ref_{op_family}>", "exec"), ns, ns)
    fn = ns["run_kernel"]
    _COMPILED_PYTHON_OPS[op_family] = fn
    return fn


def _numel(shape: Sequence[int]) -> int:
    n = 1
    for d in shape:
        n *= int(d)
    return n


def _timed_inputs_for_spec(
    spec: KernelTaskSpec,
    *,
    backend: str,
) -> tuple[list[tuple[tuple[int, ...], str]], list[str], int | None, int, list[str]]:
    """Return ``(input_specs, input_kinds, slot_upper, num_outputs, output_dtypes)`` for timed cases."""
    fam = spec.op_family
    dt = spec.dtype
    all_in = list(spec.inputs) + list(spec.weights)
    num_out = len(spec.outputs)
    out_dts = [o_dt for _, o_dt in spec.outputs]

    if backend == "cuda_torch":
        kinds = ["float"] * len(all_in)
        slot_upper: int | None = None
        if fam == "dequantize_g64":
            kinds = ["int8", "positive_scale"]
        elif fam == "kv_append":
            kinds = ["float", "float", "slot_indices"]
            slot_upper = int(all_in[0][0][0])
        return all_in, kinds, slot_upper, num_out, out_dts

    # For pure-Python CPU evaluation, use exact prompt shapes whenever tractable,
    # otherwise deterministically scale down outer dimensions while preserving exact
    # argument count, tensor rank, broadcasting structure, and group-64 invariants.
    total_elems = sum(_numel(shp) for shp, _ in all_in)
    if fam in {"scale_add", "silu_mul", "gelu_tanh", "rmsnorm", "layernorm", "vec_dot", "topk8", "rope"} and total_elems <= 8192:
        kinds = ["float"] * len(all_in)
        return all_in, kinds, None, num_out, out_dts

    if fam == "dequantize_g64":
        q_dt = spec.inputs[0][1]
        return [((4, 128), q_dt), ((4, 2), dt)], ["int8", "positive_scale"], None, 1, [dt]
    if fam == "quantize_g64":
        return [((4, 128), dt)], ["float"], None, 2, ["int8", dt]
    if fam == "topk8":
        return [((4, 64), dt)], ["float"], None, 2, [dt, "int32"]
    if fam == "kv_append":
        return [((16, 4, 16), dt), ((4, 4, 16), dt), ((4,), "int32")], ["float", "float", "slot_indices"], 16, 1, [dt]
    if fam == "gemv":
        return [((4, 32), dt), ((16, 32), dt)], ["float", "float"], None, 1, [dt]
    if fam == "gemm":
        return [((8, 16), dt), ((16, 8), dt)], ["float", "float"], None, 1, [dt]
    if fam == "softmax":
        return [((4, 256), dt)], ["float"], None, 1, [dt]
    if fam == "rope":
        return [((1, 4, 16, 32), dt), ((16, 16), dt), ((16, 16), dt)], ["float", "float", "float"], None, 1, [dt]
    if fam == "causal_attn":
        return [((1, 2, 8, 16), dt), ((1, 2, 8, 16), dt), ((1, 2, 8, 16), dt)], ["float", "float", "float"], None, 1, [dt]
    if fam == "gelu_tanh":
        return [((4, 256), dt)], ["float"], None, 1, [dt]
    if fam == "scale_add":
        return [((4, 256), dt), ((4, 256), dt)], ["float", "float"], None, 1, [dt]
    if fam == "silu_mul":
        return [((4, 256), dt), ((4, 256), dt)], ["float", "float"], None, 1, [dt]
    if fam == "vec_dot":
        return [((8, 128), dt), ((8, 128), dt)], ["float", "float"], None, 1, [dt]
    if fam == "rmsnorm":
        return [((4, 256), dt), ((256,), dt)], ["float", "float"], None, 1, [dt]
    if fam == "layernorm":
        return [((4, 256), dt), ((256,), dt), ((256,), dt)], ["float", "float", "float"], None, 1, [dt]
    raise ValueError(f"Unsupported kernel-bench op_family: {fam!r}")


def _family_case(
    *,
    stage: str,
    case_id: str,
    dtype: str,
    input_specs: list[tuple[tuple[int, ...], str]],
    seed: int,
    regime: str = "standard",
    repeats: int = 1,
    timed: bool = False,
    num_outputs: int = 1,
    output_dtypes: list[str] | None = None,
    input_kinds: list[str] | None = None,
    slot_upper: int | None = None,
) -> dict[str, Any]:
    return {
        "stage": stage,
        "case_id": case_id,
        "dtype": dtype,
        "input_specs": input_specs,
        "input_kinds": input_kinds or ["float"] * len(input_specs),
        "slot_upper": slot_upper,
        "seed": seed,
        "regime": regime,
        "repeats": repeats,
        "num_outputs": num_outputs,
        "output_dtypes": output_dtypes or [dtype] * num_outputs,
        "timed": timed,
    }


def _family_stage_shapes(
    op_family: str,
    dtype: str,
    variant: str,
) -> tuple[list[tuple[tuple[int, ...], str]], list[str], int | None, int, list[str]]:
    """Return stage-appropriate multi-input shapes respecting every op family's invariants."""
    if op_family == "dequantize_g64":
        dims = {
            "smoke": (2, 64),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (3, 192),
            "edge_1": (5, 128),
            "edge_2": (7, 64),
        }[variant]
        m, k = dims
        return [((m, k), "int8"), ((m, k // 64), dtype)], ["int8", "positive_scale"], None, 1, [dtype]

    if op_family == "quantize_g64":
        dims = {
            "smoke": (2, 64),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (3, 192),
            "edge_1": (5, 128),
            "edge_2": (7, 64),
        }[variant]
        return [(dims, dtype)], ["float"], None, 2, ["int8", dtype]

    if op_family == "topk8":
        dims = {
            "smoke": (2, 16),
            "sweep_0": (2, 32),
            "sweep_1": (4, 64),
            "adv": (2, 16),
            "det": (2, 32),
            "edge_0": (1, 127),
            "edge_1": (2, 257),
            "edge_2": (3, 19),
        }[variant]
        return [(dims, dtype)], ["float"], None, 2, [dtype, "int32"]

    if op_family == "kv_append":
        cfg = {
            "smoke": (8, 2, 2, 8),
            "sweep_0": (8, 2, 2, 8),
            "sweep_1": (16, 3, 2, 16),
            "adv": (8, 2, 2, 8),
            "det": (8, 2, 2, 8),
            "edge_0": (13, 5, 3, 7),
            "edge_1": (19, 3, 2, 11),
            "edge_2": (11, 4, 5, 13),
        }[variant]
        s_slots, bsz, heads, hdim = cfg
        return (
            [((s_slots, heads, hdim), dtype), ((bsz, heads, hdim), dtype), ((bsz,), "int32")],
            ["float", "float", "slot_indices"],
            s_slots,
            1,
            [dtype],
        )

    if op_family == "gemv":
        m, k, n = {
            "smoke": (1, 16, 8),
            "sweep_0": (1, 16, 8),
            "sweep_1": (2, 32, 16),
            "adv": (2, 16, 8),
            "det": (2, 16, 8),
            "edge_0": (1, 127, 7),
            "edge_1": (3, 31, 11),
            "edge_2": (5, 19, 13),
        }[variant]
        return [((m, k), dtype), ((n, k), dtype)], ["float", "float"], None, 1, [dtype]

    if op_family == "gemm":
        m, k, n = {
            "smoke": (4, 8, 6),
            "sweep_0": (4, 8, 6),
            "sweep_1": (8, 16, 8),
            "adv": (4, 8, 6),
            "det": (4, 8, 6),
            "edge_0": (7, 13, 11),
            "edge_1": (5, 19, 7),
            "edge_2": (11, 17, 5),
        }[variant]
        return [((m, k), dtype), ((k, n), dtype)], ["float", "float"], None, 1, [dtype]

    if op_family == "softmax":
        dims = {
            "smoke": (2, 32),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (1, 1023),
            "edge_1": (1, 1537),
            "edge_2": (3, 127),
        }[variant]
        return [(dims, dtype)], ["float"], None, 1, [dtype]

    if op_family == "rope":
        b, h, s, d = {
            "smoke": (1, 2, 4, 16),
            "sweep_0": (1, 2, 4, 16),
            "sweep_1": (2, 2, 8, 32),
            "adv": (1, 2, 4, 16),
            "det": (1, 2, 4, 16),
            "edge_0": (1, 3, 17, 16),
            "edge_1": (1, 5, 13, 24),
            "edge_2": (2, 3, 7, 12),
        }[variant]
        return [((b, h, s, d), dtype), ((s, d // 2), dtype), ((s, d // 2), dtype)], ["float", "float", "float"], None, 1, [dtype]

    if op_family == "causal_attn":
        b, h, s, d = {
            "smoke": (1, 2, 4, 8),
            "sweep_0": (1, 2, 4, 8),
            "sweep_1": (1, 2, 8, 16),
            "adv": (1, 2, 4, 8),
            "det": (1, 2, 4, 8),
            "edge_0": (1, 3, 7, 11),
            "edge_1": (2, 3, 5, 13),
            "edge_2": (1, 2, 11, 7),
        }[variant]
        shp = (b, h, s, d)
        return [(shp, dtype), (shp, dtype), (shp, dtype)], ["float", "float", "float"], None, 1, [dtype]

    if op_family == "gelu_tanh":
        dims = {
            "smoke": (2, 32),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (1, 1023),
            "edge_1": (1, 1537),
            "edge_2": (3, 127),
        }[variant]
        return [(dims, dtype)], ["float"], None, 1, [dtype]

    if op_family in {"scale_add", "silu_mul"}:
        dims = {
            "smoke": (2, 32),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (1, 1023),
            "edge_1": (1, 1537),
            "edge_2": (3, 127),
        }[variant]
        return [(dims, dtype), (dims, dtype)], ["float", "float"], None, 1, [dtype]

    if op_family == "vec_dot":
        dims = {
            "smoke": (4, 32),
            "sweep_0": (4, 64),
            "sweep_1": (8, 128),
            "adv": (4, 64),
            "det": (4, 64),
            "edge_0": (3, 1023),
            "edge_1": (2, 1537),
            "edge_2": (7, 127),
        }[variant]
        return [(dims, dtype), (dims, dtype)], ["float", "float"], None, 1, [dtype]

    if op_family == "rmsnorm":
        m, d = {
            "smoke": (2, 32),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (1, 1023),
            "edge_1": (1, 1537),
            "edge_2": (3, 127),
        }[variant]
        return [((m, d), dtype), ((d,), dtype)], ["float", "float"], None, 1, [dtype]

    if op_family == "layernorm":
        m, d = {
            "smoke": (2, 32),
            "sweep_0": (2, 64),
            "sweep_1": (4, 128),
            "adv": (2, 64),
            "det": (2, 64),
            "edge_0": (1, 1023),
            "edge_1": (1, 1537),
            "edge_2": (3, 127),
        }[variant]
        return [((m, d), dtype), ((d,), dtype), ((d,), dtype)], ["float", "float", "float"], None, 1, [dtype]

    raise ValueError(f"Unsupported kernel-bench op_family: {op_family!r}")


def build_family_case_specs(
    spec: KernelTaskSpec,
    *,
    backend: str = "python_array",
    quick: bool = False,
    base_seed: int = 1337,
    timed_rounds: int | None = None,
) -> tuple[list[dict[str, Any]], list[str]]:
    """Build exact multi-input shaped verification cases for one ``KernelTaskSpec``."""
    fam = spec.op_family
    eff_timed_rounds = int(timed_rounds) if timed_rounds is not None else 5
    cases: list[dict[str, Any]] = []
    skipped: list[str] = []

    # Stage 1: smoke
    in_s, kinds, slot_u, n_out, out_dts = _family_stage_shapes(fam, "fp32", "smoke")
    cases.append(
        _family_case(
            stage="smoke",
            case_id="smoke_0",
            dtype="fp32",
            input_specs=in_s,
            input_kinds=kinds,
            slot_upper=slot_u,
            seed=base_seed + 1,
            num_outputs=n_out,
            output_dtypes=out_dts,
        )
    )

    if quick:
        skipped.extend(
            ["shape_dtype_sweep", "adversarial_stability", "determinism", "edge_shapes"]
        )
    else:
        # Stage 2: shape x dtype sweep (real fp16, bf16, fp32)
        idx = 0
        for dt in ("fp16", "bf16", "fp32"):
            for var in ("sweep_0", "sweep_1"):
                in_s, kinds, slot_u, n_out, out_dts = _family_stage_shapes(fam, dt, var)
                cases.append(
                    _family_case(
                        stage="shape_dtype_sweep",
                        case_id=f"sweep_{dt}_{var}_{idx}",
                        dtype=dt,
                        input_specs=in_s,
                        input_kinds=kinds,
                        slot_upper=slot_u,
                        seed=base_seed + 100 + idx,
                        num_outputs=n_out,
                        output_dtypes=out_dts,
                    )
                )
                idx += 1

        # Stage 3: adversarial numerical stability
        for a_idx, regime in enumerate(ADVERSARIAL_CASES):
            in_s, kinds, slot_u, n_out, out_dts = _family_stage_shapes(fam, "fp32", "adv")
            cases.append(
                _family_case(
                    stage="adversarial_stability",
                    case_id=f"adv_{regime}",
                    dtype="fp32",
                    input_specs=in_s,
                    input_kinds=kinds,
                    slot_upper=slot_u,
                    seed=base_seed + 200 + a_idx,
                    regime=regime,
                    num_outputs=n_out,
                    output_dtypes=out_dts,
                )
            )

        # Stage 4: bitwise determinism (3x identical seeded runs)
        in_s, kinds, slot_u, n_out, out_dts = _family_stage_shapes(fam, "fp32", "det")
        cases.append(
            _family_case(
                stage="determinism",
                case_id="det_0",
                dtype="fp32",
                input_specs=in_s,
                input_kinds=kinds,
                slot_upper=slot_u,
                seed=base_seed + 300,
                repeats=3,
                num_outputs=n_out,
                output_dtypes=out_dts,
            )
        )

        # Stage 5: non-power-of-2 / prime edge shapes
        for e_idx, var in enumerate(("edge_0", "edge_1", "edge_2")):
            in_s, kinds, slot_u, n_out, out_dts = _family_stage_shapes(fam, spec.dtype, var)
            cases.append(
                _family_case(
                    stage="edge_shapes",
                    case_id=f"edge_{e_idx}",
                    dtype=spec.dtype,
                    input_specs=in_s,
                    input_kinds=kinds,
                    slot_upper=slot_u,
                    seed=base_seed + 400 + e_idx,
                    num_outputs=n_out,
                    output_dtypes=out_dts,
                )
            )

    # Timed stage: distinct fresh seeded inputs per repeat!
    t_in_s, t_kinds, t_slot_u, t_n_out, t_out_dts = _timed_inputs_for_spec(spec, backend=backend)
    for rep_idx in range(max(1, eff_timed_rounds)):
        cases.append(
            _family_case(
                stage="timed",
                case_id=f"timed_fresh_{rep_idx}",
                dtype=spec.dtype,
                input_specs=t_in_s,
                input_kinds=t_kinds,
                slot_upper=t_slot_u,
                seed=base_seed + 9001 + rep_idx * 1009,
                repeats=1,
                timed=True,
                num_outputs=t_n_out,
                output_dtypes=t_out_dts,
            )
        )
    return cases, skipped


def _geomean(values: Sequence[float]) -> float | None:
    positives = [float(v) for v in values if math.isfinite(float(v)) and float(v) > 0.0]
    if not positives:
        return None
    return math.exp(math.fsum(math.log(v) for v in positives) / len(positives))


def _metrics_for_grades(grades: Sequence[KernelBenchGrade]) -> dict[str, Any]:
    total = len(grades)
    if total == 0:
        return {
            "count": 0,
            "compile_rate": 0.0,
            "parity_rate": 0.0,
            "fast_p_1_2x": 0.0,
            "fast_p_1_5x": 0.0,
            "fast_p_2_0x": 0.0,
            "geomean_speedup": None,
        }
    compiled = sum(1 for g in grades if g.compiled)
    parity = sum(1 for g in grades if g.parity_passed)
    fast_1_2 = sum(
        1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 1.2
    )
    fast_1_5 = sum(
        1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 1.5
    )
    fast_2_0 = sum(
        1 for g in grades if g.parity_passed and g.speedup is not None and g.speedup >= 2.0
    )
    verified_speedups = [
        float(g.speedup)
        for g in grades
        if g.parity_passed and g.speedup is not None and g.speedup > 0.0
    ]
    gm = _geomean(verified_speedups)
    return {
        "count": total,
        "compile_rate": round(compiled / total, 6),
        "parity_rate": round(parity / total, 6),
        "fast_p_1_2x": round(fast_1_2 / total, 6),
        "fast_p_1_5x": round(fast_1_5 / total, 6),
        "fast_p_2_0x": round(fast_2_0 / total, 6),
        "geomean_speedup": round(gm, 6) if gm is not None else None,
    }


def summarize_kernel_bench(
    grades: Sequence[KernelBenchGrade],
    *,
    baseline_parity: Sequence[int | bool] | None = None,
    baseline_speedups: Sequence[float] | None = None,
    alpha: float = ALPHA,
) -> dict[str, Any]:
    """Compute strictly decoupled benchmark metrics, per-family breakdowns, and paired stats."""
    overall = _metrics_for_grades(grades)
    by_family: dict[str, list[KernelBenchGrade]] = {}
    for g in grades:
        by_family.setdefault(g.op_family, []).append(g)

    per_family = {
        fam: _metrics_for_grades(by_family[fam])
        for fam in sorted(by_family)
    }

    paired_stats: dict[str, Any] = {}
    if baseline_parity is not None and len(baseline_parity) == len(grades) and grades:
        cand_parity = [1 if g.parity_passed else 0 for g in grades]
        paired_stats["parity"] = paired_verdict_statistics(
            [1 if x else 0 for x in baseline_parity],
            cand_parity,
            alpha=alpha,
        )
    if baseline_speedups is not None and len(baseline_speedups) == len(grades) and grades:
        # Compare continuous speedups on items where candidate passed parity (else 0.0).
        cand_sp = [
            float(g.speedup) if (g.parity_passed and g.speedup is not None) else 0.0
            for g in grades
        ]
        paired_stats["speedup"] = continuous_paired_test(
            [float(x) for x in baseline_speedups],
            cand_sp,
            higher_is_better=True,
            alpha=alpha,
        )

    return {
        "total_tasks": overall["count"],
        "compile_rate": overall["compile_rate"],
        "parity_rate": overall["parity_rate"],
        "fast_p_1_2x": overall["fast_p_1_2x"],
        "fast_p_1_5x": overall["fast_p_1_5x"],
        "fast_p_2_0x": overall["fast_p_2_0x"],
        "geomean_speedup": overall["geomean_speedup"],
        "per_family": per_family,
        "paired_stats": paired_stats or None,
    }


class KernelBenchEnvironment(RolloutEnvironment):
    """Open 15-family LLM-inference GPU kernel benchmark RL environment (``env:kernel-bench``).

    100% pure stdlib at import, ``__init__()``, and ``.tasks()``.
    """

    name = "kernel-bench"
    title = "GPU Kernel Benchmark (15 Families)"
    description = (
        "60 deterministic LLM-inference kernel optimization tasks across 15 bottleneck "
        "op families with parent-graded parity, physical roofline floor, and decoupled speedup metrics."
    )
    multi_turn = False
    max_turns = 1

    def __init__(
        self,
        *,
        families: Sequence[str] | None = None,
        roofline: RooflineMeasurement | None = None,
        isolation: str = "subprocess_local",
        backend: str = "python_array",
        baseline_us_by_task: Mapping[str, float] | None = None,
    ) -> None:
        self._families = tuple(families) if families is not None else KERNEL_BENCH_FAMILIES
        self._catalog = build_kernel_bench_catalog(self._families)
        self._spec_by_id = {spec.task_id: spec for spec in self._catalog}
        self._roofline = roofline
        self._isolation = isolation
        self._backend = backend
        self._baseline_us_by_task = dict(baseline_us_by_task or {})

    @property
    def catalog(self) -> list[KernelTaskSpec]:
        return list(self._catalog)

    def tasks(self) -> list[EnvironmentTask]:
        out: list[EnvironmentTask] = []
        is_cuda = self._backend == "cuda_torch"
        sys_prompt = _SYSTEM_PROMPT_CUDA if is_cuda else _SYSTEM_PROMPT_PYTHON
        for spec in self._catalog:
            meta = spec.as_dict()
            meta["backend"] = self._backend
            if is_cuda:
                ref_src = reference_torch_source(spec.op_family)
                prompt = (
                    f"Optimize GPU kernel for op family `{spec.op_family}` "
                    f"(task `{spec.task_id}`, profile `{spec.shape_label}`, dtype `{spec.dtype}`).\n"
                    f"Execution backend: `cuda_torch` (inputs are `torch.Tensor` on CUDA; full catalog shapes).\n"
                    f"Inputs: {spec.inputs}\n"
                    f"Weights: {spec.weights}\n"
                    f"Outputs: {spec.outputs}\n"
                    f"Minimum bytes touched: {spec.bytes_touched}\n\n"
                    f"Runnable PyTorch CUDA reference (pasting this passes parity):\n"
                    f"```python\n{ref_src}```\n\n"
                    f"Return a single fenced ```python block defining `REPLACED_COUNT = 1` and "
                    f"`run_kernel(*inputs, **kwargs)` matching the exact reference signature and output shapes."
                )
            else:
                graded_in, _, _, num_out, out_dts = _timed_inputs_for_spec(spec, backend="python_array")
                ref_py = reference_python_source(spec.op_family)
                meta["graded_inputs"] = [[list(s), dt] for s, dt in graded_in]
                meta["reference_python_code"] = ref_py
                prompt = (
                    f"Optimize kernel for op family `{spec.op_family}` "
                    f"(task `{spec.task_id}`, profile `{spec.shape_label}`, dtype `{spec.dtype}`).\n"
                    f"Execution backend: `python_array` (inputs are nested Python lists of floats/ints; no torch).\n"
                    f"Graded timed input shapes: {graded_in}\n"
                    f"Number of outputs: {num_out} (dtypes: {out_dts})\n"
                    f"Catalog reference shapes (for GPU scaling context): inputs={spec.inputs}, weights={spec.weights}, outputs={spec.outputs}\n\n"
                    f"Runnable pure-Python reference (pasting this passes parity):\n"
                    f"```python\n{ref_py}```\n\n"
                    f"Return a single fenced ```python block defining `REPLACED_COUNT = 1` and "
                    f"`run_kernel(*inputs, **kwargs)` accepting nested Python lists matching the exact reference signature and output shapes."
                )
            out.append(
                EnvironmentTask(
                    prompt=prompt,
                    answer=spec.op_family,
                    metadata=meta,
                    task_id=spec.task_id,
                    system_prompt=sys_prompt,
                )
            )
        return out

    def grade(
        self,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any],
        *,
        evaluator: Callable[[str, KernelTaskSpec], VerificationReceipt] | None = None,
        roofline: RooflineMeasurement | None = None,
        quick: bool = False,
        baseline_us: float | None = None,
    ) -> KernelBenchGrade:
        """Grade one completion using prompt-faithful parent-only verification and real baseline timing."""
        row = task_row(task)
        task_id = str(row.get("task_id") or "")
        op_family = str(row.get("op_family") or row.get("answer") or "")
        spec = self._spec_by_id.get(task_id)
        if spec is None:
            matching = [s for s in self._catalog if s.op_family == op_family]
            if not matching:
                return KernelBenchGrade(
                    task_id=task_id,
                    op_family=op_family,
                    compiled=False,
                    parity_passed=False,
                    speedup=None,
                    candidate_us=None,
                    baseline_us=None,
                    reward=0.0,
                    error_class="unknown_task",
                )
            spec = matching[0]

        raw_text = completion_text(completion)
        stripped = strip_think_block(raw_text)
        if stripped is None:
            return KernelBenchGrade(
                task_id=spec.task_id,
                op_family=spec.op_family,
                compiled=False,
                parity_passed=False,
                speedup=None,
                candidate_us=None,
                baseline_us=None,
                reward=0.0,
                error_class="truncated_reasoning",
            )

        code = extract_fenced_block(stripped, ("python", "py", "")) or stripped.strip()
        if not code:
            return KernelBenchGrade(
                task_id=spec.task_id,
                op_family=spec.op_family,
                compiled=False,
                parity_passed=False,
                speedup=None,
                candidate_us=None,
                baseline_us=None,
                reward=0.0,
                error_class="empty_candidate",
            )

        eff_baseline = baseline_us if baseline_us is not None else self._baseline_us_by_task.get(spec.task_id)
        if evaluator is not None:
            receipt = evaluator(code, spec)
        else:
            case_specs, skipped = build_family_case_specs(
                spec,
                backend=self._backend,
                quick=quick,
                timed_rounds=5,
            )
            base_src = (
                reference_torch_source(spec.op_family)
                if self._backend == "cuda_torch"
                else reference_python_source(spec.op_family)
            )
            receipt = verify_kernel_candidate(
                candidate_source=code,
                reference_fn=None if self._backend == "cuda_torch" else reference_python_op(spec.op_family),
                reference_source=reference_torch_source(spec.op_family) if self._backend == "cuda_torch" else None,
                op_family=spec.op_family,
                bytes_touched=None,  # Computed dynamically from actual timed input & output tensors!
                roofline=roofline or self._roofline,
                case_specs=case_specs,
                skipped_stages_override=skipped,
                baseline_us=eff_baseline,
                baseline_source=base_src if eff_baseline is None else None,
                quick=quick,
                isolation=self._isolation,
                backend=self._backend,
                timeout_s=120.0 if self._backend == "cuda_torch" else 30.0,
            )

        parity_ok = bool(receipt.correct and receipt.status == "PASS")
        timing = receipt.timing
        valid_timing = bool(parity_ok and timing is not None and timing.valid)
        speedup = timing.speedup if valid_timing and timing is not None else None
        cand_us = timing.candidate_us if valid_timing and timing is not None else None
        base_us = timing.baseline_us if timing is not None else eff_baseline

        # Reward shaping: 0.0 unless full parity passes; bonus only for valid speedup > 1.0.
        if not parity_ok:
            reward = 0.0
        elif speedup is not None and speedup > 1.0:
            # 0.5 for verified parity + up to 0.5 smooth log speedup bonus (saturating near 4x).
            bonus = min(0.5, 0.5 * (math.log2(speedup) / 2.0))
            reward = 0.5 + bonus
        else:
            reward = 0.5

        return KernelBenchGrade(
            task_id=spec.task_id,
            op_family=spec.op_family,
            compiled=receipt.compiled,
            parity_passed=parity_ok,
            speedup=speedup,
            candidate_us=cand_us,
            baseline_us=base_us,
            reward=reward,
            error_class=receipt.error_class,
            receipt=receipt,
        )

    def score(
        self,
        state: Any,
        completion: Any,
        task: EnvironmentTask | Mapping[str, Any] | None = None,
    ) -> float:
        resolved_task = task if task is not None else (
            state["task"] if isinstance(state, Mapping) and "task" in state else state
        )
        return self.grade(completion, resolved_task).reward

    def summarize_results(
        self,
        grades: Sequence[KernelBenchGrade],
        *,
        baseline_parity: Sequence[int | bool] | None = None,
        baseline_speedups: Sequence[float] | None = None,
        alpha: float = ALPHA,
    ) -> dict[str, Any]:
        return summarize_kernel_bench(
            grades,
            baseline_parity=baseline_parity,
            baseline_speedups=baseline_speedups,
            alpha=alpha,
        )
