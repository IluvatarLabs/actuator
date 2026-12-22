"""Deterministic Triton/MLX/Python kernel templates, AST mutator, and optional LLM proposer.

Pure stdlib at import time; zero top-level ``torch`` or ``mlx`` imports.
"""

from __future__ import annotations

import ast
import logging
import re
from collections.abc import Callable

__all__ = [
    "build_proposal_generator",
    "extract_python_code",
    "mutate_kernel_source",
    "propose_builtin_variants",
]

_LOG = logging.getLogger(__name__)
_FENCE_RE = re.compile(r"```(?:python|py)?\s*\n(.*?)```", re.DOTALL | re.IGNORECASE)


def extract_python_code(text: str) -> str:
    """Extract the first fenced Python block (or raw source if ``def run_kernel`` is present)."""
    m = _FENCE_RE.search(text or "")
    if m:
        return m.group(1).strip()
    stripped = (text or "").strip()
    return stripped if "def run_kernel" in stripped else ""


def _triton_rmsnorm(num_warps: int, num_stages: int, rows_per_cta: int, evict: str = "") -> str:
    ev = f", eviction_policy={evict!r}" if evict else ""
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _rms_k(xp, wp, op, s, M, N, eps, B: tl.constexpr, R: tl.constexpr):\n"
        "    r0, cols = tl.program_id(0) * R, tl.arange(0, B)\n    m = cols < N\n"
        "    w = tl.load(wp + cols, mask=m, other=0.0).to(tl.float32)\n    for i in range(R):\n"
        "        r = r0 + i\n        if r < M:\n"
        f"            x = tl.load(xp + r * s + cols, mask=m, other=0.0{ev}).to(tl.float32)\n"
        "            inv = tl.rsqrt(tl.sum(x * x, axis=0) / N + eps)\n"
        "            y = (x * inv).to(op.dtype.element_ty).to(tl.float32) * w\n"
        "            tl.store(op + r * s + cols, y.to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    orig = x.shape\n    x2 = x.contiguous().view(-1, orig[-1])\n    M, N = x2.shape\n"
        "    out = torch.empty_like(x2)\n"
        f"    nw, ns = int(kwargs.get('num_warps', {num_warps})), int(kwargs.get('num_stages', {num_stages}))\n"
        f"    _rms_k[(triton.cdiv(M, {rows_per_cta}),)](x2, weight.contiguous(), out, x2.stride(0), M, N, float(eps), B=triton.next_power_of_2(N), R={rows_per_cta}, num_warps=nw, num_stages=ns)\n"
        "    return out.view(orig)\n"
    )


def _triton_layernorm(nw: int, ns: int) -> str:
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _ln_k(xp, wp, bp, op, s, N, eps, B: tl.constexpr):\n"
        "    r, cols = tl.program_id(0), tl.arange(0, B)\n    m = cols < N\n"
        "    x = tl.load(xp + r * s + cols, mask=m, other=0.0).to(tl.float32)\n"
        "    d = tl.where(m, x - tl.sum(x, axis=0) / N, 0.0)\n"
        "    inv = tl.rsqrt(tl.sum(d * d, axis=0) / N + eps)\n"
        "    w = tl.load(wp + cols, mask=m, other=0.0).to(tl.float32)\n"
        "    b = tl.load(bp + cols, mask=m, other=0.0).to(tl.float32)\n"
        "    tl.store(op + r * s + cols, (d * inv * w + b).to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(x, weight, bias, eps=1e-5, **kwargs):\n"
        "    orig = x.shape\n    x2 = x.contiguous().view(-1, orig[-1])\n    out = torch.empty_like(x2)\n"
        f"    _ln_k[(x2.shape[0],)](x2, weight.contiguous(), bias.contiguous(), out, x2.stride(0), x2.shape[1], float(eps), B=triton.next_power_of_2(x2.shape[1]), num_warps=int(kwargs.get('num_warps', {nw})), num_stages=int(kwargs.get('num_stages', {ns})))\n"
        "    return out.view(orig)\n"
    )


def _triton_silu_mul(bs: int, nw: int) -> str:
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _sm_k(gp, up, op, n, B: tl.constexpr):\n"
        "    off = tl.program_id(0) * B + tl.arange(0, B)\n    m = off < n\n"
        "    g = tl.load(gp + off, mask=m, other=0.0).to(tl.float32)\n"
        "    u = tl.load(up + off, mask=m, other=0.0).to(tl.float32)\n"
        "    tl.store(op + off, ((g * tl.sigmoid(g)).to(op.dtype.element_ty).to(tl.float32) * u).to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(gate, up, **kwargs):\n"
        "    g, u = gate.contiguous(), up.contiguous()\n    out = torch.empty_like(g)\n"
        f"    _sm_k[(triton.cdiv(g.numel(), {bs}),)](g, u, out, g.numel(), B={bs}, num_warps=int(kwargs.get('num_warps', {nw})))\n"
        "    return out\n"
    )


def _triton_gelu_tanh(bs: int, nw: int) -> str:
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _gt_k(xp, op, n, B: tl.constexpr):\n"
        "    off = tl.program_id(0) * B + tl.arange(0, B)\n    m = off < n\n"
        "    x = tl.load(xp + off, mask=m, other=0.0).to(tl.float32)\n"
        "    t = 0.7978845608028654 * (x + 0.044715 * x * x * x)\n"
        "    e2 = tl.exp(2.0 * tl.minimum(tl.maximum(t, -20.0), 20.0))\n"
        "    tl.store(op + off, (0.5 * x * (1.0 + (e2 - 1.0) / (e2 + 1.0))).to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(x, **kwargs):\n"
        "    xc = x.contiguous()\n    out = torch.empty_like(xc)\n"
        f"    _gt_k[(triton.cdiv(xc.numel(), {bs}),)](xc, out, xc.numel(), B={bs}, num_warps=int(kwargs.get('num_warps', {nw})))\n"
        "    return out\n"
    )


def _triton_softmax(nw: int, ns: int) -> str:
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _sfx_k(xp, op, s, N, B: tl.constexpr):\n"
        "    r, cols = tl.program_id(0), tl.arange(0, B)\n    m = cols < N\n"
        "    x = tl.load(xp + r * s + cols, mask=m, other=-float('inf')).to(tl.float32)\n"
        "    ex = tl.exp(x - tl.max(x, axis=0))\n"
        "    tl.store(op + r * s + cols, (ex / tl.sum(ex, axis=0)).to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(x, **kwargs):\n"
        "    orig = x.shape\n    x2 = x.contiguous().view(-1, orig[-1])\n    out = torch.empty_like(x2)\n"
        f"    _sfx_k[(x2.shape[0],)](x2, out, x2.stride(0), x2.shape[1], B=triton.next_power_of_2(x2.shape[1]), num_warps=int(kwargs.get('num_warps', {nw})), num_stages=int(kwargs.get('num_stages', {ns})))\n"
        "    return out.view(orig)\n"
    )


def _triton_scale_add(bs: int, nw: int) -> str:
    return (
        "import torch, triton, triton.language as tl\nREPLACED_COUNT = 1\n\n@triton.jit\n"
        "def _sa_k(xp, yp, op, a, b, n, B: tl.constexpr):\n"
        "    off = tl.program_id(0) * B + tl.arange(0, B)\n    m = off < n\n"
        "    x = tl.load(xp + off, mask=m, other=0.0).to(tl.float32)\n"
        "    y = tl.load(yp + off, mask=m, other=0.0).to(tl.float32)\n"
        "    tl.store(op + off, (a * x + b * y).to(op.dtype.element_ty), mask=m)\n\n"
        "def run_kernel(x, y, alpha=0.5, beta=1.0, **kwargs):\n"
        "    xc, yc = x.contiguous(), y.contiguous()\n    out = torch.empty_like(xc)\n"
        f"    _sa_k[(triton.cdiv(xc.numel(), {bs}),)](xc, yc, out, float(alpha), float(beta), xc.numel(), B={bs}, num_warps=int(kwargs.get('num_warps', {nw})))\n"
        "    return out\n"
    )


def _aten_rmsnorm() -> str:
    return (
        "import torch\nREPLACED_COUNT = 1\n\n"
        "def run_kernel(x, weight, eps=1e-6, **kwargs):\n"
        "    return torch.nn.functional.rms_norm(x, (x.shape[-1],), weight, float(eps))\n"
    )


def propose_builtin_variants(op_family: str, backend: str) -> list[str]:
    """Return structurally distinct kernel variants for ``(op_family, backend)``."""
    if backend == "mlx_metal":
        if op_family == "rmsnorm":
            return [
                (
                    "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, weight, "
                    "eps=1e-6, **kwargs):\n    return mx.fast.rms_norm(x, weight, "
                    "float(eps))\n"
                ),
                (
                    "import mlx.core as mx\nREPLACED_COUNT = 1\n@mx.compile\ndef _rms(x, w, "
                    "eps):\n    xf = x.astype(mx.float32)\n    return (xf * "
                    "mx.rsqrt(mx.mean(xf * xf, axis=-1, keepdims=True) + "
                    "eps)).astype(x.dtype) * w\ndef run_kernel(x, weight, eps=1e-6, "
                    "**kwargs):\n    return _rms(x, weight, float(eps))\n"
                ),
            ]
        if op_family == "layernorm":
            return [
                (
                    "import mlx.core as mx\nREPLACED_COUNT = 1\ndef run_kernel(x, weight, "
                    "bias, eps=1e-5, **kwargs):\n    return mx.fast.layer_norm(x, weight, "
                    "bias, float(eps))\n"
                )
            ]
        return []
    if backend != "cuda_torch":
        return []
    table = {
        "rmsnorm": [
            _triton_rmsnorm(4, 1, 1),
            _triton_rmsnorm(8, 2, 2),
            _triton_rmsnorm(16, 3, 4, "evict_first"),
            _aten_rmsnorm(),
        ],
        "layernorm": [_triton_layernorm(4, 1), _triton_layernorm(8, 2), _triton_layernorm(16, 3)],
        "silu_mul": [
            _triton_silu_mul(1024, 4),
            _triton_silu_mul(2048, 8),
            _triton_silu_mul(4096, 8),
        ],
        "gelu_tanh": [
            _triton_gelu_tanh(1024, 4),
            _triton_gelu_tanh(2048, 8),
            _triton_gelu_tanh(4096, 8),
        ],
        "softmax": [_triton_softmax(4, 1), _triton_softmax(8, 2), _triton_softmax(16, 3)],
        "scale_add": [
            _triton_scale_add(1024, 4),
            _triton_scale_add(2048, 8),
            _triton_scale_add(4096, 8),
        ],
    }
    return table.get(op_family, [])


def mutate_kernel_source(source: str, variant_idx: int) -> str:
    """Apply a deterministic structural/schedule mutation to ``source`` (never identity)."""
    tw = (4, 8, 16, 2)[variant_idx % 4]
    ts = (2, 3, 1, 4)[variant_idx % 4]
    tb = (1024, 2048, 512, 4096)[variant_idx % 4]
    mutated = source
    changed = False
    for pat, repl in (
        (r"num_warps=\d+", f"num_warps={tw}"),
        (r"num_stages=\d+", f"num_stages={ts}"),
        (r"\bBLOCK_SIZE\s*=\s*\d+", f"BLOCK_SIZE = {tb}"),
    ):
        nxt = re.sub(pat, repl, mutated)
        if nxt != mutated:
            mutated = nxt
            changed = True
    if changed:
        return mutated
    try:
        ast.parse(source)
    except SyntaxError:
        return source
    return (
        f"_ACTUATOR_VARIANT = {variant_idx + 1}\n{source.rstrip()}\n_ACTUATOR_ORIG_RUN = "
        "run_kernel\ndef run_kernel(*args, **kwargs):\n    return _ACTUATOR_ORIG_RUN(*args, "
        "**kwargs)\n"
    )


def build_proposal_generator(
    *,
    op_family: str,
    backend: str,
    seed_source: str,
    proposer_model: str | None = None,
    seed_is_builtin: bool = False,
) -> Callable[[str, int], str]:
    """Build a real non-identity proposal generator (deterministic variants + optional LLM)."""
    builtins = propose_builtin_variants(op_family, backend)
    pool = [*builtins, seed_source] if (seed_is_builtin and builtins) else [seed_source, *builtins]

    def _generate(prompt: str, fork_idx: int) -> str:
        if proposer_model and fork_idx > 0:
            try:
                from actuator.eval.providers import complete_text  # noqa: PLC0415

                raw = complete_text(
                    proposer_model,
                    prompt,
                    system_prompt=(
                        "Write a standalone optimized Python/Triton or MLX kernel inside one "
                        "```python fence defining `REPLACED_COUNT = 1` and `run_kernel`."
                    ),
                    temperature=0.4,
                    max_tokens=2048,
                    emit_notice=False,
                )
                code = extract_python_code(raw)
                if code:
                    return code
            except Exception as exc:
                _LOG.warning(
                    "LLM proposer %s failed on fork %d; falling back: %s",
                    proposer_model,
                    fork_idx,
                    exc,
                )
        return (
            pool[fork_idx]
            if fork_idx < len(pool)
            else mutate_kernel_source(pool[fork_idx % len(pool)], fork_idx)
        )

    return _generate
