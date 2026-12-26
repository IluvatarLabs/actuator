"""Products of rows sorted by expert with a stack of experts, MXFP4 packed or dense."""

from __future__ import annotations

import functools
import logging
from typing import Any

import torch

from actuator.errors import ActuatorDefect

logger = logging.getLogger(__name__)

_TOLERANCE = 2e-2
_MXFP4_PROOF: dict[str, str | None] = {}


def _close(got: torch.Tensor, want: torch.Tensor) -> bool:
    slack = _TOLERANCE * want.abs().max().item()
    return torch.allclose(got.float(), want.float(), rtol=_TOLERANCE, atol=slack)


def _pow2(n: int) -> int:
    return 1 << max(int(n) - 1, 0).bit_length()


# --- MXFP4 ---


def _check(x: Any, blocks: Any, scales: Any, counts: Any, transpose: bool) -> None:
    problems = []
    stored = tuple(blocks.shape[:-1])
    if blocks.dtype != torch.uint8 or blocks.dim() != 4 or blocks.shape[-1] != 16:
        problems.append(f"blocks {blocks.dtype} {tuple(blocks.shape)}, not uint8 (E, R, G, 16)")
    elif scales.dtype != torch.uint8 or tuple(scales.shape) != stored:
        problems.append(f"scales {scales.dtype} {tuple(scales.shape)}, not uint8 {stored}")
    elif not (blocks.is_contiguous() and scales.is_contiguous()):
        problems.append("blocks or scales that are not contiguous")
    else:
        inner = blocks.shape[2] * 32 if transpose else blocks.shape[1]
        if x.dim() != 2 or x.dtype != torch.bfloat16 or x.shape[1] != inner:
            problems.append(f"x {x.dtype} {tuple(x.shape)}, not bfloat16 (rows, {inner})")
        if counts.dtype != torch.int32 or tuple(counts.shape) != (blocks.shape[0],):
            problems.append(
                f"counts {counts.dtype} {tuple(counts.shape)}, not int32 ({blocks.shape[0]},)"
            )
    devices = {t.device for t in (x, blocks, scales, counts)}
    if len(devices) != 1 or next(iter(devices)).type != "cuda":
        problems.append(f"operands on {sorted(map(str, devices))}, not one CUDA device")
    if problems:
        raise ActuatorDefect(f"the packed MXFP4 multiply was given {'; '.join(problems)}")


def _tiles(rows: int, experts: int, transpose: bool) -> tuple[int, int, int, int, int]:
    per_expert = rows / max(experts, 1)
    if transpose:
        return (16, 64, 128, 4, 4) if per_expert <= 64 else (64, 128, 64, 4, 3)
    return (32, 128, 64, 4, 3) if per_expert <= 32 else (64, 128, 64, 4, 3)


@functools.cache
def _decode_mode(index: int) -> int:
    """The fastest decode this card and its compiler get bit for bit right: 0 is plain Triton."""
    from actuator.adapters.trl.fastpath._moe_triton import probe_decode

    capability = torch.cuda.get_device_capability(index)
    if torch.version.hip is not None or capability < (8, 0):
        return 0
    device = torch.device("cuda", index)
    rows = torch.arange(65536, device=device)
    blocks = (rows % 256).to(torch.uint8)[:, None].expand(65536, 16).contiguous()
    scales = (rows // 256).to(torch.uint8)

    def decoded(mode: int) -> torch.Tensor:
        out = torch.empty((65536, 32), dtype=torch.bfloat16, device=device)
        with torch.cuda.device(device):
            probe_decode[(1024,)](blocks, scales, out, MODE=mode, enable_fp_fusion=mode > 0)
        return out.view(torch.int16)

    best = 0
    try:
        plain = decoded(0)
        for mode in (1, 2) if capability[0] >= 12 else (1,):
            if not torch.equal(decoded(mode), plain):
                break
            best = mode
    except Exception:  # a compiler without the faster instructions keeps the last mode that ran
        return best
    return best


def multiply(x: Any, blocks: Any, scales: Any, counts: Any, transpose: bool) -> Any:
    """``x @ P[e]^T``, or ``x @ P[e]`` without ``transpose``, over a packed MXFP4 stack."""
    from actuator.adapters.trl.fastpath._moe_triton import grouped

    _check(x, blocks, scales, counts, transpose)
    experts, outputs, groups, _ = blocks.shape
    rows, inner = x.shape
    columns = outputs if transpose else groups * 32
    out = torch.empty((rows, columns), dtype=x.dtype, device=x.device)
    if rows == 0:
        return out
    x = x if x.stride(-1) == 1 else x.contiguous()
    tile = _tiles(rows, experts, transpose)
    block_m = tile[0]
    block_n = tile[1]
    block_k = tile[2]
    warps = tile[3]
    stages = tile[4]
    mode = min(_decode_mode(x.device.index), 2 if transpose else 1)
    grid = (-(-rows // block_m) + min(experts, rows), -(-columns // block_n))
    with torch.cuda.device(x.device):
        grouped[grid](
            x,
            blocks,
            scales,
            out,
            counts,
            (experts, outputs, groups, inner, columns),
            (x.stride(0), out.stride(0)),
            (_pow2(experts), block_m, block_n, block_k),
            TRANSPOSE=transpose,
            DECODE=mode,
            num_warps=warps,
            num_stages=stages,
            enable_fp_fusion=mode > 0,
        )
    return out


class _PackedProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Any, counts: Any, blocks: Any, scales: Any) -> Any:
        ctx.stack = (blocks, scales)
        ctx.save_for_backward(counts)
        return multiply(x, blocks, scales, counts, transpose=True)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        grad_x = multiply(grad.contiguous(), *ctx.stack, *ctx.saved_tensors, transpose=False)
        return grad_x, None, None, None


def mxfp4_linear(x: Any, blocks: Any, scales: Any, counts: Any) -> Any:
    if torch.is_grad_enabled() and x.requires_grad:
        return _PackedProduct.apply(x, counts, blocks, scales)
    return multiply(x, blocks, scales, counts, transpose=True)


def mxfp4_runs() -> bool:
    return _MXFP4_PROOF.get("why_not", "unproven") is None


def prove_mxfp4(stacks: dict[str, tuple[Any, Any]]) -> str | None:
    """Why the packed multiply cannot be used in this process, or ``None`` once it is proven."""
    if "why_not" not in _MXFP4_PROOF:
        _MXFP4_PROOF["why_not"] = _mxfp4_problem(stacks)
    return _MXFP4_PROOF["why_not"]


def _mxfp4_problem(stacks: dict[str, tuple[Any, Any]]) -> str | None:
    try:
        with torch.autocast("cuda", enabled=False), torch.no_grad():
            for name, (blocks, scales) in stacks.items():
                problem = _probe(blocks, scales)
                if problem is not None:
                    return (
                        f"The packed MXFP4 multiply's product with {name} differs from "
                        f"transformers' decode followed by a float32 product ({problem}), so the "
                        "multiply is not used in this process."
                    )
    except Exception as error:  # a kernel that cannot run here is recorded
        lines = str(error).strip().splitlines()
        detail = f"{type(error).__name__}: {lines[0]}" if lines else type(error).__name__
        return (
            f"The packed MXFP4 multiply cannot run here ({detail}), so it is not used in this "
            "process."
        )
    return None


def _probe(blocks: Any, scales: Any) -> str | None:
    from transformers.integrations.mxfp4 import convert_moe_packed_tensors

    experts, outputs, groups, _ = blocks.shape
    chosen = sorted({0, experts // 2, experts - 1})
    rows = [5, 19, 33][: len(chosen)]
    counts = torch.zeros(experts, dtype=torch.int32, device=blocks.device)
    counts[chosen] = torch.tensor(rows, dtype=torch.int32, device=blocks.device)
    generator = torch.Generator(device=blocks.device).manual_seed(0)
    dense = convert_moe_packed_tensors(blocks[chosen], scales[chosen]).float()  # (n, C, R)
    for label, inner, transpose, weights in (
        ("x @ P^T", groups * 32, True, dense),
        ("dY @ P", outputs, False, dense.transpose(1, 2)),
    ):
        x = torch.randn(sum(rows), inner, generator=generator, device=blocks.device)
        x = x.to(torch.bfloat16)
        got = multiply(x, blocks, scales, counts, transpose=transpose).float()
        want = torch.cat([part.float() @ w for part, w in zip(x.split(rows), weights)])
        if not _close(got, want):
            difference = (got - want).abs().max().item()
            largest = want.abs().max().item()
            return f"{label}: largest difference {difference:.4g}, largest value {largest:.4g}"
    return None


# --- Dense stacks and adapters ---


@functools.cache
def _shared_memory(index: int) -> int:
    props = torch.cuda.get_device_properties(index)
    return getattr(props, "shared_memory_per_block_optin", 0) or 101376


def _fit_shared_memory(
    block_m: int, block_n: int, block_k: int, stages: int, like: torch.Tensor, wgrad: bool
) -> tuple[int, int, int]:
    """Fewer stages, then smaller tiles, until a program fits shared memory."""
    limit = _shared_memory(like.device.index)
    while True:
        tile = block_m * (block_n + block_k) if wgrad else block_k * (block_m + block_n)
        if (stages - 1) * tile * like.element_size() <= limit:
            return block_m, block_k, stages
        if stages > 2:
            stages -= 1
        elif not wgrad and block_k > 16:
            block_k //= 2
        elif wgrad and block_m > 16:
            block_m //= 2
        else:
            return block_m, block_k, stages


def _gemm(a: torch.Tensor, b: torch.Tensor, counts: torch.Tensor) -> torch.Tensor:
    """``a[m] @ b[expert of m]`` for ``b`` of shape ``(E, K, N)``."""
    from actuator.adapters.trl.fastpath._moe_triton import grouped_gemm

    rows, inner = a.shape
    experts, _, columns = b.shape
    out = torch.empty((rows, columns), dtype=a.dtype, device=a.device)
    if rows == 0 or columns == 0:
        return out
    if inner == 0:
        return out.zero_()
    few = rows / max(experts, 1) <= 128
    if columns <= 32:
        tiling = (32, 32, 256, 3, 4) if few else (64, 32, 128, 3, 4)
    elif inner <= 32:
        tiling = (32, 256, 32, 2, 4)
    else:
        tiling = (32, 128, 64, 3, 4) if few else (128, 256, 64, 3, 8)
    bm = tiling[0]
    bn = tiling[1]
    bk = tiling[2]
    stages = tiling[3]
    warps = tiling[4]
    bn = max(16, min(bn, _pow2(columns)))
    bk = max(16, min(bk, _pow2(inner)))
    bm, bk, stages = _fit_shared_memory(bm, bn, bk, stages, a, wgrad=False)
    with torch.cuda.device(a.device):
        grouped_gemm[(-(-rows // bm) + min(experts, rows), -(-columns // bn))](
            a,
            b,
            out,
            counts,
            (experts, inner, columns),
            (*a.stride(), *b.stride(), out.stride(0)),
            (_pow2(experts), bm, bn, bk),
            num_warps=warps,
            num_stages=stages,
        )
    return out


def _weight_gradient(
    x: torch.Tensor, grad: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor
) -> torch.Tensor:
    """``x[e]^T @ grad[e]`` of every expert, laid out in memory as ``weight`` is."""
    from actuator.adapters.trl.fastpath._moe_triton import grouped_wgrad

    rows = len(x)
    experts, inner, columns = weight.shape
    out = torch.empty_like(weight)
    if rows == 0:
        return out.zero_()
    x = x if x.stride(-1) == 1 else x.contiguous()
    grad = grad if grad.stride(-1) == 1 else grad.contiguous()
    warps = 4 if min(columns, inner) <= 32 else 8
    bn = max(16, min(128, _pow2(columns)))
    bk = max(16, min(128, _pow2(inner)))
    bm, bk, stages = _fit_shared_memory(32, bn, bk, 3, x, wgrad=True)
    with torch.cuda.device(x.device):
        grouped_wgrad[(experts, -(-inner // bk), -(-columns // bn))](
            x,
            grad,
            out,
            counts,
            (experts, inner, columns),
            (x.stride(0), grad.stride(0), *out.stride()),
            (_pow2(experts), bm, bn, bk),
            num_warps=warps,
            num_stages=stages,
        )
    return out


class _DenseProduct(torch.autograd.Function):
    @staticmethod
    def forward(ctx: Any, x: Any, weight: Any, counts: Any) -> Any:
        ctx.weight = None if weight.requires_grad else weight
        ctx.save_for_backward(counts, *((x, weight) if weight.requires_grad else ()))
        return _gemm(x, weight, counts)

    @staticmethod
    def backward(ctx: Any, grad: Any) -> Any:
        counts, *trained = ctx.saved_tensors
        weight = trained[1] if trained else ctx.weight
        grad_x = grad_w = None
        if ctx.needs_input_grad[0]:
            grad_x = _gemm(grad, weight.transpose(-2, -1), counts)
        if ctx.needs_input_grad[1]:
            grad_w = _weight_gradient(trained[0], grad, weight, counts)
        return grad_x, grad_w, None


@functools.cache
def _dense_runs(index: int) -> bool:
    """Whether the dense kernels run on this card and agree with float32, gradients included.

    Where they do not, torch's own grouped product runs instead.
    """
    if torch.cuda.get_device_capability(index) < (8, 0):
        return False
    device = torch.device("cuda", index)
    generator = torch.Generator(device=device).manual_seed(0)
    counts = torch.tensor([0, 7, 19, 0, 33, 5, 0, 11], dtype=torch.int32, device=device)
    rows = counts.tolist()
    # Asked first inside a checkpointed step, these gradients must not count as the step's own.
    apart = torch.autograd.graph.saved_tensors_hooks(lambda kept: kept, lambda kept: kept)
    try:
        with torch.autocast("cuda", enabled=False), torch.enable_grad(), apart:
            for inner, columns in ((64, 12), (12, 64)):
                shapes = ((sum(rows), inner), (8, inner, columns), (sum(rows), columns))
                x, w, grad = (
                    torch.randn(shape, generator=generator, device=device).to(torch.bfloat16)
                    for shape in shapes
                )
                own = [t.clone().requires_grad_(True) for t in (x, w)]
                ref = [t.float().requires_grad_(True) for t in (x, w)]
                out = _DenseProduct.apply(*own, counts)
                parts = zip(ref[0].split(rows), ref[1])
                want = torch.cat([part @ weight for part, weight in parts])
                got = (out, *torch.autograd.grad(out, own, grad))
                expected = (want, *torch.autograd.grad(want, ref, grad.float()))
                if not all(_close(a, b) for a, b in zip(got, expected)):
                    return False
    except Exception as error:
        logger.debug("the dense expert kernels cannot run on this card: %s", error)
        return False
    return True


def dense_runs(x: torch.Tensor) -> bool:
    return x.is_cuda and x.dtype in (torch.bfloat16, torch.float16) and _dense_runs(x.device.index)


def dense_linear(
    x: torch.Tensor, weight: torch.Tensor, counts: torch.Tensor, *, many: bool = False
) -> torch.Tensor:
    """``x[m] @ weight[expert of m]``; with ``many`` rows per expert, torch's own is faster."""
    x = x.to(weight.dtype)
    if dense_runs(x) and not (many and len(x) > 256 * len(counts)):
        if torch.is_grad_enabled() and (x.requires_grad or weight.requires_grad):
            return _DenseProduct.apply(x, weight, counts)
        return _gemm(x, weight, counts)
    from transformers.integrations.moe import _grouped_mm

    ends = counts.cumsum(0, dtype=torch.int32)
    return _grouped_mm(x, weight, offs=ends)


def low_rank(x: torch.Tensor, left: Any, right: Any, counts: torch.Tensor) -> torch.Tensor:
    """``x @ left[e] @ right[e]``, in autocast's format as every other adapter's product is."""
    if torch.is_autocast_enabled(x.device.type):
        x = x.to(torch.get_autocast_dtype(x.device.type))
    left = left.to(x.dtype)
    right = right.to(x.dtype)
    if not dense_runs(x):  # torch's own product: a rank in eights, and no gaps in memory
        pad = -left.shape[-1] % 8
        left = torch.nn.functional.pad(left, (0, pad)).contiguous()
        right = torch.nn.functional.pad(right, (0, 0, 0, pad)).contiguous()
    return dense_linear(dense_linear(x, left, counts), right, counts)
