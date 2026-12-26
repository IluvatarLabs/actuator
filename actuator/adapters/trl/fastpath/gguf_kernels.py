"""Products with packed GGUF weights, decoded one matrix or a few experts at a time."""

from __future__ import annotations

import functools
import importlib.util
import math
import operator
from dataclasses import dataclass
from itertools import accumulate
from typing import Any

import torch

from actuator.adapters.trl.fastpath.gguf_formats import (
    GGML_TYPE_F8_E4M3_B32,
    dequantize_blocks_torch,
    get_ggml_format,
    get_iq_lut,
)

_EXPERT_WINDOW_BYTES = 64 * 2**20
# format -> kernel, blocks per program, lookup tables, warps
_DECODE_KERNELS: dict[int, tuple[str, int | None, tuple[str, ...], int]] = {
    2: ("dequant_q4_0_kernel", 32, (), 4),
    3: ("dequant_q4_1_kernel", 32, (), 4),
    8: ("dequant_q8_0_kernel", 16, (), 4),
    20: ("dequant_iq4_nl_kernel", 32, ("iq4_nl_kvalues",), 4),
    39: ("dequant_mxfp4_kernel", 32, ("mxfp4_kvalues",), 4),
    GGML_TYPE_F8_E4M3_B32: ("dequant_f8_e4m3_b32_kernel", 16, ("e4m3_lut",), 4),
    11: ("dequant_q3_k_kernel", None, (), 2),
    12: ("dequant_q4_k_kernel", None, (), 2),
    13: ("dequant_q5_k_kernel", None, (), 2),
    14: ("dequant_q6_k_kernel", None, (), 2),
    17: ("dequant_iq2_xs_kernel", None, ("iq2_xs_grid", "ksigns_iq2xs"), 2),
    23: ("dequant_iq4_xs_kernel", None, ("iq4_nl_kvalues",), 2),
    19: ("dequant_iq1_s_kernel", None, ("iq1_s_grid",), 2),
    29: ("dequant_iq1_m_kernel", None, ("iq1_s_grid",), 2),
}
_PRODUCT_KERNELS = {2: "gemv_q4_0_kernel", 8: "gemv_q8_0_kernel"}

_SCRATCH: dict[torch.device, torch.Tensor] = {}


@functools.cache
def _kernels() -> Any | None:
    if not torch.cuda.is_available() or importlib.util.find_spec("triton") is None:
        return None
    from actuator.adapters.trl.fastpath import _gguf_triton

    return _gguf_triton


def _scratch(device: torch.device, numel: int, dtype: torch.dtype) -> torch.Tensor:
    """The start of one buffer per device, reused by every decode."""
    held = _SCRATCH.get(device)
    if held is None or held.dtype != dtype or len(held) < numel:
        held = None
        _SCRATCH.pop(device, None)
        held = _SCRATCH[device] = torch.empty(numel, dtype=dtype, device=device)
    return held[:numel]


def clear_scratch_cache() -> None:
    _SCRATCH.clear()


def decode(
    packed: torch.Tensor,
    ggml_type: int | str,
    shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    scale: torch.Tensor | None = None,
    scratch: bool = False,
) -> torch.Tensor:
    """A packed tensor made dense; with ``scratch`` it is only valid until the next decode."""
    spec = get_ggml_format(ggml_type)
    numel = math.prod(shape)
    launch = _DECODE_KERNELS.get(spec.type_id)
    kernels = _kernels() if packed.is_cuda and launch is not None and numel else None
    if kernels is None:
        dense = dequantize_blocks_torch(packed, spec.type_id, dtype=dtype)
    else:
        name, block_n, tables, warps = launch
        dense = (
            _scratch(packed.device, numel, dtype)
            if scratch
            else torch.empty(numel, dtype=dtype, device=packed.device)
        )
        blocks = numel // spec.block_size
        options = {} if block_n is None else {"BLOCK_N": block_n}
        with torch.cuda.device(packed.device):
            getattr(kernels, name)[(-(-blocks // (block_n or 1)),)](
                packed.contiguous().view(torch.uint8).reshape(-1),
                *(get_iq_lut(table, packed.device) for table in tables),
                dense,
                blocks,
                num_warps=warps,
                **options,
            )
    dense = dense.reshape(shape)
    return dense if scale is None else dense * scale.to(dense)


def _matrix_scale(
    scale: torch.Tensor | None, rows: int, columns: int, taken: slice
) -> torch.Tensor | None:
    """``scale`` as it broadcasts to the ``taken`` rows of a ``rows x columns`` matrix."""
    if scale is None or scale.numel() == 1:
        return scale
    if scale.ndim == 1 and len(scale) == columns != rows:
        scale = scale.unsqueeze(0)
    elif len(scale) > 1:
        lead = rows if rows in accumulate(scale.shape, operator.mul) else len(scale)
        if rows % lead:
            return scale
        scale = scale.reshape(lead, -1).repeat_interleave(rows // lead, dim=0)[taken]
    width = scale.shape[-1]
    if 1 < width < columns and columns % width == 0:
        scale = scale.repeat_interleave(columns // width, dim=-1)
    return scale


def expert_scale(
    scale: torch.Tensor | None, index: torch.Tensor | None, shape: tuple[int, int, int]
) -> torch.Tensor | None:
    """``scale`` as it broadcasts to the experts at ``index`` of a packed ``(E, out, in)`` stack."""
    if scale is None or scale.ndim == 0 or len(scale) != shape[0]:
        return scale
    if index is not None:
        scale = scale.index_select(0, index.to(scale.device))
    if scale.ndim == 1:
        return scale[:, None, None]
    if scale.ndim == 2:
        by_column = scale.shape[1] == shape[2] != shape[1]
        return scale.unsqueeze(1 if by_column else -1)
    return scale


@dataclass(frozen=True)
class PackedRows:
    """``count`` rows from ``start`` of a packed ``rows x columns`` matrix."""

    weight: torch.Tensor
    ggml_type: int
    rows: int
    columns: int
    start: int
    count: int
    scale: torch.Tensor | None = None

    @property
    def taken(self) -> slice:
        return slice(self.start, self.start + self.count)

    def packed(self) -> torch.Tensor:
        spec = get_ggml_format(self.ggml_type)
        width = self.columns // spec.block_size * spec.block_bytes
        return self.weight.view(torch.uint8).reshape(-1, width)[self.taken]

    def decode(self, dtype: torch.dtype, *, scratch: bool = True) -> torch.Tensor:
        return decode(
            self.packed(),
            self.ggml_type,
            (self.count, self.columns),
            dtype=dtype,
            scale=_matrix_scale(self.scale, self.rows, self.columns, self.taken),
            scratch=scratch,
        )


def _small_product(x: torch.Tensor, rows: PackedRows) -> torch.Tensor | None:
    """``x @ W^T`` without decoding ``W``, which is faster for up to eight rows of ``x``."""
    name = _PRODUCT_KERNELS.get(rows.ggml_type)
    count = len(x)
    if name is None or not 0 < count <= 8 or rows.scale is not None or not x.is_cuda:
        return None
    if rows.weight.device != x.device or _kernels() is None:
        return None
    x = x.contiguous()
    out = torch.empty((count, rows.count), dtype=x.dtype, device=x.device)
    with torch.cuda.device(x.device):
        getattr(_kernels(), name)[(rows.count,)](
            x,
            rows.packed().contiguous(),
            out,
            count,
            rows.count,
            rows.columns,
            x.stride(0),
            out.stride(0),
            BLOCK_M=1 if count == 1 else 4 if count <= 4 else 8,
            num_warps=2,
        )
    return out


def _product(
    x: torch.Tensor, bias: torch.Tensor | None, rows: PackedRows, dtype: torch.dtype
) -> torch.Tensor:
    flat = x.reshape(-1, rows.columns).to(dtype)
    out = _small_product(flat, rows)
    out = torch.mm(flat, rows.decode(dtype).t()) if out is None else out
    out = out if bias is None else out + bias.to(out)
    return out.reshape(*x.shape[:-1], rows.count)


class _PackedLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, bias: torch.Tensor | None, rows: PackedRows, dtype: torch.dtype
    ) -> torch.Tensor:
        ctx.rows = rows
        ctx.dtypes = (dtype, x.dtype)
        return _product(x, bias, rows, dtype)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        flat = grad.reshape(-1, grad.shape[-1])
        dtype, x_dtype = ctx.dtypes
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = torch.mm(flat.to(dtype), ctx.rows.decode(dtype))
            grad_x = grad_x.reshape(*grad.shape[:-1], ctx.rows.columns).to(x_dtype)
        return grad_x, flat.sum(0) if ctx.needs_input_grad[1] else None, None, None


def gguf_linear(
    x: torch.Tensor,
    rows: PackedRows,
    *,
    bias: torch.Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
) -> torch.Tensor:
    """``x @ W^T + bias`` for packed rows ``W``."""
    dtype = compute_dtype or (x.dtype if x.is_floating_point() else torch.bfloat16)
    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return _PackedLinear.apply(x, bias, rows, dtype)
    return _product(x, bias, rows, dtype)


@dataclass(frozen=True)
class _PackedExperts:
    weight: torch.Tensor
    ggml_type: int
    shape: tuple[int, int, int]
    dtype: torch.dtype
    scale: torch.Tensor | None

    def multiply(self, x: torch.Tensor, counts: torch.Tensor, *, backward: bool) -> torch.Tensor:
        """``x_e @ W_e^T``, or ``x_e @ W_e`` for the backward, decoding only experts in use."""
        experts, out_dim, in_dim = self.shape
        width = in_dim if backward else out_dim
        out = torch.empty((len(x), width), dtype=self.dtype, device=x.device)
        x = x.to(self.dtype)
        sizes = counts.tolist()
        ends = list(accumulate(sizes))
        active = [expert for expert, size in enumerate(sizes) if size]
        packed = self.weight.view(torch.uint8).reshape(experts, -1)
        window = max(1, _EXPERT_WINDOW_BYTES // (out_dim * in_dim * self.dtype.itemsize))
        for first in range(0, len(active), window):
            chosen = active[first : first + window]
            index = torch.tensor(chosen, device=packed.device)
            weights = decode(
                packed.index_select(0, index).to(x.device, non_blocking=True),
                self.ggml_type,
                (len(chosen), out_dim, in_dim),
                dtype=self.dtype,
                scale=expert_scale(self.scale, index, self.shape),
                scratch=True,
            )
            for weight, expert in zip(weights, chosen):
                rows = slice(ends[expert] - sizes[expert], ends[expert])
                out[rows] = torch.mm(x[rows], weight if backward else weight.t())
        return out


class _GroupedLinear(torch.autograd.Function):
    @staticmethod
    def forward(
        ctx: Any, x: torch.Tensor, counts: torch.Tensor, experts: _PackedExperts
    ) -> torch.Tensor:
        ctx.experts = experts
        ctx.x_dtype = x.dtype
        ctx.save_for_backward(counts)
        return experts.multiply(x, counts, backward=False)

    @staticmethod
    def backward(ctx: Any, grad: torch.Tensor) -> tuple[Any, ...]:
        grad_x = ctx.experts.multiply(grad.contiguous(), *ctx.saved_tensors, backward=True)
        return grad_x.to(ctx.x_dtype), None, None


def gguf_grouped_mm(
    x: torch.Tensor,
    packed_experts: torch.Tensor,
    counts: torch.Tensor,
    ggml_type: int | str,
    logical_shape: tuple[int, int, int],
    *,
    compute_dtype: torch.dtype | None = None,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """``x_e @ W_e^T`` for rows of ``x`` sorted by expert, ``counts[e]`` of them each."""
    dtype = compute_dtype or (x.dtype if x.is_floating_point() else torch.bfloat16)
    type_id = get_ggml_format(ggml_type).type_id
    experts = _PackedExperts(packed_experts, type_id, tuple(logical_shape), dtype, weight_scale)
    if torch.is_grad_enabled() and x.requires_grad:
        return _GroupedLinear.apply(x, counts, experts)
    return experts.multiply(x, counts, backward=False)
