"""Regime-split Triton & PyTorch kernels for packed-GGUF linear and grouped MoE ops.

Execution regimes (clean-room Apache-2.0, zero ``unsloth`` or runtime ``gguf`` dependency):

- **Regime A** (decode ``M <= 8`` on CUDA for 32/64-block formats): fused Triton GEMV
  decoding weight blocks in registers with zero scratch allocation.
- **Regime B** (training ``M > 8`` dense layers and 128/256-block K/I/T-quants): fast
  Triton dequantization reading device-resident LUT tensors (avoiding SM 86 register /
  shared-memory spill) into a **single reusable per-device scratch buffer**, immediately
  followed by cuBLAS ``torch.mm`` (forward ``X @ W^T`` and backward ``dY @ W``). Peak
  extra VRAM is strictly one decoded weight matrix (~16-40 MB).
- **Regime C** (grouped MoE ``gguf_grouped_mm``): active-expert-only (``counts[e] > 0``)
  window-chunked dequantization into bounded reusable scratch + GEMM, never materializing
  all 256-384 experts simultaneously.

Custom autograd functions (:class:`_GGUFLinearFn`, :class:`_GGUFGroupedMMFn`) keep only
references to the frozen packed ``uint8`` weights and support single-layer weight reuse
inside activation-checkpoint backward replay.
"""

from __future__ import annotations

import contextlib
import importlib.util
from typing import Any

import torch

from actuator.adapters.trl.fastpath.gguf_formats import (
    GGML_TYPE_F8_E4M3_B32,
    REGIME_A_TYPES,
    dequantize_blocks_torch,
    get_ggml_format,
    get_iq_lut,
)

__all__ = [
    "clear_scratch_cache",
    "dequantize_gguf",
    "dequantize_gguf_triton",
    "gguf_grouped_mm",
    "gguf_linear",
    "recompute_weight_cache",
]

# ---------------------------------------------------------------------------
# Single reusable per-device scratch buffer (peak overhead = 1 weight matrix)
# ---------------------------------------------------------------------------

_SCRATCH_BUFFERS: dict[tuple[int, torch.dtype], torch.Tensor] = {}
_TRITON_KERNELS: dict[str, Any] | None = None
_TRITON_AVAILABLE: bool | None = None

# Single-layer checkpoint-recompute cache: stores at most ONE decoded weight matrix
# between checkpoint recompute-forward and its immediately following backward call.
_RECOMPUTE_DEPTH: int = 0
_RECOMPUTE_SLOT: tuple[Any, torch.Tensor] | None = None


def _has_triton() -> bool:
    global _TRITON_AVAILABLE
    if _TRITON_AVAILABLE is None:
        _TRITON_AVAILABLE = (
            torch.cuda.is_available() and importlib.util.find_spec("triton") is not None
        )
    return _TRITON_AVAILABLE


def _get_scratch_buffer(
    device: torch.device,
    numel: int,
    dtype: torch.dtype,
) -> torch.Tensor:
    """Return a 1D reusable scratch buffer of at least ``numel`` elements on ``device``."""
    if device.type != "cuda":
        return torch.empty((numel,), dtype=dtype, device=device)
    idx = device.index if device.index is not None else torch.cuda.current_device()
    # Keep at most one active scratch tensor per CUDA device (drop older dtype buffer if switched)
    key = (idx, dtype)
    buf = _SCRATCH_BUFFERS.get(key)
    if buf is None or buf.numel() < numel:
        for existing_key in [k for k in _SCRATCH_BUFFERS if k[0] == idx]:
            del _SCRATCH_BUFFERS[existing_key]
        buf = torch.empty((numel,), dtype=dtype, device=device)
        _SCRATCH_BUFFERS[key] = buf
    return buf[:numel]


def clear_scratch_cache() -> None:
    """Release all per-device reusable dequantization scratch buffers and recompute cache."""
    global _RECOMPUTE_SLOT
    _SCRATCH_BUFFERS.clear()
    _RECOMPUTE_SLOT = None


@contextlib.contextmanager
def recompute_weight_cache():
    """Enable single-layer decoded-weight reuse inside checkpoint backward replay.

    Holds at most ONE decoded weight matrix at any moment and clears it on exit so
    VRAM never accumulates across layers.
    """
    global _RECOMPUTE_DEPTH, _RECOMPUTE_SLOT
    _RECOMPUTE_DEPTH += 1
    try:
        yield
    finally:
        _RECOMPUTE_DEPTH -= 1
        if _RECOMPUTE_DEPTH <= 0:
            _RECOMPUTE_DEPTH = 0
            _RECOMPUTE_SLOT = None


# ---------------------------------------------------------------------------
# Lazily built Triton kernels (CUDA only; never imported on CPU/Mac)
# ---------------------------------------------------------------------------

def _get_triton_kernels() -> dict[str, Any]:
    """Compile and cache Triton GGUF dequantization & Regime-A GEMV kernels on first CUDA use."""
    global _TRITON_KERNELS
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS

    import triton
    import triton.language as tl

    # ---- Regime B: Fast block-parallel Triton dequantizers ----

    @triton.jit
    def dequant_q4_0_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 18
        lo_b = tl.load(src_ptr + base, mask=mask, other=0).to(tl.uint16)
        hi_b = tl.load(src_ptr + base + 1, mask=mask, other=0).to(tl.uint16)
        d = ((hi_b << 8) | lo_b).to(tl.float16, bitcast=True).to(tl.float32)
        j = tl.arange(0, 16)
        qs = tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
        v_lo = ((qs & 0x0F) - 8).to(tl.float32) * d[:, None]
        v_hi = ((qs >> 4) - 8).to(tl.float32) * d[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], v_lo.to(dst_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(dst_ptr + out_base[:, None] + 16 + j[None, :], v_hi.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_q4_1_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 20
        d_bits = tl.load(src_ptr + base, mask=mask, other=0).to(tl.uint16) | (
            tl.load(src_ptr + base + 1, mask=mask, other=0).to(tl.uint16) << 8
        )
        m_bits = tl.load(src_ptr + base + 2, mask=mask, other=0).to(tl.uint16) | (
            tl.load(src_ptr + base + 3, mask=mask, other=0).to(tl.uint16) << 8
        )
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        m = m_bits.to(tl.float16, bitcast=True).to(tl.float32)
        j = tl.arange(0, 16)
        qs = tl.load(src_ptr + base[:, None] + 4 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
        v_lo = (qs & 0x0F).to(tl.float32) * d[:, None] + m[:, None]
        v_hi = (qs >> 4).to(tl.float32) * d[:, None] + m[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], v_lo.to(dst_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(dst_ptr + out_base[:, None] + 16 + j[None, :], v_hi.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_q8_0_kernel(src_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 34
        d_bits = tl.load(src_ptr + base, mask=mask, other=0).to(tl.uint16) | (
            tl.load(src_ptr + base + 1, mask=mask, other=0).to(tl.uint16) << 8
        )
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        j = tl.arange(0, 32)
        raw = tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0)
        qs = raw.to(tl.int8, bitcast=True).to(tl.float32)
        vals = qs * d[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], vals.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_iq4_nl_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 18
        d_bits = tl.load(src_ptr + base, mask=mask, other=0).to(tl.uint16) | (
            tl.load(src_ptr + base + 1, mask=mask, other=0).to(tl.uint16) << 8
        )
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        j = tl.arange(0, 16)
        qs = tl.load(src_ptr + base[:, None] + 2 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
        v_lo = tl.load(lut_ptr + (qs & 0x0F)) * d[:, None]
        v_hi = tl.load(lut_ptr + (qs >> 4)) * d[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], v_lo.to(dst_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(dst_ptr + out_base[:, None] + 16 + j[None, :], v_hi.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_mxfp4_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 17
        e = tl.load(src_ptr + base, mask=mask, other=0).to(tl.int32)
        bits = tl.where(e < 2, 0x00200000 << tl.minimum(e, 1), tl.maximum(e - 1, 0) << 23)
        bits = tl.where(e == 255, 0x7FC00000, bits)
        d = bits.to(tl.float32, bitcast=True)
        j = tl.arange(0, 16)
        qs = tl.load(src_ptr + base[:, None] + 1 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
        v_lo = tl.load(lut_ptr + (qs & 0x0F)) * d[:, None]
        v_hi = tl.load(lut_ptr + (qs >> 4)) * d[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], v_lo.to(dst_ptr.dtype.element_ty), mask=mask[:, None])
        tl.store(dst_ptr + out_base[:, None] + 16 + j[None, :], v_hi.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_f8_e4m3_b32_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks, BLOCK_N: tl.constexpr):
        pid = tl.program_id(0)
        b_idx = pid * BLOCK_N + tl.arange(0, BLOCK_N)
        mask = b_idx < n_blocks
        base = b_idx.to(tl.int64) * 33
        e = tl.load(src_ptr + base, mask=mask, other=0).to(tl.int32)
        bits = tl.where(e == 0, 0x00400000, tl.where(e == 255, 0x7FC00000, e << 23))
        d = bits.to(tl.float32, bitcast=True)
        j = tl.arange(0, 32)
        codes = tl.load(src_ptr + base[:, None] + 1 + j[None, :], mask=mask[:, None], other=0).to(tl.int32)
        vals = tl.load(lut_ptr + codes) * d[:, None]
        out_base = b_idx.to(tl.int64) * 32
        tl.store(dst_ptr + out_base[:, None] + j[None, :], vals.to(dst_ptr.dtype.element_ty), mask=mask[:, None])

    @triton.jit
    def dequant_q4_k_kernel(src_ptr, dst_ptr, n_blocks):
        # One program per Q4_K super-block (256 elements = 8 sub-blocks of 32) — zero register spill!
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 144
        d_bits = tl.load(src_ptr + base).to(tl.uint16) | (tl.load(src_ptr + base + 1).to(tl.uint16) << 8)
        dm_bits = tl.load(src_ptr + base + 2).to(tl.uint16) | (tl.load(src_ptr + base + 3).to(tl.uint16) << 8)
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        dmin = dm_bits.to(tl.float16, bitcast=True).to(tl.float32)

        out_base = bid * 256
        j32 = tl.arange(0, 32)
        for g in tl.static_range(0, 4):
            q_bytes = tl.load(src_ptr + base + 16 + g * 32 + j32).to(tl.int32)
            # Extract scalar scale/min for sub-blocks 2*g and 2*g+1
            if g < 2:
                sc_a = tl.load(src_ptr + base + 4 + (2 * g)).to(tl.int32) & 0x3F
                mn_a = tl.load(src_ptr + base + 8 + (2 * g)).to(tl.int32) & 0x3F
                sc_b = tl.load(src_ptr + base + 4 + (2 * g + 1)).to(tl.int32) & 0x3F
                mn_b = tl.load(src_ptr + base + 8 + (2 * g + 1)).to(tl.int32) & 0x3F
            else:
                k0 = 2 * g - 4
                k1 = k0 + 1
                b2_0 = tl.load(src_ptr + base + 12 + k0).to(tl.int32)
                b0_0 = tl.load(src_ptr + base + 4 + k0).to(tl.int32)
                b1_0 = tl.load(src_ptr + base + 8 + k0).to(tl.int32)
                sc_a = (b2_0 & 0x0F) | ((b0_0 >> 2) & 0x30)
                mn_a = (b2_0 >> 4) | ((b1_0 >> 2) & 0x30)
                b2_1 = tl.load(src_ptr + base + 12 + k1).to(tl.int32)
                b0_1 = tl.load(src_ptr + base + 4 + k1).to(tl.int32)
                b1_1 = tl.load(src_ptr + base + 8 + k1).to(tl.int32)
                sc_b = (b2_1 & 0x0F) | ((b0_1 >> 2) & 0x30)
                mn_b = (b2_1 >> 4) | ((b1_1 >> 2) & 0x30)
            v_lo = d * sc_a.to(tl.float32) * (q_bytes & 0x0F).to(tl.float32) - dmin * mn_a.to(tl.float32)
            v_hi = d * sc_b.to(tl.float32) * (q_bytes >> 4).to(tl.float32) - dmin * mn_b.to(tl.float32)
            tl.store(dst_ptr + out_base + g * 64 + j32, v_lo.to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + out_base + g * 64 + 32 + j32, v_hi.to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_q5_k_kernel(src_ptr, dst_ptr, n_blocks):
        # One program per Q5_K super-block (256 elements = 8 sub-blocks of 32)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 176
        d_bits = tl.load(src_ptr + base).to(tl.uint16) | (tl.load(src_ptr + base + 1).to(tl.uint16) << 8)
        dm_bits = tl.load(src_ptr + base + 2).to(tl.uint16) | (tl.load(src_ptr + base + 3).to(tl.uint16) << 8)
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        dmin = dm_bits.to(tl.float16, bitcast=True).to(tl.float32)

        out_base = bid * 256
        j32 = tl.arange(0, 32)
        qh = tl.load(src_ptr + base + 16 + j32).to(tl.int32)
        for g in tl.static_range(0, 4):
            q_bytes = tl.load(src_ptr + base + 48 + g * 32 + j32).to(tl.int32)
            if g < 2:
                sc_a = tl.load(src_ptr + base + 4 + (2 * g)).to(tl.int32) & 0x3F
                mn_a = tl.load(src_ptr + base + 8 + (2 * g)).to(tl.int32) & 0x3F
                sc_b = tl.load(src_ptr + base + 4 + (2 * g + 1)).to(tl.int32) & 0x3F
                mn_b = tl.load(src_ptr + base + 8 + (2 * g + 1)).to(tl.int32) & 0x3F
            else:
                k0 = 2 * g - 4
                k1 = k0 + 1
                b2_0 = tl.load(src_ptr + base + 12 + k0).to(tl.int32)
                b0_0 = tl.load(src_ptr + base + 4 + k0).to(tl.int32)
                b1_0 = tl.load(src_ptr + base + 8 + k0).to(tl.int32)
                sc_a = (b2_0 & 0x0F) | ((b0_0 >> 2) & 0x30)
                mn_a = (b2_0 >> 4) | ((b1_0 >> 2) & 0x30)
                b2_1 = tl.load(src_ptr + base + 12 + k1).to(tl.int32)
                b0_1 = tl.load(src_ptr + base + 4 + k1).to(tl.int32)
                b1_1 = tl.load(src_ptr + base + 8 + k1).to(tl.int32)
                sc_b = (b2_1 & 0x0F) | ((b0_1 >> 2) & 0x30)
                mn_b = (b2_1 >> 4) | ((b1_1 >> 2) & 0x30)
            q_lo = (q_bytes & 0x0F) | (((qh >> (2 * g)) & 1) << 4)
            q_hi = (q_bytes >> 4) | (((qh >> (2 * g + 1)) & 1) << 4)
            v_lo = d * sc_a.to(tl.float32) * q_lo.to(tl.float32) - dmin * mn_a.to(tl.float32)
            v_hi = d * sc_b.to(tl.float32) * q_hi.to(tl.float32) - dmin * mn_b.to(tl.float32)
            tl.store(dst_ptr + out_base + g * 64 + j32, v_lo.to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + out_base + g * 64 + 32 + j32, v_hi.to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_q3_k_kernel(src_ptr, dst_ptr, n_blocks):
        # One program per Q3_K super-block (256 elements = 16 sub-blocks of 16)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 110
        d_bits = tl.load(src_ptr + base + 108).to(tl.uint16) | (
            tl.load(src_ptr + base + 109).to(tl.uint16) << 8
        )
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        out_base = bid * 256
        j32 = tl.arange(0, 32)
        hmask = tl.load(src_ptr + base + j32).to(tl.int32)
        for half in tl.static_range(0, 2):
            qs = tl.load(src_ptr + base + 32 + half * 32 + j32).to(tl.int32)
            for m in tl.static_range(0, 4):
                sb = half * 4 + m
                s_lo = 2 * sb
                s_hi = s_lo + 1
                if s_lo < 8:
                    l_lo = tl.load(src_ptr + base + 96 + s_lo).to(tl.int32) & 0x0F
                    l_hi = tl.load(src_ptr + base + 96 + s_hi).to(tl.int32) & 0x0F
                else:
                    l_lo = (tl.load(src_ptr + base + 96 + (s_lo - 8)).to(tl.int32) >> 4) & 0x0F
                    l_hi = (tl.load(src_ptr + base + 96 + (s_hi - 8)).to(tl.int32) >> 4) & 0x0F
                h_lo = (tl.load(src_ptr + base + 104 + (s_lo % 4)).to(tl.int32) >> (2 * (s_lo // 4))) & 0x03
                h_hi = (tl.load(src_ptr + base + 104 + (s_hi % 4)).to(tl.int32) >> (2 * (s_hi // 4))) & 0x03
                sc_lo = ((l_lo | (h_lo << 4)) - 32).to(tl.float32)
                sc_hi = ((l_hi | (h_hi << 4)) - 32).to(tl.float32)
                sc = tl.where(j32 < 16, sc_lo, sc_hi)
                ql = (qs >> (2 * m)) & 3
                qh = ((hmask >> sb) & 1) ^ 1
                q = (ql - (qh << 2)).to(tl.float32)
                tl.store(dst_ptr + out_base + sb * 32 + j32, (d * sc * q).to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_iq1_m_kernel(src_ptr, grid_ptr, dst_ptr, n_blocks):
        # One program per IQ1_M super-block (256 elements = 16 sub-blocks of 16)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 56
        s0 = tl.load(src_ptr + base + 48).to(tl.int32) | (tl.load(src_ptr + base + 49).to(tl.int32) << 8)
        s1 = tl.load(src_ptr + base + 50).to(tl.int32) | (tl.load(src_ptr + base + 51).to(tl.int32) << 8)
        s2 = tl.load(src_ptr + base + 52).to(tl.int32) | (tl.load(src_ptr + base + 53).to(tl.int32) << 8)
        s3 = tl.load(src_ptr + base + 54).to(tl.int32) | (tl.load(src_ptr + base + 55).to(tl.int32) << 8)
        d_bits = (
            ((s0 & 0xF000) >> 12)
            | ((s1 & 0xF000) >> 8)
            | ((s2 & 0xF000) >> 4)
            | (s3 & 0xF000)
        )
        d = d_bits.to(tl.uint16).to(tl.float16, bitcast=True).to(tl.float32)
        out_base = bid * 256
        j8 = tl.arange(0, 8)
        for w in tl.static_range(0, 4):
            sw = s0 if w == 0 else (s1 if w == 1 else (s2 if w == 2 else s3))
            for sub in tl.static_range(0, 4):
                sc_idx = w * 4 + sub
                dl = d * (2.0 * ((sw >> (3 * sub)) & 7).to(tl.float32) + 1.0)
                qh_b = tl.load(src_ptr + base + 32 + sc_idx).to(tl.int32)
                qs0 = tl.load(src_ptr + base + 2 * sc_idx).to(tl.int32)
                qs1 = tl.load(src_ptr + base + 2 * sc_idx + 1).to(tl.int32)
                g0 = qs0 | ((qh_b & 7) << 8)
                delta0 = tl.where((qh_b & 8) == 0, 0.125, -0.125)
                v0 = dl * (tl.load(grid_ptr + g0.to(tl.int64) * 8 + j8) + delta0)
                tl.store(dst_ptr + out_base + sc_idx * 16 + j8, v0.to(dst_ptr.dtype.element_ty))
                g1 = qs1 | (((qh_b >> 4) & 7) << 8)
                delta1 = tl.where(((qh_b >> 4) & 8) == 0, 0.125, -0.125)
                v1 = dl * (tl.load(grid_ptr + g1.to(tl.int64) * 8 + j8) + delta1)
                tl.store(dst_ptr + out_base + sc_idx * 16 + 8 + j8, v1.to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_iq2_xs_kernel(src_ptr, grid_ptr, ksigns_ptr, dst_ptr, n_blocks):
        # One program per IQ2_XS super-block (256 elements = 16 sub-blocks of 16)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 74
        d_bits = tl.load(src_ptr + base).to(tl.uint16) | (tl.load(src_ptr + base + 1).to(tl.uint16) << 8)
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        out_base = bid * 256
        j8 = tl.arange(0, 8)
        for ib in tl.static_range(0, 16):
            sc_b = tl.load(src_ptr + base + 66 + (ib // 2)).to(tl.int32)
            sc = (sc_b >> ((ib & 1) * 4)) & 0x0F
            db = d * (0.5 + sc.to(tl.float32)) * 0.25
            for l_idx in tl.static_range(0, 2):
                q_off = base + 2 + (ib * 2 + l_idx) * 2
                q16 = tl.load(src_ptr + q_off).to(tl.int32) | (
                    tl.load(src_ptr + q_off + 1).to(tl.int32) << 8
                )
                g_idx = q16 & 511
                s_idx = q16 >> 9
                s_byte = tl.load(ksigns_ptr + s_idx).to(tl.int32)
                signs = tl.where(((s_byte >> j8) & 1) == 0, 1.0, -1.0)
                g_vals = tl.load(grid_ptr + g_idx.to(tl.int64) * 8 + j8)
                vals = db * g_vals * signs
                tl.store(dst_ptr + out_base + ib * 16 + l_idx * 8 + j8, vals.to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_q6_k_kernel(src_ptr, dst_ptr, n_blocks):
        # One program per Q6_K super-block (256 elements = 2 halves of 128)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 210
        d_bits = tl.load(src_ptr + base + 208).to(tl.uint16) | (
            tl.load(src_ptr + base + 209).to(tl.uint16) << 8
        )
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        out_base = bid * 256
        j32 = tl.arange(0, 32)
        is_hi = j32 // 16  # 0 for 0..15, 1 for 16..31
        for half in tl.static_range(0, 2):
            ql_off = base + half * 64
            qh_off = base + 128 + half * 32
            sc_off = base + 192 + half * 8
            ql0 = tl.load(src_ptr + ql_off + j32).to(tl.int32)
            ql1 = tl.load(src_ptr + ql_off + 32 + j32).to(tl.int32)
            qh = tl.load(src_ptr + qh_off + j32).to(tl.int32)

            q1 = ((ql0 & 0x0F) | ((qh & 0x03) << 4)) - 32
            q2 = ((ql1 & 0x0F) | (((qh >> 2) & 0x03) << 4)) - 32
            q3 = ((ql0 >> 4) | (((qh >> 4) & 0x03) << 4)) - 32
            q4 = ((ql1 >> 4) | (((qh >> 6) & 0x03) << 4)) - 32

            sc1 = tl.load(src_ptr + sc_off + is_hi).to(tl.int8, bitcast=True).to(tl.float32)
            sc2 = tl.load(src_ptr + sc_off + 2 + is_hi).to(tl.int8, bitcast=True).to(tl.float32)
            sc3 = tl.load(src_ptr + sc_off + 4 + is_hi).to(tl.int8, bitcast=True).to(tl.float32)
            sc4 = tl.load(src_ptr + sc_off + 6 + is_hi).to(tl.int8, bitcast=True).to(tl.float32)

            hb = out_base + half * 128
            tl.store(dst_ptr + hb + j32, (d * sc1 * q1.to(tl.float32)).to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + hb + 32 + j32, (d * sc2 * q2.to(tl.float32)).to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + hb + 64 + j32, (d * sc3 * q3.to(tl.float32)).to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + hb + 96 + j32, (d * sc4 * q4.to(tl.float32)).to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_iq4_xs_kernel(src_ptr, lut_ptr, dst_ptr, n_blocks):
        # One program per IQ4_XS super-block (256 elements = 8 sub-blocks of 32)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 136
        d_bits = tl.load(src_ptr + base).to(tl.uint16) | (tl.load(src_ptr + base + 1).to(tl.uint16) << 8)
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        scales_h = tl.load(src_ptr + base + 2).to(tl.int32) | (tl.load(src_ptr + base + 3).to(tl.int32) << 8)
        out_base = bid * 256
        j16 = tl.arange(0, 16)
        for ib in tl.static_range(0, 8):
            sl_byte = tl.load(src_ptr + base + 4 + (ib // 2)).to(tl.int32)
            sl = (sl_byte >> ((ib & 1) * 4)) & 0x0F
            sh = (scales_h >> (2 * ib)) & 0x03
            dl = d * ((sl | (sh << 4)) - 32).to(tl.float32)
            qs = tl.load(src_ptr + base + 8 + ib * 16 + j16).to(tl.int32)
            v_lo = tl.load(lut_ptr + (qs & 0x0F)) * dl
            v_hi = tl.load(lut_ptr + (qs >> 4)) * dl
            tl.store(dst_ptr + out_base + ib * 32 + j16, v_lo.to(dst_ptr.dtype.element_ty))
            tl.store(dst_ptr + out_base + ib * 32 + 16 + j16, v_hi.to(dst_ptr.dtype.element_ty))

    @triton.jit
    def dequant_iq1_s_kernel(src_ptr, grid_ptr, dst_ptr, n_blocks):
        # One program per IQ1_S super-block (256 elements = 8 sub-blocks of 32)
        bid = tl.program_id(0).to(tl.int64)
        if bid >= n_blocks:
            return
        base = bid * 50
        d_bits = tl.load(src_ptr + base).to(tl.uint16) | (tl.load(src_ptr + base + 1).to(tl.uint16) << 8)
        d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
        out_base = bid * 256
        j8 = tl.arange(0, 8)
        for ib in tl.static_range(0, 8):
            qh = tl.load(src_ptr + base + 34 + ib * 2).to(tl.int32) | (
                tl.load(src_ptr + base + 35 + ib * 2).to(tl.int32) << 8
            )
            dl = d * (2.0 * ((qh >> 12) & 7).to(tl.float32) + 1.0)
            delta = tl.where((qh & 0x8000) == 0, 0.125, -0.125)
            for l_idx in tl.static_range(0, 4):
                qs_b = tl.load(src_ptr + base + 2 + ib * 4 + l_idx).to(tl.int32)
                g_idx = qs_b | (((qh >> (3 * l_idx)) & 7) << 8)
                g_vals = tl.load(grid_ptr + g_idx.to(tl.int64) * 8 + j8)
                vals = dl * (g_vals + delta)
                tl.store(dst_ptr + out_base + ib * 32 + l_idx * 8 + j8, vals.to(dst_ptr.dtype.element_ty))

    # ---- Regime A: Fused decode GEMV kernels (M <= 8, zero scratch) ----

    @triton.jit
    def gemv_q4_0_kernel(
        x_ptr, w_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_om,
        BLOCK_M: tl.constexpr,
    ):
        # One program computes one output row n for all M rows (M <= 8)
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        m_idx = tl.arange(0, BLOCK_M)
        mask_m = m_idx < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks_k = K // 32
        row_base = n * n_blocks_k * 18
        j16 = tl.arange(0, 16)
        for kb in range(n_blocks_k):
            b_off = row_base + kb * 18
            d_bits = tl.load(w_ptr + b_off).to(tl.uint16) | (tl.load(w_ptr + b_off + 1).to(tl.uint16) << 8)
            d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
            qs = tl.load(w_ptr + b_off + 2 + j16).to(tl.int32)
            w_lo = ((qs & 0x0F) - 8).to(tl.float32) * d
            w_hi = ((qs >> 4) - 8).to(tl.float32) * d
            x_base = m_idx.to(tl.int64)[:, None] * stride_xm + kb * 32
            x_lo = tl.load(x_ptr + x_base + j16[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            x_hi = tl.load(x_ptr + x_base + 16 + j16[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(x_lo * w_lo[None, :] + x_hi * w_hi[None, :], axis=1)
        tl.store(out_ptr + m_idx.to(tl.int64) * stride_om + n, acc.to(out_ptr.dtype.element_ty), mask=mask_m)

    @triton.jit
    def gemv_q8_0_kernel(
        x_ptr, w_ptr, out_ptr,
        M, N, K,
        stride_xm, stride_om,
        BLOCK_M: tl.constexpr,
    ):
        n = tl.program_id(0).to(tl.int64)
        if n >= N:
            return
        m_idx = tl.arange(0, BLOCK_M)
        mask_m = m_idx < M
        acc = tl.zeros((BLOCK_M,), dtype=tl.float32)
        n_blocks_k = K // 32
        row_base = n * n_blocks_k * 34
        j32 = tl.arange(0, 32)
        for kb in range(n_blocks_k):
            b_off = row_base + kb * 34
            d_bits = tl.load(w_ptr + b_off).to(tl.uint16) | (tl.load(w_ptr + b_off + 1).to(tl.uint16) << 8)
            d = d_bits.to(tl.float16, bitcast=True).to(tl.float32)
            w_val = tl.load(w_ptr + b_off + 2 + j32).to(tl.int8, bitcast=True).to(tl.float32) * d
            x_base = m_idx.to(tl.int64)[:, None] * stride_xm + kb * 32
            x_val = tl.load(x_ptr + x_base + j32[None, :], mask=mask_m[:, None], other=0.0).to(tl.float32)
            acc += tl.sum(x_val * w_val[None, :], axis=1)
        tl.store(out_ptr + m_idx.to(tl.int64) * stride_om + n, acc.to(out_ptr.dtype.element_ty), mask=mask_m)

    _TRITON_KERNELS = {
        "dequant_q4_0": dequant_q4_0_kernel,
        "dequant_q4_1": dequant_q4_1_kernel,
        "dequant_q8_0": dequant_q8_0_kernel,
        "dequant_iq4_nl": dequant_iq4_nl_kernel,
        "dequant_mxfp4": dequant_mxfp4_kernel,
        "dequant_f8_e4m3_b32": dequant_f8_e4m3_b32_kernel,
        "dequant_q3_k": dequant_q3_k_kernel,
        "dequant_q4_k": dequant_q4_k_kernel,
        "dequant_q5_k": dequant_q5_k_kernel,
        "dequant_q6_k": dequant_q6_k_kernel,
        "dequant_iq4_xs": dequant_iq4_xs_kernel,
        "dequant_iq1_s": dequant_iq1_s_kernel,
        "dequant_iq1_m": dequant_iq1_m_kernel,
        "dequant_iq2_xs": dequant_iq2_xs_kernel,
        "gemv_q4_0": gemv_q4_0_kernel,
        "gemv_q8_0": gemv_q8_0_kernel,
    }
    return _TRITON_KERNELS


def dequantize_gguf_triton(
    packed: torch.Tensor,
    ggml_type: int | str,
    logical_shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    out: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize packed GGML ``uint8`` tensor using Triton on CUDA, or PyTorch fallback.

    When ``out`` is provided, writes directly into ``out`` (enabling single-scratch-buffer
    reuse in Regime B/C).
    """
    spec = get_ggml_format(ggml_type)
    tid = spec.type_id
    numel = 1
    for d in logical_shape:
        numel *= int(d)
    if numel == 0:
        return (
            out.reshape(logical_shape)
            if out is not None
            else torch.empty(logical_shape, dtype=dtype, device=packed.device)
        )

    raw = packed.contiguous().view(torch.uint8).reshape(-1)
    n_blocks = numel // spec.block_size

    if packed.device.type == "cuda" and _has_triton() and tid in (
        2, 3, 8, 11, 12, 13, 14, 17, 19, 20, 23, 29, 39, GGML_TYPE_F8_E4M3_B32
    ):
        dst = (
            out.reshape(-1)
            if out is not None
            else torch.empty((numel,), dtype=dtype, device=packed.device)
        )
        kernels = _get_triton_kernels()
        with torch.cuda.device(packed.device):
            if tid == 2:
                block_n = 32
                kernels["dequant_q4_0"][((n_blocks + block_n - 1) // block_n,)](
                    raw, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == 3:
                block_n = 32
                kernels["dequant_q4_1"][((n_blocks + block_n - 1) // block_n,)](
                    raw, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == 8:
                block_n = 16
                kernels["dequant_q8_0"][((n_blocks + block_n - 1) // block_n,)](
                    raw, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == 20:
                block_n = 32
                lut = get_iq_lut("iq4_nl_kvalues", packed.device)
                kernels["dequant_iq4_nl"][((n_blocks + block_n - 1) // block_n,)](
                    raw, lut, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == 39:
                block_n = 32
                lut = get_iq_lut("mxfp4_kvalues", packed.device)
                kernels["dequant_mxfp4"][((n_blocks + block_n - 1) // block_n,)](
                    raw, lut, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == GGML_TYPE_F8_E4M3_B32:
                block_n = 16
                lut = get_iq_lut("e4m3_lut", packed.device)
                kernels["dequant_f8_e4m3_b32"][((n_blocks + block_n - 1) // block_n,)](
                    raw, lut, dst, n_blocks, BLOCK_N=block_n, num_warps=4
                )
            elif tid == 11:
                kernels["dequant_q3_k"][(n_blocks,)](raw, dst, n_blocks, num_warps=2)
            elif tid == 12:
                kernels["dequant_q4_k"][(n_blocks,)](raw, dst, n_blocks, num_warps=2)
            elif tid == 13:
                kernels["dequant_q5_k"][(n_blocks,)](raw, dst, n_blocks, num_warps=2)
            elif tid == 14:
                kernels["dequant_q6_k"][(n_blocks,)](raw, dst, n_blocks, num_warps=2)
            elif tid == 17:
                kernels["dequant_iq2_xs"][(n_blocks,)](
                    raw,
                    get_iq_lut("iq2_xs_grid", packed.device),
                    get_iq_lut("ksigns_iq2xs", packed.device),
                    dst,
                    n_blocks,
                    num_warps=2,
                )
            elif tid == 23:
                kernels["dequant_iq4_xs"][(n_blocks,)](
                    raw, get_iq_lut("iq4_nl_kvalues", packed.device), dst, n_blocks, num_warps=2
                )
            elif tid == 19:
                kernels["dequant_iq1_s"][(n_blocks,)](
                    raw, get_iq_lut("iq1_s_grid", packed.device), dst, n_blocks, num_warps=2
                )
            elif tid == 29:
                kernels["dequant_iq1_m"][(n_blocks,)](
                    raw, get_iq_lut("iq1_s_grid", packed.device), dst, n_blocks, num_warps=2
                )
        return dst.reshape(logical_shape)

    # Pure-PyTorch fallback (exact across all 31+ types on CPU, MPS, and CUDA)
    decoded = dequantize_blocks_torch(raw.reshape(n_blocks, spec.block_bytes), tid, dtype=dtype)
    if out is not None:
        out.reshape(-1).copy_(decoded.reshape(-1))
        return out.reshape(logical_shape)
    return decoded.reshape(logical_shape)


def dequantize_gguf(
    packed: torch.Tensor,
    ggml_type: int | str,
    logical_shape: tuple[int, ...],
    *,
    dtype: torch.dtype = torch.bfloat16,
    use_scratch: bool = False,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Dequantize packed GGML tensor into ``dtype``, optionally using the per-device scratch."""
    numel = 1
    for d in logical_shape:
        numel *= int(d)
    out = _get_scratch_buffer(packed.device, numel, dtype) if use_scratch else None
    w = dequantize_gguf_triton(packed, ggml_type, logical_shape, dtype=dtype, out=out)
    if weight_scale is not None:
        s = weight_scale.to(device=w.device, dtype=w.dtype)
        if w.ndim == 2 and s.ndim == 1 and s.numel() > 1 and s.shape[0] == w.shape[0]:
            s = s.reshape(w.shape[0], 1)
        w = w * s
    return w


def _slice_linear_weight_scale(
    weight_scale: torch.Tensor | None,
    row_offset: int,
    eff_rows: int,
    total_out: int,
    in_features: int,
) -> torch.Tensor | None:
    """Slice and shape-align optional companion ``weight_scale`` for a 2D linear row slice.

    Guarantees per-row 1D scales ``(total_out,)`` always slice to ``(eff_rows, 1)`` (never
    mis-broadcasting against ``in_features``), 2D ``(total_out, 1|K)`` scales slice rows
    cleanly, and 3D+ grouped scales (e.g. ``(o_groups, o_lora_rank, ...)``) flatten over
    leading dims to ``(total_out, ...)`` before slicing and broadcasting over
    ``(eff_rows, in_features)``.
    """
    if weight_scale is None:
        return None
    if weight_scale.ndim == 0 or weight_scale.numel() == 1:
        return weight_scale

    if weight_scale.ndim == 1:
        if weight_scale.shape[0] == total_out:
            return weight_scale[row_offset : row_offset + eff_rows].reshape(eff_rows, 1)
        if weight_scale.shape[0] == in_features:
            return weight_scale.reshape(1, in_features)
        if weight_scale.shape[0] > 1 and total_out % weight_scale.shape[0] == 0:
            group_rows = total_out // weight_scale.shape[0]
            expanded = weight_scale.repeat_interleave(group_rows)
            return expanded[row_offset : row_offset + eff_rows].reshape(eff_rows, 1)
        return weight_scale

    def _align_cols(mat: torch.Tensor) -> torch.Tensor:
        cols = int(mat.shape[1])
        if cols == 1 or cols == in_features:
            return mat
        if cols > 1 and in_features % cols == 0:
            return mat.repeat_interleave(in_features // cols, dim=1)
        return mat

    if weight_scale.ndim == 2:
        if weight_scale.shape[0] == total_out:
            return _align_cols(weight_scale[row_offset : row_offset + eff_rows])
        if weight_scale.shape[0] == 1:
            return _align_cols(weight_scale)
        if weight_scale.shape[0] * weight_scale.shape[1] == total_out:
            return weight_scale.reshape(total_out, 1)[row_offset : row_offset + eff_rows]
        if weight_scale.shape[0] > 1 and total_out % weight_scale.shape[0] == 0:
            group_rows = total_out // weight_scale.shape[0]
            expanded = weight_scale.repeat_interleave(group_rows, dim=0)
            return _align_cols(expanded[row_offset : row_offset + eff_rows])
        return weight_scale

    # 3D+ grouped scales (e.g. (o_groups, o_lora_rank, 1|K) or (g0, g1, g2))
    total_elems = int(weight_scale.numel())
    if total_elems == total_out:
        return weight_scale.reshape(total_out, 1)[row_offset : row_offset + eff_rows]

    lead = 1
    for dim_idx, dim_size in enumerate(weight_scale.shape):
        lead *= int(dim_size)
        if lead == total_out:
            flat = weight_scale.reshape(total_out, -1)
            return _align_cols(flat[row_offset : row_offset + eff_rows])
        if lead > total_out:
            break

    if weight_scale.shape[0] > 1 and total_out % weight_scale.shape[0] == 0:
        flat = weight_scale.reshape(weight_scale.shape[0], -1)
        group_rows = total_out // weight_scale.shape[0]
        expanded = flat.repeat_interleave(group_rows, dim=0)
        return _align_cols(expanded[row_offset : row_offset + eff_rows])
    return weight_scale


def _slice_packed_rows(
    packed: torch.Tensor,
    ggml_type: int,
    in_features: int,
    row_offset: int,
    row_count: int,
) -> torch.Tensor:
    """Slice ``[row_offset : row_offset + row_count]`` rows from a 2D packed tensor without copying."""
    spec = get_ggml_format(ggml_type)
    row_bytes = (in_features // spec.block_size) * spec.block_bytes
    view2d = packed.view(torch.uint8).reshape(-1, row_bytes)
    if row_offset == 0 and row_count == view2d.shape[0]:
        return view2d
    return view2d[row_offset : row_offset + row_count]


def _decode_for_linear(
    packed: torch.Tensor,
    ggml_type: int,
    out_features: int,
    in_features: int,
    dtype: torch.dtype,
    *,
    row_offset: int = 0,
    row_count: int | None = None,
    weight_scale: torch.Tensor | None = None,
    consume_recompute: bool = False,
) -> torch.Tensor:
    """Decode weight slice into scratch (or single-layer recompute cache)."""
    global _RECOMPUTE_SLOT
    eff_rows = out_features if row_count is None else row_count
    cache_key = (id(packed), row_offset, eff_rows, dtype, packed.device)

    if _RECOMPUTE_DEPTH > 0 and _RECOMPUTE_SLOT is not None and _RECOMPUTE_SLOT[0] == cache_key:
        w = _RECOMPUTE_SLOT[1]
        if consume_recompute:
            _RECOMPUTE_SLOT = None
        return w

    sliced = _slice_packed_rows(packed, ggml_type, in_features, row_offset, eff_rows)
    sliced_scale = _slice_linear_weight_scale(
        weight_scale, row_offset, eff_rows, out_features, in_features
    )
    if _RECOMPUTE_DEPTH > 0 and not consume_recompute:
        # Allocate fresh (not scratch) for single-layer handoff into immediately following backward
        w = dequantize_gguf(
            sliced,
            ggml_type,
            (eff_rows, in_features),
            dtype=dtype,
            use_scratch=False,
            weight_scale=sliced_scale,
        )
        _RECOMPUTE_SLOT = (cache_key, w)
        return w

    return dequantize_gguf(
        sliced,
        ggml_type,
        (eff_rows, in_features),
        dtype=dtype,
        use_scratch=True,
        weight_scale=sliced_scale,
    )


def _try_regime_a_gemv(
    x_2d: torch.Tensor,
    packed: torch.Tensor,
    ggml_type: int,
    out_features: int,
    in_features: int,
    *,
    row_offset: int = 0,
    row_count: int | None = None,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor | None:
    """Regime A fused Triton GEMV for small-M decode (M <= 8) on CUDA."""
    m = x_2d.shape[0]
    if (
        m == 0
        or m > 8
        or x_2d.device.type != "cuda"
        or packed.device != x_2d.device
        or weight_scale is not None
        or ggml_type not in REGIME_A_TYPES
        or ggml_type not in (2, 8)
        or not _has_triton()
    ):
        return None
    eff_rows = out_features if row_count is None else row_count
    sliced = _slice_packed_rows(packed, ggml_type, in_features, row_offset, eff_rows).contiguous()
    x_c = x_2d.contiguous()
    out = torch.empty((m, eff_rows), dtype=x_c.dtype, device=x_c.device)
    block_m = 1 if m == 1 else (4 if m <= 4 else 8)
    kernels = _get_triton_kernels()
    with torch.cuda.device(x_c.device):
        if ggml_type == 2:
            kernels["gemv_q4_0"][(eff_rows,)](
                x_c, sliced, out, m, eff_rows, in_features, x_c.stride(0), out.stride(0), BLOCK_M=block_m, num_warps=2
            )
        elif ggml_type == 8:
            kernels["gemv_q8_0"][(eff_rows,)](
                x_c, sliced, out, m, eff_rows, in_features, x_c.stride(0), out.stride(0), BLOCK_M=block_m, num_warps=2
            )
    return out


class _GGUFLinearFn(torch.autograd.Function):
    """Autograd ``X @ W^T + b`` over frozen packed GGML ``uint8`` weights.

    Stores ONLY a Python reference to the packed ``uint8`` tensor on ``ctx`` (never
    saving dequantized weights across layers).
    """

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        packed_weight: torch.Tensor,
        bias: torch.Tensor | None,
        ggml_type: int,
        out_features: int,
        in_features: int,
        compute_dtype: torch.dtype,
        row_offset: int,
        row_count: int | None,
        weight_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        orig_shape = x.shape
        x_in = x.to(compute_dtype) if x.dtype != compute_dtype else x
        x_2d = x_in.reshape(-1, in_features)
        eff_rows = out_features if row_count is None else row_count

        ctx.packed_weight = packed_weight
        ctx.ggml_type = ggml_type
        ctx.out_features = out_features
        ctx.in_features = in_features
        ctx.compute_dtype = compute_dtype
        ctx.input_dtype = x.dtype
        ctx.row_offset = row_offset
        ctx.row_count = row_count
        ctx.weight_scale = weight_scale
        ctx.has_bias = bias is not None
        ctx.bias_requires_grad = bias is not None and bias.requires_grad

        # Regime A: small-M fused decode GEMV (only when not caching for checkpoint backward)
        y_2d = None
        if _RECOMPUTE_DEPTH == 0:
            y_2d = _try_regime_a_gemv(
                x_2d,
                packed_weight,
                ggml_type,
                out_features,
                in_features,
                row_offset=row_offset,
                row_count=row_count,
                weight_scale=weight_scale,
            )

        # Regime B: dequant into single reusable scratch + cuBLAS mm
        if y_2d is None:
            w = _decode_for_linear(
                packed_weight,
                ggml_type,
                out_features,
                in_features,
                compute_dtype,
                row_offset=row_offset,
                row_count=row_count,
                weight_scale=weight_scale,
                consume_recompute=False,
            )
            y_2d = torch.mm(x_2d, w.t())

        if bias is not None:
            y_2d = y_2d + bias.to(device=y_2d.device, dtype=y_2d.dtype)
        return y_2d.reshape(*orig_shape[:-1], eff_rows)

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        grad_x = None
        grad_bias = None
        dy_2d = grad_output.reshape(-1, grad_output.shape[-1])
        dy_c = dy_2d.to(ctx.compute_dtype) if dy_2d.dtype != ctx.compute_dtype else dy_2d

        if ctx.needs_input_grad[0]:
            w = _decode_for_linear(
                ctx.packed_weight,
                ctx.ggml_type,
                ctx.out_features,
                ctx.in_features,
                ctx.compute_dtype,
                row_offset=ctx.row_offset,
                row_count=ctx.row_count,
                weight_scale=ctx.weight_scale,
                consume_recompute=True,
            )
            dx_2d = torch.mm(dy_c, w)
            grad_x = dx_2d.reshape(*grad_output.shape[:-1], ctx.in_features).to(ctx.input_dtype)

        if ctx.has_bias and ctx.bias_requires_grad and ctx.needs_input_grad[2]:
            grad_bias = dy_2d.sum(dim=0)

        return grad_x, None, grad_bias, None, None, None, None, None, None, None


def gguf_linear(
    x: torch.Tensor,
    packed_weight: torch.Tensor,
    ggml_type: int | str,
    logical_shape: tuple[int, int],
    *,
    bias: torch.Tensor | None = None,
    compute_dtype: torch.dtype | None = None,
    row_offset: int = 0,
    row_count: int | None = None,
    weight_scale: torch.Tensor | None = None,
) -> torch.Tensor:
    """Compute ``x @ W^T + bias`` where ``W`` is stored as packed GGML ``uint8`` bytes."""
    spec = get_ggml_format(ggml_type)
    out_features, in_features = int(logical_shape[0]), int(logical_shape[1])
    cdtype = compute_dtype or (x.dtype if x.is_floating_point() else torch.bfloat16)

    if torch.is_grad_enabled() and (x.requires_grad or (bias is not None and bias.requires_grad)):
        return _GGUFLinearFn.apply(
            x,
            packed_weight,
            bias,
            spec.type_id,
            out_features,
            in_features,
            cdtype,
            int(row_offset),
            row_count,
            weight_scale,
        )

    orig_shape = x.shape
    x_in = x.to(cdtype) if x.dtype != cdtype else x
    x_2d = x_in.reshape(-1, in_features)
    eff_rows = out_features if row_count is None else row_count
    y_2d = _try_regime_a_gemv(
        x_2d,
        packed_weight,
        spec.type_id,
        out_features,
        in_features,
        row_offset=row_offset,
        row_count=row_count,
        weight_scale=weight_scale,
    )
    if y_2d is None:
        w = _decode_for_linear(
            packed_weight,
            spec.type_id,
            out_features,
            in_features,
            cdtype,
            row_offset=row_offset,
            row_count=row_count,
            weight_scale=weight_scale,
            consume_recompute=False,
        )
        y_2d = torch.mm(x_2d, w.t())
    if bias is not None:
        y_2d = y_2d + bias.to(device=y_2d.device, dtype=y_2d.dtype)
    return y_2d.reshape(*orig_shape[:-1], eff_rows)


# ---------------------------------------------------------------------------
# Regime C: Active-expert-only window-chunked grouped MoE GEMM
# ---------------------------------------------------------------------------

_DEFAULT_EXPERT_WINDOW_BYTES = 64 * 1024 * 1024  # 64 MiB bounded scratch window


def _slice_expert_weight_scale(
    weight_scale: torch.Tensor | None,
    idx_t: torch.Tensor,
    num_experts: int,
    out_dim: int,
    in_dim: int,
) -> torch.Tensor | None:
    """Slice and shape-align optional companion ``weight_scale`` for active experts ``idx_t``."""
    if weight_scale is None:
        return None
    k_win = int(idx_t.numel())
    if weight_scale.ndim >= 1 and weight_scale.shape[0] == num_experts:
        s = weight_scale.index_select(0, idx_t.to(device=weight_scale.device, dtype=torch.long))
        if s.ndim == 1:
            return s.reshape(k_win, 1, 1)
        if s.ndim == 2:
            if s.shape[1] == out_dim:
                return s.reshape(k_win, out_dim, 1)
            if s.shape[1] == in_dim:
                return s.reshape(k_win, 1, in_dim)
            return s.unsqueeze(-1)
        return s
    return weight_scale


def _grouped_mm_impl(
    x: torch.Tensor,
    packed_experts: torch.Tensor,
    counts: torch.Tensor,
    ggml_type: int,
    logical_shape: tuple[int, int, int],
    *,
    transpose_weight: bool,
    compute_dtype: torch.dtype,
    weight_scale: torch.Tensor | None = None,
    window_bytes: int = _DEFAULT_EXPERT_WINDOW_BYTES,
) -> torch.Tensor:
    """Active-expert-only window-chunked dequant + GEMM over ``(E, out, in)`` packed experts.

    ``x`` has shape ``(total_rows, K)`` sorted by expert index; ``counts`` has shape ``(E,)``.
    When ``transpose_weight=True`` (forward): computes ``x_e @ W_e^T`` with ``W_e: (out, in)``.
    When ``transpose_weight=False`` (backward): computes ``x_e @ W_e`` with ``W_e: (out, in)``.
    """
    num_experts, out_dim, in_dim = int(logical_shape[0]), int(logical_shape[1]), int(logical_shape[2])
    out_cols = out_dim if transpose_weight else in_dim
    total_rows = x.shape[0]
    out = torch.empty((total_rows, out_cols), dtype=compute_dtype, device=x.device)
    if total_rows == 0:
        return out

    x_c = x.to(compute_dtype) if x.dtype != compute_dtype else x
    spec = get_ggml_format(ggml_type)
    expert_packed_bytes = out_dim * (in_dim // spec.block_size) * spec.block_bytes
    packed_flat = packed_experts.view(torch.uint8).reshape(num_experts, expert_packed_bytes)

    counts_list = counts.detach().to("cpu").tolist()
    offsets: list[int] = []
    cur = 0
    active_ids: list[int] = []
    for e_idx, cnt in enumerate(counts_list):
        offsets.append(cur)
        c_int = int(cnt)
        if c_int > 0:
            active_ids.append(e_idx)
        cur += c_int

    if not active_ids:
        return out

    elem_bytes = compute_dtype.itemsize
    single_expert_bytes = out_dim * in_dim * elem_bytes
    window_experts = max(1, min(len(active_ids), window_bytes // max(1, single_expert_bytes)))

    for w_start in range(0, len(active_ids), window_experts):
        batch_ids = active_ids[w_start : w_start + window_experts]
        k_win = len(batch_ids)
        idx_t = torch.tensor(batch_ids, dtype=torch.long, device=packed_flat.device)
        batch_packed = packed_flat.index_select(0, idx_t)
        if batch_packed.device != x_c.device:
            batch_packed = batch_packed.to(x_c.device, non_blocking=True)
        s_win = _slice_expert_weight_scale(weight_scale, idx_t, num_experts, out_dim, in_dim)
        w_win = dequantize_gguf(
            batch_packed,
            ggml_type,
            (k_win, out_dim, in_dim),
            dtype=compute_dtype,
            use_scratch=True,
            weight_scale=s_win,
        )
        for local_i, e_idx in enumerate(batch_ids):
            r0 = offsets[e_idx]
            r1 = r0 + int(counts_list[e_idx])
            if transpose_weight:
                out[r0:r1] = torch.mm(x_c[r0:r1], w_win[local_i].t())
            else:
                out[r0:r1] = torch.mm(x_c[r0:r1], w_win[local_i])
    return out


class _GGUFGroupedMMFn(torch.autograd.Function):
    """Autograd grouped GEMM over frozen packed GGML 3D MoE experts ``(E, out, in)``."""

    @staticmethod
    def forward(
        ctx: Any,
        x: torch.Tensor,
        counts: torch.Tensor,
        packed_experts: torch.Tensor,
        ggml_type: int,
        logical_shape: tuple[int, int, int],
        compute_dtype: torch.dtype,
        weight_scale: torch.Tensor | None,
    ) -> torch.Tensor:
        ctx.packed_experts = packed_experts
        ctx.ggml_type = ggml_type
        ctx.logical_shape = logical_shape
        ctx.compute_dtype = compute_dtype
        ctx.weight_scale = weight_scale
        ctx.input_dtype = x.dtype
        ctx.save_for_backward(counts)
        return _grouped_mm_impl(
            x,
            packed_experts,
            counts,
            ggml_type,
            logical_shape,
            transpose_weight=True,
            compute_dtype=compute_dtype,
            weight_scale=weight_scale,
        )

    @staticmethod
    def backward(ctx: Any, grad_output: torch.Tensor) -> tuple[Any, ...]:
        (counts,) = ctx.saved_tensors
        grad_x = None
        if ctx.needs_input_grad[0]:
            grad_x = _grouped_mm_impl(
                grad_output.contiguous(),
                ctx.packed_experts,
                counts,
                ctx.ggml_type,
                ctx.logical_shape,
                transpose_weight=False,
                compute_dtype=ctx.compute_dtype,
                weight_scale=ctx.weight_scale,
            ).to(ctx.input_dtype)
        return grad_x, None, None, None, None, None, None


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
    """Active-expert-only window-chunked grouped MoE matmul ``x_e @ W_e^T``."""
    spec = get_ggml_format(ggml_type)
    cdtype = compute_dtype or (x.dtype if x.is_floating_point() else torch.bfloat16)
    if torch.is_grad_enabled() and x.requires_grad:
        return _GGUFGroupedMMFn.apply(
            x, counts, packed_experts, spec.type_id, logical_shape, cdtype, weight_scale
        )
    return _grouped_mm_impl(
        x,
        packed_experts,
        counts,
        spec.type_id,
        logical_shape,
        transpose_weight=True,
        compute_dtype=cdtype,
        weight_scale=weight_scale,
    )
