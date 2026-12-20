"""Clean-room, model-agnostic compressed KV cache for local Hugging Face generation.

Provides strictly opt-in 4-bit (``int4``) and 3-bit (``int3``) key/value compression
with online per-channel centering + diagonal whitening and deterministic per-layer
orthogonal Randomized Walsh-Hadamard rotation (WRHT), exact native-precision attention
sink and recent-tail protection, and fused zero-point-factored Triton Split-K decode
attention on CUDA (with transparent PyTorch dequantization + SDPA or exact eager
attention fallback on CPU, Apple Silicon MPS, masked/batched passes, and layers with
special attention modifiers).

Zero-torch import boundary:
    Importing this module or ``from actuator import CompressedKVCache`` imports only
    the Python standard library and ``actuator.errors``. ``torch``, ``triton``, and
    ``transformers`` are imported lazily on first cache instantiation or model setup.
"""

from __future__ import annotations

import ast
import collections
import contextlib
import inspect
import math
import sys
import textwrap
import threading
from collections.abc import Iterator, Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "ATTN_IMPL_NAME",
    "KV_CACHE_MODES",
    "CompressedKVCache",
    "cache_generate_kwarg",
    "enable_compressed_kv_attention",
    "model_uses_compressed_kv_attention",
    "normalize_kv_cache_mode",
    "partition_equal_length_groups",
    "register_compressed_kv_attention",
    "restore_attn_implementation",
    "scoped_compressed_kv_attention",
]

KV_CACHE_MODES: tuple[str, ...] = ("int4", "int3")
"""Supported compressed KV cache modes for ``actuator chat --kv-cache`` and ``CompressedKVCache``."""

ATTN_IMPL_NAME = "actuator_compressed_kv"
"""Registered ``transformers`` attention implementation key for fused compressed KV decode."""

# Max (1960) optimal uniform 8-level mid-riser Gaussian clip:
# delta* = 0.5860 * sigma -> outermost level = 3.5 * 0.5860 * sigma = 2.051 * sigma
_THREE_BIT_GAUSSIAN_RMS_CLIP = 2.051
_DEFAULT_RHT_SEED = 20261215
_WHITEN_STD_FLOOR = 0.05
_FP16_MAX = 65504.0
_FP16_DOT_Q_MAX_ABS = 1024.0
_MAX_TRANSFORM_CACHE_ENTRIES = 512


_KV_CACHE_DISABLED: frozenset[str] = frozenset({"none", "off", "false", ""})


def normalize_kv_cache_mode(mode: Any) -> str | None:
    """Validate and normalize an optional KV cache mode before any model loads.

    Accepts ``None``, ``"none"``/``"off"`` (disabled -> ``None``), ``"int4"``, or ``"int3"``
    (case-insensitive, stripped). Raises :class:`~actuator.errors.ActuatorRefusal` for any
    other value.
    """
    if mode is None:
        return None
    if isinstance(mode, bool) or not isinstance(mode, str):
        raise ActuatorRefusal(
            f"--kv-cache {mode!r}: choose 'int4', 'int3', or 'none' (full precision)."
        )
    cleaned = mode.strip().lower()
    if cleaned in _KV_CACHE_DISABLED:
        return None
    if cleaned in KV_CACHE_MODES:
        return cleaned
    choices = ", ".join(repr(m) for m in KV_CACHE_MODES)
    raise ActuatorRefusal(
        f"--kv-cache {mode!r}: unsupported KV cache mode; choose one of {choices}, "
        f"or 'none' for full precision."
    )


def _resolve_bits(mode: Any = None, bits: Any = None) -> int:
    """Resolve and validate quantization bits from ``mode`` and/or ``bits`` (stdlib only)."""
    norm_mode = normalize_kv_cache_mode(mode)
    if mode is not None and norm_mode is None:
        raise ActuatorRefusal(
            f"CompressedKVCache(mode={mode!r}) disables KV compression; omit CompressedKVCache "
            "or choose mode='int4' or mode='int3'."
        )
    if bits is not None and (isinstance(bits, bool) or not isinstance(bits, int) or bits not in (3, 4)):
        raise ActuatorRefusal(
            f"bits={bits!r}: unsupported KV cache quantization bits; expected 3 or 4."
        )
    if norm_mode is not None:
        mode_bits = 4 if norm_mode == "int4" else 3
        if bits is not None and bits != mode_bits:
            raise ActuatorRefusal(
                f"Conflicting KV cache settings: mode={norm_mode!r} uses {mode_bits}-bit "
                f"quantization, but bits={bits} was also passed."
            )
        return mode_bits
    return int(bits) if bits is not None else 4


def _validate_cache_options(
    *,
    sink_tokens: Any,
    recent_tokens: Any,
    block_size: Any,
    whiten: Any,
    rotate: Any,
    fused: Any,
) -> tuple[int, int, int, bool, bool, bool | None]:
    if isinstance(sink_tokens, bool) or not isinstance(sink_tokens, int) or sink_tokens < 0:
        raise ActuatorRefusal(
            f"sink_tokens={sink_tokens!r}: give a whole number of tokens, 0 or more."
        )
    if isinstance(recent_tokens, bool) or not isinstance(recent_tokens, int) or recent_tokens < 0:
        raise ActuatorRefusal(
            f"recent_tokens={recent_tokens!r}: give a whole number of tokens, 0 or more."
        )
    if isinstance(block_size, bool) or not isinstance(block_size, int) or block_size < 1:
        raise ActuatorRefusal(
            f"block_size={block_size!r}: give a whole number of tokens, 1 or more."
        )
    if not isinstance(whiten, bool):
        raise ActuatorRefusal(f"whiten={whiten!r}: expected True or False.")
    if not isinstance(rotate, bool):
        raise ActuatorRefusal(f"rotate={rotate!r}: expected True or False.")
    if fused is not None and not isinstance(fused, bool):
        raise ActuatorRefusal(f"fused={fused!r}: expected True, False, or None.")
    return sink_tokens, recent_tokens, block_size, whiten, rotate, fused


def _coerce_int(value: Any) -> int:
    """Normalize a Python int or 0-D scalar tensor into a plain Python int."""
    if isinstance(value, bool):
        raise TypeError(f"Expected integer token count, got bool {value!r}")
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    if n <= 1:
        return 1
    return 1 << (n - 1).bit_length()


# =============================================================================
# Lazy Transform, Quantization, Triton Kernel, and Cache Implementation State
# =============================================================================

_TRANSFORM_LOCK = threading.Lock()
_HADAMARD_CACHE: dict[tuple[int, str, Any], tuple[Any, Any]] = {}
_RHT_CACHE: dict[tuple[int, int, str, int], tuple[Any, Any, Any]] = {}

_DEVICE_CAP_LOCK = threading.Lock()
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}

_TRITON_LOCK = threading.Lock()
_TRITON_KERNELS: dict[str, Any] | None = None
_TRITON_UNAVAILABLE = False

_CACHE_CLASSES_LOCK = threading.Lock()
_CACHE_CLASSES: dict[str, Any] = {}

_ATTN_LOCK = threading.Lock()
_ATTENTION_REGISTERED = False

_AST_LOCK = threading.Lock()
_OPAQUE_ATTN_CLASS_CACHE: dict[type, bool] = {}


def _use_fp16_dot(device: Any) -> bool:
    """Return True on pre-Ampere CUDA GPUs (SM < 8.0, e.g. Turing SM75) lacking BF16 tensor cores."""
    import torch

    if device.type != "cuda":
        return False
    if getattr(torch.version, "hip", None) is not None:
        return False
    idx = device.index if device.index is not None else torch.cuda.current_device()
    with _DEVICE_CAP_LOCK:
        cap = _DEVICE_CAP_CACHE.get(idx)
        if cap is None:
            cap = torch.cuda.get_device_capability(idx)
            _DEVICE_CAP_CACHE[idx] = cap
    return cap[0] < 8


def _record_cuda_event(device: Any) -> Any:
    import torch

    if device.type != "cuda":
        return None
    event = torch.cuda.Event()
    event.record(torch.cuda.current_stream(device))
    return event


def _sync_and_record_stream(device: Any, event: Any, *tensors: Any) -> None:
    if device.type != "cuda":
        return
    import torch

    stream = torch.cuda.current_stream(device)
    if event is not None:
        stream.wait_event(event)
    for t in tensors:
        if t is not None and t.device.type == "cuda":
            t.record_stream(stream)


def _build_hadamard_matrix(dim: int, device: Any, dtype: Any) -> Any:
    """Return normalized symmetric Sylvester Walsh-Hadamard matrix (H^T = H, H^2 = I)."""
    import torch

    if not _is_power_of_two(dim):
        raise ValueError(f"Hadamard dimension must be a power of 2, got {dim}")
    key = (dim, str(device), dtype)
    with _TRANSFORM_LOCK:
        cached = _HADAMARD_CACHE.get(key)
    if cached is not None:
        tensor, event = cached
        _sync_and_record_stream(device, event, tensor)
        return tensor
    h = torch.ones((1, 1), dtype=torch.float32, device=device)
    while h.shape[0] < dim:
        top = torch.cat([h, h], dim=1)
        bot = torch.cat([h, -h], dim=1)
        h = torch.cat([top, bot], dim=0)
    h = (h / math.sqrt(float(dim))).to(dtype).contiguous()
    event = _record_cuda_event(device)
    with _TRANSFORM_LOCK:
        if len(_HADAMARD_CACHE) >= _MAX_TRANSFORM_CACHE_ENTRIES:
            _HADAMARD_CACHE.clear()
        _HADAMARD_CACHE[key] = (h, event)
    _sync_and_record_stream(device, None, h)
    return h


def _build_layer_rht_matrices(
    dim: int,
    layer_idx: int,
    device: Any,
    seed: int = _DEFAULT_RHT_SEED,
) -> tuple[Any, Any]:
    """Build deterministic per-layer orthogonal RHT matrices for row-vector transforms.

    In row-vector form: ``x_rot = (x * d) @ H = x @ (diag(d) @ H) = x @ r_mat``,
    and exact inverse is ``o = o_rot @ r_mat_t`` because ``r_mat @ r_mat_t = I``.
    """
    import torch

    key = (dim, layer_idx, str(device), seed)
    with _TRANSFORM_LOCK:
        cached = _RHT_CACHE.get(key)
    if cached is not None:
        r_mat, r_mat_t, event = cached
        _sync_and_record_stream(device, event, r_mat, r_mat_t)
        return r_mat, r_mat_t
    h = _build_hadamard_matrix(dim, device=device, dtype=torch.float32)
    gen = torch.Generator(device="cpu")
    gen.manual_seed(seed + layer_idx * 10007)
    signs = torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8)
    d = (signs.to(torch.float32) * 2.0 - 1.0).to(device)
    r_mat = (d[:, None] * h).contiguous()
    r_mat_t = r_mat.t().contiguous()
    event = _record_cuda_event(device)
    with _TRANSFORM_LOCK:
        if len(_RHT_CACHE) >= _MAX_TRANSFORM_CACHE_ENTRIES:
            _RHT_CACHE.clear()
        _RHT_CACHE[key] = (r_mat, r_mat_t, event)
    _sync_and_record_stream(device, None, r_mat, r_mat_t)
    return r_mat, r_mat_t


def quantize_pack_int4(x: Any) -> tuple[Any, Any]:
    """Per-token symmetric-around-7.5 4-bit quantization with half-split nibble packing.

    Args:
        x: ``[B, H_kv, L, D]`` tensor with ``D`` divisible by 2.
    Returns:
        ``(packed, scale)`` with ``packed: [B, H_kv, L, D // 2] uint8`` and
        ``scale: [B, H_kv, L] float16``.
    """
    import torch

    x_f32 = x.float()
    max_abs = x_f32.abs().amax(dim=-1)
    scale_fp16 = (max_abs.clamp_min(1e-8) / 7.5).clamp_max(_FP16_MAX).to(torch.float16)
    scale_eff = scale_fp16.float().clamp_min(1e-7)
    q = torch.clamp(torch.round(x_f32 / scale_eff.unsqueeze(-1) + 7.5), 0.0, 15.0).to(torch.uint8)
    half = x.shape[-1] // 2
    packed = (q[..., :half] | (q[..., half:] << 4)).contiguous()
    return packed, scale_fp16.contiguous()


def dequantize_unpack_int4(packed: Any, scale: Any, out_dtype: Any = None) -> Any:
    """Exact reference dequantization for half-split 4-bit packed tensors."""
    import torch

    dtype = torch.float32 if out_dtype is None else out_dtype
    lo = (packed & 0x0F).to(torch.float32) - 7.5
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.5
    x = torch.cat([lo, hi], dim=-1) * scale.float().unsqueeze(-1)
    return x.to(dtype)


def quantize_pack_int3(x: Any) -> tuple[Any, Any]:
    """Per-token symmetric-around-3.5 3-bit quantization with exact 3.0 bits/val bit-plane packing.

    Uses Max (1960) optimal Gaussian RMS clipping ``min(max_abs, 2.051 * rms) / 3.5``.

    Args:
        x: ``[B, H_kv, L, D]`` tensor with ``D`` divisible by 8.
    Returns:
        ``(packed, scale)`` with ``packed: [B, H_kv, L, 3 * (D // 8)] uint8`` and
        ``scale: [B, H_kv, L] float16``.
    """
    import torch

    x_f32 = x.float()
    max_abs = x_f32.abs().amax(dim=-1)
    rms = torch.sqrt(torch.mean(x_f32 * x_f32, dim=-1).clamp_min(1e-12))
    clip = torch.minimum(max_abs, _THREE_BIT_GAUSSIAN_RMS_CLIP * rms).clamp_min(1e-8)
    scale_fp16 = (clip / 3.5).clamp_max(_FP16_MAX).to(torch.float16)
    scale_eff = scale_fp16.float().clamp_min(1e-7)
    q = torch.clamp(torch.round(x_f32 / scale_eff.unsqueeze(-1) + 3.5), 0.0, 7.0).to(torch.uint8)
    dim = x.shape[-1]
    bytes_per_plane = dim // 8
    q_grp = q.view(*q.shape[:-1], bytes_per_plane, 8)
    weights = (1 << torch.arange(8, device=x.device, dtype=torch.int32)).view(1, 1, 1, 1, 8)
    p0 = (((q_grp & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    p1 = ((((q_grp >> 1) & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    p2 = ((((q_grp >> 2) & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    packed = torch.cat([p0, p1, p2], dim=-1).contiguous()
    return packed, scale_fp16.contiguous()


def dequantize_unpack_int3(packed: Any, scale: Any, out_dtype: Any = None) -> Any:
    """Exact reference dequantization for 3-bit bit-plane packed tensors."""
    import torch

    dtype = torch.float32 if out_dtype is None else out_dtype
    bytes_per_plane = packed.shape[-1] // 3
    dim = bytes_per_plane * 8
    p0 = packed[..., :bytes_per_plane]
    p1 = packed[..., bytes_per_plane : 2 * bytes_per_plane]
    p2 = packed[..., 2 * bytes_per_plane :]
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    b0 = (p0.unsqueeze(-1) >> shifts) & 1
    b1 = (p1.unsqueeze(-1) >> shifts) & 1
    b2 = (p2.unsqueeze(-1) >> shifts) & 1
    q = (b0 | (b1 << 1) | (b2 << 2)).reshape(*packed.shape[:-1], dim)
    x = (q.to(torch.float32) - 3.5) * scale.float().unsqueeze(-1)
    return x.to(dtype)


# =============================================================================
# Lazy Fused Triton Split-K Decode + Exact Sink/Recent Online Merge Kernels
# =============================================================================


def _get_triton_kernels() -> dict[str, Any] | None:
    """Lazily import Triton and compile the Split-K decode kernels on first CUDA use."""
    global _TRITON_KERNELS, _TRITON_UNAVAILABLE
    if _TRITON_KERNELS is not None:
        return _TRITON_KERNELS
    if _TRITON_UNAVAILABLE:
        return None
    with _TRITON_LOCK:
        if _TRITON_KERNELS is not None:
            return _TRITON_KERNELS
        if _TRITON_UNAVAILABLE:
            return None
        try:
            import triton
            import triton.language as tl
        except ImportError:
            _TRITON_UNAVAILABLE = True
            return None

        @triton.jit
        def _splitk_decode_int4_kernel(
            Q,
            K_packed,
            K_scale,
            V_packed,
            V_scale,
            Partial_O,
            Partial_LSE,
            L_q,
            sm_scale,
            num_splits,
            H_kv,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ksb,
            stride_ksh,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_vsb,
            stride_vsh,
            stride_ob,
            stride_oh,
            stride_os,
            stride_lb,
            stride_lh,
            G: tl.constexpr,
            M_PAD: tl.constexpr,
            HALF_DIM: tl.constexpr,
            BLOCK_N: tl.constexpr,
            USE_FP16_DOT: tl.constexpr,
        ):
            bh_kv = tl.program_id(0).to(tl.int64)
            split_id_i32 = tl.program_id(1)
            split_id = split_id_i32.to(tl.int64)
            b = bh_kv // H_kv
            h_kv = bh_kv % H_kv

            offs_m = tl.arange(0, M_PAD)
            mask_m = offs_m < G
            offs_m64 = offs_m.to(tl.int64)
            offs_hd = tl.arange(0, HALF_DIM)
            offs_hd64 = offs_hd.to(tl.int64)
            offs_hd_hi64 = (offs_hd + HALF_DIM).to(tl.int64)

            tokens_per_split = tl.cdiv(L_q, num_splits)
            start_n = split_id_i32 * tokens_per_split
            end_n = tl.minimum(start_n + tokens_per_split, L_q)

            g_i64 = tl.full([], G, tl.int64)
            o_base = Partial_O + b * stride_ob + (h_kv * g_i64) * stride_oh + split_id * stride_os
            l_base = Partial_LSE + b * stride_lb + (h_kv * g_i64) * stride_lh + split_id

            if start_n >= end_n:
                zeros = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_hd64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_hd_hi64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    l_base + offs_m64 * stride_lh,
                    tl.full([M_PAD], -float("inf"), dtype=tl.float32),
                    mask=mask_m,
                )
                return

            q_base = Q + b * stride_qb + (h_kv * g_i64) * stride_qh
            q_lo_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_hd64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)
            q_hi_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_hd_hi64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)

            # Match exact dot-input values for zero-point factoring (zero rounding bias)
            if USE_FP16_DOT:
                q_lo = q_lo_f32.to(tl.float16)
                q_hi = q_hi_f32.to(tl.float16)
            else:
                q_lo = q_lo_f32.to(tl.bfloat16)
                q_hi = q_hi_f32.to(tl.bfloat16)
            q_zp_bias = 7.5 * (
                tl.sum(q_lo.to(tl.float32), axis=1) + tl.sum(q_hi.to(tl.float32), axis=1)
            )

            kp_base = K_packed + b * stride_kb + h_kv * stride_kh
            ks_base = K_scale + b * stride_ksb + h_kv * stride_ksh
            vp_base = V_packed + b * stride_vb + h_kv * stride_vh
            vs_base = V_scale + b * stride_vsb + h_kv * stride_vsh

            m_i = tl.full([M_PAD], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([M_PAD], dtype=tl.float32)
            acc_lo = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
            acc_hi = tl.zeros([M_PAD, HALF_DIM], dtype=tl.float32)
            z_i = tl.zeros([M_PAD], dtype=tl.float32)

            for cur_n in range(start_n, end_n, BLOCK_N):
                offs_n = cur_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < end_n
                offs_n64 = offs_n.to(tl.int64)

                pk = tl.load(
                    kp_base + offs_n64[:, None] * stride_kn + offs_hd64[None, :],
                    mask=mask_n[:, None],
                    other=0,
                )
                sk = tl.load(ks_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)

                # Integers 0..15 are bit-exact in both BF16 and FP16
                if USE_FP16_DOT:
                    k_lo = (pk & 0x0F).to(tl.float16)
                    k_hi = ((pk >> 4) & 0x0F).to(tl.float16)
                else:
                    k_lo = (pk & 0x0F).to(tl.bfloat16)
                    k_hi = ((pk >> 4) & 0x0F).to(tl.bfloat16)

                dot_qk = tl.dot(q_lo, tl.trans(k_lo), out_dtype=tl.float32) + tl.dot(
                    q_hi, tl.trans(k_hi), out_dtype=tl.float32
                )
                scores = (dot_qk - q_zp_bias[:, None]) * (sm_scale * sk[None, :])
                scores = tl.where(mask_n[None, :], scores, -float("inf"))

                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(
                    tl.where(
                        mask_n[None, :] & has_valid[:, None],
                        scores - m_new[:, None],
                        -float("inf"),
                    )
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)

                pv = tl.load(
                    vp_base + offs_n64[:, None] * stride_vn + offs_hd64[None, :],
                    mask=mask_n[:, None],
                    other=0,
                )
                sv = tl.load(vs_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                pw = p * sv[None, :]
                if USE_FP16_DOT:
                    pw_dot = pw.to(tl.float16)
                    v_lo = (pv & 0x0F).to(tl.float16)
                    v_hi = ((pv >> 4) & 0x0F).to(tl.float16)
                else:
                    pw_dot = pw.to(tl.bfloat16)
                    v_lo = (pv & 0x0F).to(tl.bfloat16)
                    v_hi = ((pv >> 4) & 0x0F).to(tl.bfloat16)

                acc_lo = acc_lo * alpha[:, None] + tl.dot(pw_dot, v_lo, out_dtype=tl.float32)
                acc_hi = acc_hi * alpha[:, None] + tl.dot(pw_dot, v_hi, out_dtype=tl.float32)
                z_i = z_i * alpha + tl.sum(pw_dot.to(tl.float32), axis=1)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out_lo = (acc_lo - 7.5 * z_i[:, None]) * inv_l[:, None]
            out_hi = (acc_hi - 7.5 * z_i[:, None]) * inv_l[:, None]
            lse = tl.where(
                l_i > 0.0, m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)), -float("inf")
            )

            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_hd64[None, :],
                out_lo,
                mask=mask_m[:, None],
            )
            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_hd_hi64[None, :],
                out_hi,
                mask=mask_m[:, None],
            )
            tl.store(l_base + offs_m64 * stride_lh, lse, mask=mask_m)

        @triton.jit
        def _splitk_decode_int3_kernel(
            Q,
            K_packed,
            K_scale,
            V_packed,
            V_scale,
            Partial_O,
            Partial_LSE,
            L_q,
            sm_scale,
            num_splits,
            H_kv,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_ksb,
            stride_ksh,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_vsb,
            stride_vsh,
            stride_ob,
            stride_oh,
            stride_os,
            stride_lb,
            stride_lh,
            G: tl.constexpr,
            M_PAD: tl.constexpr,
            HEAD_DIM: tl.constexpr,
            BYTES_PER_PLANE: tl.constexpr,
            BLOCK_N: tl.constexpr,
            USE_FP16_DOT: tl.constexpr,
        ):
            bh_kv = tl.program_id(0).to(tl.int64)
            split_id_i32 = tl.program_id(1)
            split_id = split_id_i32.to(tl.int64)
            b = bh_kv // H_kv
            h_kv = bh_kv % H_kv

            offs_m = tl.arange(0, M_PAD)
            mask_m = offs_m < G
            offs_m64 = offs_m.to(tl.int64)
            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)
            offs_b = tl.arange(0, BYTES_PER_PLANE)
            offs_b0_64 = offs_b.to(tl.int64)
            offs_b1_64 = (offs_b + BYTES_PER_PLANE).to(tl.int64)
            offs_b2_64 = (offs_b + 2 * BYTES_PER_PLANE).to(tl.int64)
            shifts = tl.arange(0, 8)[None, None, :]

            tokens_per_split = tl.cdiv(L_q, num_splits)
            start_n = split_id_i32 * tokens_per_split
            end_n = tl.minimum(start_n + tokens_per_split, L_q)

            g_i64 = tl.full([], G, tl.int64)
            o_base = Partial_O + b * stride_ob + (h_kv * g_i64) * stride_oh + split_id * stride_os
            l_base = Partial_LSE + b * stride_lb + (h_kv * g_i64) * stride_lh + split_id

            if start_n >= end_n:
                zeros = tl.zeros([M_PAD, HEAD_DIM], dtype=tl.float32)
                tl.store(
                    o_base + offs_m64[:, None] * stride_oh + offs_d64[None, :],
                    zeros,
                    mask=mask_m[:, None],
                )
                tl.store(
                    l_base + offs_m64 * stride_lh,
                    tl.full([M_PAD], -float("inf"), dtype=tl.float32),
                    mask=mask_m,
                )
                return

            q_base = Q + b * stride_qb + (h_kv * g_i64) * stride_qh
            q_mat_f32 = tl.load(
                q_base + offs_m64[:, None] * stride_qh + offs_d64[None, :],
                mask=mask_m[:, None],
                other=0.0,
            ).to(tl.float32)

            if USE_FP16_DOT:
                q_mat = q_mat_f32.to(tl.float16)
            else:
                q_mat = q_mat_f32.to(tl.bfloat16)
            q_zp_bias = 3.5 * tl.sum(q_mat.to(tl.float32), axis=1)

            kp_base = K_packed + b * stride_kb + h_kv * stride_kh
            ks_base = K_scale + b * stride_ksb + h_kv * stride_ksh
            vp_base = V_packed + b * stride_vb + h_kv * stride_vh
            vs_base = V_scale + b * stride_vsb + h_kv * stride_vsh

            m_i = tl.full([M_PAD], -float("inf"), dtype=tl.float32)
            l_i = tl.zeros([M_PAD], dtype=tl.float32)
            acc = tl.zeros([M_PAD, HEAD_DIM], dtype=tl.float32)
            z_i = tl.zeros([M_PAD], dtype=tl.float32)

            for cur_n in range(start_n, end_n, BLOCK_N):
                offs_n = cur_n + tl.arange(0, BLOCK_N)
                mask_n = offs_n < end_n
                offs_n64 = offs_n.to(tl.int64)

                k_row_ptr = kp_base + offs_n64[:, None] * stride_kn
                kp0 = tl.load(k_row_ptr + offs_b0_64[None, :], mask=mask_n[:, None], other=0)
                kp1 = tl.load(k_row_ptr + offs_b1_64[None, :], mask=mask_n[:, None], other=0)
                kp2 = tl.load(k_row_ptr + offs_b2_64[None, :], mask=mask_n[:, None], other=0)
                sk = tl.load(ks_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)

                k_int = (
                    ((kp0[:, :, None] >> shifts) & 1)
                    | (((kp1[:, :, None] >> shifts) & 1) << 1)
                    | (((kp2[:, :, None] >> shifts) & 1) << 2)
                )
                if USE_FP16_DOT:
                    k_q = tl.reshape(k_int, (BLOCK_N, HEAD_DIM)).to(tl.float16)
                else:
                    k_q = tl.reshape(k_int, (BLOCK_N, HEAD_DIM)).to(tl.bfloat16)

                dot_qk = tl.dot(q_mat, tl.trans(k_q), out_dtype=tl.float32)
                scores = (dot_qk - q_zp_bias[:, None]) * (sm_scale * sk[None, :])
                scores = tl.where(mask_n[None, :], scores, -float("inf"))

                m_blk = tl.max(scores, axis=1)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(
                    tl.where(
                        mask_n[None, :] & has_valid[:, None],
                        scores - m_new[:, None],
                        -float("inf"),
                    )
                )
                l_i = l_i * alpha + tl.sum(p, axis=1)

                v_row_ptr = vp_base + offs_n64[:, None] * stride_vn
                vp0 = tl.load(v_row_ptr + offs_b0_64[None, :], mask=mask_n[:, None], other=0)
                vp1 = tl.load(v_row_ptr + offs_b1_64[None, :], mask=mask_n[:, None], other=0)
                vp2 = tl.load(v_row_ptr + offs_b2_64[None, :], mask=mask_n[:, None], other=0)
                sv = tl.load(vs_base + offs_n64, mask=mask_n, other=0.0).to(tl.float32)
                pw = p * sv[None, :]

                v_int = (
                    ((vp0[:, :, None] >> shifts) & 1)
                    | (((vp1[:, :, None] >> shifts) & 1) << 1)
                    | (((vp2[:, :, None] >> shifts) & 1) << 2)
                )
                if USE_FP16_DOT:
                    pw_dot = pw.to(tl.float16)
                    v_q = tl.reshape(v_int, (BLOCK_N, HEAD_DIM)).to(tl.float16)
                else:
                    pw_dot = pw.to(tl.bfloat16)
                    v_q = tl.reshape(v_int, (BLOCK_N, HEAD_DIM)).to(tl.bfloat16)

                acc = acc * alpha[:, None] + tl.dot(pw_dot, v_q, out_dtype=tl.float32)
                z_i = z_i * alpha + tl.sum(pw_dot.to(tl.float32), axis=1)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = (acc - 3.5 * z_i[:, None]) * inv_l[:, None]
            lse = tl.where(
                l_i > 0.0, m_i + tl.log(tl.where(l_i > 0.0, l_i, 1.0)), -float("inf")
            )

            tl.store(
                o_base + offs_m64[:, None] * stride_oh + offs_d64[None, :],
                out,
                mask=mask_m[:, None],
            )
            tl.store(l_base + offs_m64 * stride_lh, lse, mask=mask_m)

        @triton.jit
        def _splitk_reduce_kernel(
            Partial_O,
            Partial_LSE,
            Out_O,
            Out_LSE,
            num_splits,
            H_q,
            stride_pob,
            stride_poh,
            stride_pos,
            stride_plb,
            stride_plh,
            stride_oob,
            stride_ooh,
            stride_olb,
            HEAD_DIM: tl.constexpr,
            MAX_SPLITS_PAD: tl.constexpr,
        ):
            bh = tl.program_id(0).to(tl.int64)
            b = bh // H_q
            h = bh % H_q

            offs_s = tl.arange(0, MAX_SPLITS_PAD)
            mask_s = offs_s < num_splits
            offs_s64 = offs_s.to(tl.int64)
            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)

            lse_s = tl.load(
                Partial_LSE + b * stride_plb + h * stride_plh + offs_s64,
                mask=mask_s,
                other=-float("inf"),
            ).to(tl.float32)
            m = tl.max(lse_s, axis=0)
            has_valid = m > -float("inf")
            w = tl.exp(tl.where(mask_s & has_valid, lse_s - m, -float("inf")))
            denom = tl.sum(w, axis=0)

            po = tl.load(
                Partial_O
                + b * stride_pob
                + h * stride_poh
                + offs_s64[:, None] * stride_pos
                + offs_d64[None, :],
                mask=mask_s[:, None],
                other=0.0,
            ).to(tl.float32)

            inv_denom = tl.where(denom > 0.0, 1.0 / denom, 0.0)
            o_merged = tl.sum(w[:, None] * po, axis=0) * inv_denom
            lse_merged = tl.where(
                denom > 0.0, m + tl.log(tl.where(denom > 0.0, denom, 1.0)), -float("inf")
            )

            tl.store(Out_O + b * stride_oob + h * stride_ooh + offs_d64, o_merged)
            tl.store(Out_LSE + b * stride_olb + h, lse_merged)

        @triton.jit
        def _sr_attn_merge_kernel(
            Q_raw,
            Exact_K,
            Exact_V,
            O_quant,
            LSE_quant,
            Out,
            exact_len,
            sm_scale,
            H_q,
            G,
            stride_qb,
            stride_qh,
            stride_kb,
            stride_kh,
            stride_kn,
            stride_vb,
            stride_vh,
            stride_vn,
            stride_oqb,
            stride_oqh,
            stride_lqb,
            stride_outb,
            stride_outh,
            HEAD_DIM: tl.constexpr,
            BLOCK_SR: tl.constexpr,
        ):
            bh = tl.program_id(0).to(tl.int64)
            b = bh // H_q
            h_q = bh % H_q
            h_kv = h_q // G

            offs_d64 = tl.arange(0, HEAD_DIM).to(tl.int64)
            q = tl.load(Q_raw + b * stride_qb + h_q * stride_qh + offs_d64).to(tl.float32)

            lse_q = tl.load(LSE_quant + b * stride_lqb + h_q).to(tl.float32)
            has_q = lse_q > -float("inf")
            o_q = tl.load(O_quant + b * stride_oqb + h_q * stride_oqh + offs_d64).to(tl.float32)

            m_i = lse_q
            l_i = tl.where(has_q, 1.0, 0.0)
            acc = tl.where(has_q, o_q, 0.0)

            kb_base = Exact_K + b * stride_kb + h_kv * stride_kh
            vb_base = Exact_V + b * stride_vb + h_kv * stride_vh

            for cur_n in range(0, exact_len, BLOCK_SR):
                offs_n = cur_n + tl.arange(0, BLOCK_SR)
                mask_n = offs_n < exact_len
                offs_n64 = offs_n.to(tl.int64)
                k = tl.load(
                    kb_base + offs_n64[:, None] * stride_kn + offs_d64[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)
                scores = tl.sum(k * q[None, :], axis=1) * sm_scale
                scores = tl.where(mask_n, scores, -float("inf"))

                m_blk = tl.max(scores, axis=0)
                m_new = tl.maximum(m_i, m_blk)
                has_valid = m_new > -float("inf")
                alpha = tl.exp(tl.where(has_valid, m_i - m_new, -float("inf")))
                p = tl.exp(tl.where(mask_n & has_valid, scores - m_new, -float("inf")))
                l_i = l_i * alpha + tl.sum(p, axis=0)

                v = tl.load(
                    vb_base + offs_n64[:, None] * stride_vn + offs_d64[None, :],
                    mask=mask_n[:, None],
                    other=0.0,
                ).to(tl.float32)
                acc = acc * alpha + tl.sum(p[:, None] * v, axis=0)
                m_i = m_new

            inv_l = tl.where(l_i > 0.0, 1.0 / l_i, 0.0)
            out = (acc * inv_l).to(Out.dtype.element_ty)
            tl.store(Out + b * stride_outb + h_q * stride_outh + offs_d64, out)

        _TRITON_KERNELS = {
            "int4": _splitk_decode_int4_kernel,
            "int3": _splitk_decode_int3_kernel,
            "reduce": _splitk_reduce_kernel,
            "merge": _sr_attn_merge_kernel,
        }
        return _TRITON_KERNELS


# =============================================================================
# Shared Workspace & Lightweight Fused-Decode Handle
# =============================================================================


@dataclass(frozen=True)
class _QuantizedLayerView:
    """Handle returned by compressed cache layers during fused single-token decode."""

    layer: Any


class _SharedDecodeWorkspace:
    """Per-(device, head_dim) reusable Split-K workspace (zero per-step allocations)."""

    def __init__(self) -> None:
        self._by_device: dict[tuple[str, int], tuple[Any, Any, Any, Any]] = {}

    def get(
        self, batch: int, h_q: int, num_splits: int, head_dim: int, device: Any
    ) -> tuple[Any, Any, Any, Any]:
        import torch

        key = (str(device), int(head_dim))
        entry = self._by_device.get(key)
        need_alloc = (
            entry is None
            or entry[0].shape[0] < batch
            or entry[0].shape[1] < h_q
            or entry[0].shape[2] < num_splits
        )
        if need_alloc:
            old_b = entry[0].shape[0] if entry is not None else 0
            old_hq = entry[0].shape[1] if entry is not None else 0
            old_splits = entry[0].shape[2] if entry is not None else 0
            alloc_b = max(old_b, batch)
            alloc_hq = max(old_hq, h_q)
            max_splits = max(64, old_splits, num_splits)
            partial_o = torch.empty(
                (alloc_b, alloc_hq, max_splits, head_dim), dtype=torch.float32, device=device
            )
            partial_lse = torch.empty(
                (alloc_b, alloc_hq, max_splits), dtype=torch.float32, device=device
            )
            o_quant = torch.empty((alloc_b, alloc_hq, head_dim), dtype=torch.float32, device=device)
            lse_quant = torch.empty((alloc_b, alloc_hq), dtype=torch.float32, device=device)
            entry = (partial_o, partial_lse, o_quant, lse_quant)
            self._by_device[key] = entry
        partial_o, partial_lse, o_quant, lse_quant = entry
        return (
            partial_o[:batch, :h_q, :num_splits, :],
            partial_lse[:batch, :h_q, :num_splits],
            o_quant[:batch, :h_q, :],
            lse_quant[:batch, :h_q],
        )


# =============================================================================
# Fused Decode, Exact Eager Fallback, and Model-Agnostic Attention Handler
# =============================================================================


def _fused_quantized_decode_attention(
    query_states: Any,
    layer: Any,
    scaling: float,
) -> Any | None:
    """Run fused Triton Split-K decode + exact sink/recent merge, or return None to fall back."""
    import torch

    kernels = _get_triton_kernels()
    if kernels is None:
        return None

    b, h_q, q_len, d = query_states.shape
    if q_len != 1 or layer.num_kv_heads <= 0 or h_q % layer.num_kv_heads != 0:
        return None
    h_kv = layer.num_kv_heads
    g = h_q // h_kv
    m_pad = max(16, _next_power_of_two(g))
    if m_pad * d > 16384:
        return None

    with torch.cuda.device(query_states.device):
        q_raw = query_states[:, :, 0, :].contiguous()  # [B, H_q, D]
        use_fp16_dot = _use_fp16_dot(query_states.device)
        l_q = layer.quant_len

        if l_q > 0:
            q_bias: Any = None
            s_v_exp: Any = None
            mu_v_exp: Any = None
            if layer.use_whiten:
                mu_k_exp, s_k_exp, mu_v_exp, s_v_exp = layer.get_expanded_whiten(g)
                q_f32 = q_raw.float()
                q_bias = (q_f32 * mu_k_exp).sum(dim=-1) * scaling
                q_scaled = q_f32 * s_k_exp
                q_for_quant = (
                    torch.matmul(q_scaled, layer.r_mat) if layer.effective_rht else q_scaled
                )
            elif layer.effective_rht:
                q_for_quant = torch.matmul(q_raw.float(), layer.r_mat)
            else:
                q_for_quant = q_raw

            q_for_quant = q_for_quant.contiguous()
            if use_fp16_dot:
                q_max = float(q_for_quant.abs().max().item())
                if not (q_max <= _FP16_DOT_Q_MAX_ABS):
                    return None

            target_splits = max(1, min(64, 256 // max(1, b * h_kv)))
            num_splits = max(1, min(target_splits, (l_q + 255) // 256))
            partial_o, partial_lse, o_quant, lse_quant = layer.workspace.get(
                b, h_q, num_splits, d, query_states.device
            )

            grid = (b * h_kv, num_splits)
            block_n = 64 if d <= 128 else (32 if d == 256 else 16)
            n_stages = 2 if d <= 128 else 1

            if layer.bits == 4:
                kernels["int4"][grid](
                    q_for_quant,
                    layer.k_packed,
                    layer.k_scale,
                    layer.v_packed,
                    layer.v_scale,
                    partial_o,
                    partial_lse,
                    l_q,
                    scaling,
                    num_splits,
                    h_kv,
                    q_for_quant.stride(0),
                    q_for_quant.stride(1),
                    layer.k_packed.stride(0),
                    layer.k_packed.stride(1),
                    layer.k_packed.stride(2),
                    layer.k_scale.stride(0),
                    layer.k_scale.stride(1),
                    layer.v_packed.stride(0),
                    layer.v_packed.stride(1),
                    layer.v_packed.stride(2),
                    layer.v_scale.stride(0),
                    layer.v_scale.stride(1),
                    partial_o.stride(0),
                    partial_o.stride(1),
                    partial_o.stride(2),
                    partial_lse.stride(0),
                    partial_lse.stride(1),
                    G=g,
                    M_PAD=m_pad,
                    HALF_DIM=d // 2,
                    BLOCK_N=block_n,
                    USE_FP16_DOT=use_fp16_dot,
                    num_warps=4,
                    num_stages=n_stages,
                )
            else:
                kernels["int3"][grid](
                    q_for_quant,
                    layer.k_packed,
                    layer.k_scale,
                    layer.v_packed,
                    layer.v_scale,
                    partial_o,
                    partial_lse,
                    l_q,
                    scaling,
                    num_splits,
                    h_kv,
                    q_for_quant.stride(0),
                    q_for_quant.stride(1),
                    layer.k_packed.stride(0),
                    layer.k_packed.stride(1),
                    layer.k_packed.stride(2),
                    layer.k_scale.stride(0),
                    layer.k_scale.stride(1),
                    layer.v_packed.stride(0),
                    layer.v_packed.stride(1),
                    layer.v_packed.stride(2),
                    layer.v_scale.stride(0),
                    layer.v_scale.stride(1),
                    partial_o.stride(0),
                    partial_o.stride(1),
                    partial_o.stride(2),
                    partial_lse.stride(0),
                    partial_lse.stride(1),
                    G=g,
                    M_PAD=m_pad,
                    HEAD_DIM=d,
                    BYTES_PER_PLANE=d // 8,
                    BLOCK_N=block_n,
                    USE_FP16_DOT=use_fp16_dot,
                    num_warps=4,
                    num_stages=n_stages,
                )

            max_splits_pad = _next_power_of_two(num_splits)
            kernels["reduce"][(b * h_q,)](
                partial_o,
                partial_lse,
                o_quant,
                lse_quant,
                num_splits,
                h_q,
                partial_o.stride(0),
                partial_o.stride(1),
                partial_o.stride(2),
                partial_lse.stride(0),
                partial_lse.stride(1),
                o_quant.stride(0),
                o_quant.stride(1),
                lse_quant.stride(0),
                HEAD_DIM=d,
                MAX_SPLITS_PAD=max_splits_pad,
                num_warps=4,
            )

            o_quant_unrot = torch.matmul(o_quant, layer.r_mat_t) if layer.effective_rht else o_quant

            if layer.use_whiten:
                lse_quant = torch.where(torch.isfinite(lse_quant), lse_quant + q_bias, lse_quant)
                o_quant_unrot = o_quant_unrot * s_v_exp + mu_v_exp
            o_quant_unrot = o_quant_unrot.contiguous()
            lse_quant = lse_quant.contiguous()
        else:
            _, _, o_quant_unrot, lse_quant = layer.workspace.get(b, h_q, 1, d, query_states.device)
            o_quant_unrot.zero_()
            lse_quant.fill_(-float("inf"))

        out_dtype = query_states.dtype
        layer_dt = getattr(layer, "dtype", None)
        if (
            layer_dt is not None
            and query_states.is_floating_point()
            and layer_dt.is_floating_point
            and layer_dt.itemsize < query_states.dtype.itemsize
        ):
            out_dtype = layer_dt
        out = torch.empty((b, 1, h_q, d), dtype=out_dtype, device=query_states.device)
        kernels["merge"][(b * h_q,)](
            q_raw,
            layer.exact_k,
            layer.exact_v,
            o_quant_unrot,
            lse_quant,
            out,
            layer.exact_len,
            scaling,
            h_q,
            g,
            q_raw.stride(0),
            q_raw.stride(1),
            layer.exact_k.stride(0),
            layer.exact_k.stride(1),
            layer.exact_k.stride(2),
            layer.exact_v.stride(0),
            layer.exact_v.stride(1),
            layer.exact_v.stride(2),
            o_quant_unrot.stride(0),
            o_quant_unrot.stride(1),
            lse_quant.stride(0),
            out.stride(0),
            out.stride(2),
            HEAD_DIM=d,
            BLOCK_SR=32 if d >= 512 else 64,
            num_warps=4,
        )
        return out


def _softcap_value(module: Any, kwargs: dict[str, Any]) -> float | None:
    """Return active positive logit softcap value, treating None / 0.0 as disabled."""
    for candidate in (
        kwargs.get("softcap"),
        getattr(module, "softcap", None),
        getattr(module, "attn_logit_softcapping", None),
    ):
        if (
            isinstance(candidate, (int, float))
            and not isinstance(candidate, bool)
            and float(candidate) > 0.0
        ):
            return float(candidate)
    return None


def _wants_output_attentions(module: Any, kwargs: dict[str, Any]) -> bool:
    if kwargs.get("output_attentions", False):
        return True
    if bool(getattr(getattr(module, "config", None), "output_attentions", False)):
        return True
    if "transformers" not in sys.modules:
        return False
    try:
        from transformers.utils.output_capturing import _active_collector
    except Exception:  # noqa: BLE001
        return False
    collected = _active_collector.get()
    return isinstance(collected, dict) and any("attentions" in k for k in collected)


def _needs_eager_fallback(module: Any, kwargs: dict[str, Any]) -> bool:
    """Return True when attention modifiers require exact eager math rather than plain SDPA."""
    if _wants_output_attentions(module, kwargs):
        return True
    if kwargs.get("s_aux") is not None:
        return True
    if _softcap_value(module, kwargs) is not None:
        return True
    return kwargs.get("position_bias") is not None


def _has_unsupported_attention_modifier(module: Any, layer: Any, kwargs: dict[str, Any]) -> bool:
    """Return True when a layer uses attention modifiers that our Triton kernel does not fuse."""
    if _needs_eager_fallback(module, kwargs):
        return True
    sw = kwargs.get("sliding_window")
    if sw is None:
        sw = getattr(module, "sliding_window", None)
    return isinstance(sw, int) and sw > 0 and layer.total_seen > sw


def _common_attention_dtype(query: Any, value: Any) -> Any:
    """Select the narrower floating dtype between ``query`` and ``value`` (defaulting to ``value.dtype``)."""
    common_dtype = value.dtype
    if (
        query.is_floating_point()
        and value.is_floating_point()
        and query.element_size() < value.element_size()
    ):
        common_dtype = query.dtype
    return common_dtype


def _eager_attention_fallback(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    *,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Exact FP32 eager attention supporting softcap, position_bias, s_aux, and output_attentions."""
    import torch
    import torch.nn.functional as F

    if key.device != query.device:
        key = key.to(query.device)
    if value.device != query.device:
        value = value.to(query.device)

    b, h_q, q_len, d = query.shape
    h_kv = int(key.shape[1])
    kv_len = int(key.shape[2])
    if h_kv > 0 and h_q != h_kv and h_q % h_kv == 0:
        n_rep = h_q // h_kv
        key_states = (
            key[:, :, None, :, :]
            .expand(b, h_kv, n_rep, kv_len, key.shape[3])
            .reshape(b, h_q, kv_len, key.shape[3])
        )
        value_states = (
            value[:, :, None, :, :]
            .expand(b, h_kv, n_rep, value.shape[2], value.shape[3])
            .reshape(b, h_q, value.shape[2], value.shape[3])
        )
    else:
        key_states = key
        value_states = value

    scale = float(scaling) if scaling is not None else (d ** -0.5)
    attn_weights = torch.matmul(query.float(), key_states.float().transpose(-2, -1)) * scale

    softcap = _softcap_value(module, kwargs)
    if softcap is not None:
        attn_weights = torch.tanh(attn_weights / softcap) * softcap

    position_bias = kwargs.get("position_bias")
    if position_bias is not None:
        pb = position_bias.to(device=attn_weights.device, dtype=torch.float32)
        if pb.shape[-1] > kv_len:
            pb = pb[..., :kv_len]
        attn_weights = attn_weights + pb

    eff_causal = is_causal if is_causal is not None else getattr(module, "is_causal", True)
    if attention_mask is not None:
        mask = attention_mask.to(device=attn_weights.device)
        if mask.shape[-1] > kv_len:
            mask = mask[..., :kv_len]
        if mask.dtype == torch.bool:
            attn_weights = attn_weights.masked_fill(~mask, -float("inf"))
        else:
            attn_weights = attn_weights + mask.float()
    elif eff_causal and q_len > 1:
        offset = max(0, kv_len - q_len)
        q_pos = torch.arange(q_len, device=attn_weights.device)[:, None] + offset
        k_pos = torch.arange(kv_len, device=attn_weights.device)[None, :]
        causal_mask = k_pos <= q_pos
        attn_weights = attn_weights.masked_fill(
            ~causal_mask.view(1, 1, q_len, kv_len), -float("inf")
        )

    s_aux = kwargs.get("s_aux")
    if s_aux is not None:
        sinks = s_aux.to(device=attn_weights.device, dtype=torch.float32)
        if sinks.ndim == 1:
            sinks = sinks.reshape(1, -1, 1, 1).expand(b, -1, q_len, 1)
        elif sinks.ndim == 2:
            sinks = sinks.reshape(1, -1, 1, sinks.shape[-1]).expand(b, -1, q_len, -1)
        combined = torch.cat([attn_weights, sinks], dim=-1)
        combined = combined - combined.max(dim=-1, keepdim=True).values
        probs = F.softmax(combined, dim=-1, dtype=torch.float32)[..., :kv_len]
    else:
        probs = torch.nan_to_num(F.softmax(attn_weights, dim=-1, dtype=torch.float32), nan=0.0)

    if dropout > 0.0 and getattr(module, "training", False):
        probs = F.dropout(probs, p=dropout, training=True)

    out_dtype = _common_attention_dtype(query, value_states)
    attn_output = torch.matmul(probs, value_states.float()).to(out_dtype)
    attn_output = attn_output.transpose(1, 2).contiguous()
    want_weights = _wants_output_attentions(module, kwargs)
    return attn_output, (probs.to(out_dtype) if want_weights else None)


def _compressed_kv_attention_forward(
    module: Any,
    query: Any,
    key: Any,
    value: Any,
    attention_mask: Any,
    dropout: float = 0.0,
    scaling: float | None = None,
    is_causal: bool | None = None,
    **kwargs: Any,
) -> tuple[Any, Any]:
    """Registered ``ALL_ATTENTION_FUNCTIONS`` handler for fused compressed KV decode."""
    from transformers.integrations.sdpa_attention import sdpa_attention_forward

    if isinstance(key, _QuantizedLayerView):
        layer = key.layer
        can_fuse = (
            query.device.type == "cuda"
            and layer.device == query.device
            and query.ndim == 4
            and query.shape[2] == 1
            and query.shape[0] == layer.batch_size
            and query.shape[-1] == layer.head_dim
            and attention_mask is None
            and dropout == 0.0
            and layer.num_kv_heads > 0
            and query.shape[1] % layer.num_kv_heads == 0
            and layer.can_use_fused_triton()
            and not _has_unsupported_attention_modifier(module, layer, kwargs)
        )
        if can_fuse:
            scale = scaling if scaling is not None else (query.shape[-1] ** -0.5)
            out = _fused_quantized_decode_attention(query, layer, float(scale))
            if out is not None:
                if layer.stats_counter is not None:
                    layer.stats_counter["fused_decode_calls"] += 1
                return out, None

        k_full, v_full = layer.dequantize_full_kv()
        if k_full.device != query.device:
            k_full = k_full.to(query.device)
        if v_full.device != query.device:
            v_full = v_full.to(query.device)
        if layer.stats_counter is not None:
            layer.stats_counter["deq_sdpa_calls"] += 1
        key, value = k_full, v_full

    if _needs_eager_fallback(module, kwargs):
        return _eager_attention_fallback(
            module,
            query,
            key,
            value,
            attention_mask,
            dropout=dropout,
            scaling=scaling,
            is_causal=is_causal,
            **kwargs,
        )

    if query.dtype != value.dtype or key.dtype != value.dtype:
        common_dtype = _common_attention_dtype(query, value)
        if query.dtype != common_dtype:
            query = query.to(common_dtype)
        if key.dtype != common_dtype:
            key = key.to(common_dtype)
        if value.dtype != common_dtype:
            value = value.to(common_dtype)

    return sdpa_attention_forward(
        module,
        query,
        key,
        value,
        attention_mask,
        dropout=dropout,
        scaling=scaling,
        is_causal=is_causal,
        **kwargs,
    )


def register_compressed_kv_attention() -> str:
    """Idempotently register the compressed KV attention backend with ``transformers``."""
    global _ATTENTION_REGISTERED
    if _ATTENTION_REGISTERED:
        return ATTN_IMPL_NAME
    with _ATTN_LOCK:
        if _ATTENTION_REGISTERED:
            return ATTN_IMPL_NAME
        from transformers.masking_utils import ALL_MASK_ATTENTION_FUNCTIONS, sdpa_mask
        from transformers.modeling_utils import ALL_ATTENTION_FUNCTIONS

        ALL_ATTENTION_FUNCTIONS.register(ATTN_IMPL_NAME, _compressed_kv_attention_forward)
        ALL_MASK_ATTENTION_FUNCTIONS.register(ATTN_IMPL_NAME, sdpa_mask)
        _ATTENTION_REGISTERED = True
    return ATTN_IMPL_NAME


# =============================================================================
# AST-Verified Opaque-Handle Eligibility & Model/PEFT/VLM Introspection
# =============================================================================


def _node_mentions_any(node: ast.AST, names: set[str]) -> bool:
    return any(isinstance(child, ast.Name) and child.id in names for child in ast.walk(node))


def _is_kv_update_assign(stmt: ast.stmt) -> tuple[str, str] | None:
    """Match ``k_var, v_var = <...>.update(...)`` and return ``(k_var, v_var)``."""
    if not isinstance(stmt, ast.Assign) or len(stmt.targets) != 1:
        return None
    target = stmt.targets[0]
    if not isinstance(target, (ast.Tuple, ast.List)) or len(target.elts) != 2:
        return None
    k_elt, v_elt = target.elts
    if not (isinstance(k_elt, ast.Name) and isinstance(v_elt, ast.Name)):
        return None
    val = stmt.value
    if (
        isinstance(val, ast.Call)
        and isinstance(val.func, ast.Attribute)
        and val.func.attr == "update"
    ):
        return k_elt.id, v_elt.id
    return None


def _count_update_calls(node: ast.AST) -> int:
    return sum(
        1
        for child in ast.walk(node)
        if isinstance(child, ast.Call)
        and isinstance(child.func, ast.Attribute)
        and child.func.attr == "update"
    )


def _extract_iface_bindings(stmt: ast.stmt, kv_names: set[str]) -> set[str]:
    """Return variable names bound from ``ALL_ATTENTION_FUNCTIONS`` without touching KV vars."""
    if _node_mentions_any(stmt, kv_names):
        return set()
    bound: set[str] = set()
    if isinstance(stmt, ast.Assign) and _node_mentions_any(stmt.value, {"ALL_ATTENTION_FUNCTIONS"}):
        for tgt in stmt.targets:
            if isinstance(tgt, ast.Name):
                bound.add(tgt.id)
    elif (
        isinstance(stmt, ast.AnnAssign)
        and stmt.value is not None
        and isinstance(stmt.target, ast.Name)
        and _node_mentions_any(stmt.value, {"ALL_ATTENTION_FUNCTIONS"})
    ):
        bound.add(stmt.target.id)
    elif isinstance(stmt, ast.If) and _node_mentions_any(stmt, {"ALL_ATTENTION_FUNCTIONS"}):
        for sub in (*stmt.body, *stmt.orelse):
            bound.update(_extract_iface_bindings(sub, kv_names))
    return bound


def _is_clean_opaque_attn_call(
    stmt: ast.stmt,
    iface_vars: set[str],
    k_var: str,
    v_var: str,
) -> bool:
    """Return True if ``stmt`` calls the attention interface passing bare ``k_var`` & ``v_var``."""
    call: ast.Call | None = None
    if isinstance(stmt, ast.Assign) and isinstance(stmt.value, ast.Call):
        if any(_node_mentions_any(t, {k_var, v_var}) for t in stmt.targets):
            return False
        call = stmt.value
    elif isinstance(stmt, ast.AnnAssign) and isinstance(stmt.value, ast.Call):
        if _node_mentions_any(stmt.target, {k_var, v_var}):
            return False
        call = stmt.value
    elif isinstance(stmt, ast.Expr) and isinstance(stmt.value, ast.Call):
        call = stmt.value
    if call is None:
        return False

    is_iface_call = (isinstance(call.func, ast.Name) and call.func.id in iface_vars) or (
        _node_mentions_any(call.func, {"ALL_ATTENTION_FUNCTIONS"})
    )
    if not is_iface_call or _node_mentions_any(call.func, {k_var, v_var}):
        return False

    k_ok = False
    v_ok = False
    for idx, arg in enumerate(call.args):
        if idx == 2 and isinstance(arg, ast.Name) and arg.id == k_var:
            k_ok = True
        elif idx == 3 and isinstance(arg, ast.Name) and arg.id == v_var:
            v_ok = True
        elif _node_mentions_any(arg, {k_var, v_var}):
            return False
    for kw in call.keywords:
        if kw.arg == "key" and isinstance(kw.value, ast.Name) and kw.value.id == k_var:
            k_ok = True
        elif kw.arg == "value" and isinstance(kw.value, ast.Name) and kw.value.id == v_var:
            v_ok = True
        elif _node_mentions_any(kw.value, {k_var, v_var}):
            return False
    return k_ok and v_ok


def _forward_source_forwards_opaque_kv(source: str) -> bool:
    """AST-verify that a ``forward`` method passes ``past_key_values.update`` directly to attention.

    Verifies that ``k_var, v_var = <...>.update(...)`` is unpacked once and forwarded directly
    into ``ALL_ATTENTION_FUNCTIONS`` / ``attention_interface(...)`` with zero attribute access,
    method calls, subscripting, or rebinding on ``k_var`` or ``v_var`` before or after the call.
    """
    try:
        tree = ast.parse(textwrap.dedent(source))
    except SyntaxError:
        return False
    func_def = next(
        (node for node in tree.body if isinstance(node, (ast.FunctionDef, ast.AsyncFunctionDef))),
        None,
    )
    if func_def is None or _count_update_calls(func_def) != 1:
        return False

    upd_idx: int | None = None
    k_var = ""
    v_var = ""
    for idx, stmt in enumerate(func_def.body):
        direct = _is_kv_update_assign(stmt)
        if direct is not None:
            upd_idx = idx
            k_var, v_var = direct
            break
        if isinstance(stmt, ast.If) and _count_update_calls(stmt) == 1:
            inner_idx: int | None = None
            for j, sub in enumerate(stmt.body):
                found = _is_kv_update_assign(sub)
                if found is not None:
                    inner_idx = j
                    k_var, v_var = found
                    break
            if inner_idx is None:
                return False
            kv_names = {k_var, v_var}
            if any(_node_mentions_any(sub, kv_names) for sub in stmt.body[inner_idx + 1 :]):
                return False
            if any(_node_mentions_any(sub, kv_names) for sub in stmt.orelse):
                return False
            upd_idx = idx
            break

    if upd_idx is None or not k_var or not v_var or k_var == v_var:
        return False

    kv_names = {k_var, v_var}
    iface_vars: set[str] = set()
    for stmt in func_def.body[:upd_idx]:
        iface_vars.update(_extract_iface_bindings(stmt, kv_names))

    attn_call_seen = False
    for stmt in func_def.body[upd_idx + 1 :]:
        if not attn_call_seen:
            new_ifaces = _extract_iface_bindings(stmt, kv_names)
            if new_ifaces:
                iface_vars.update(new_ifaces)
                continue
            if _is_clean_opaque_attn_call(stmt, iface_vars, k_var, v_var):
                attn_call_seen = True
                continue
            if _node_mentions_any(stmt, kv_names):
                return False
        elif _node_mentions_any(stmt, kv_names):
            return False
    return attn_call_seen


def _attention_class_forwards_opaque_kv(attn_cls: type) -> bool:
    """Cached AST check verifying ``attn_cls.forward`` forwards opaque KV handles safely."""
    with _AST_LOCK:
        cached = _OPAQUE_ATTN_CLASS_CACHE.get(attn_cls)
    if cached is not None:
        return cached
    forward_fn = getattr(attn_cls, "forward", None)
    if forward_fn is None:
        result = False
    else:
        try:
            src = inspect.getsource(inspect.unwrap(forward_fn))
        except (OSError, TypeError, ValueError):
            result = False
        else:
            result = _forward_source_forwards_opaque_kv(src)
    with _AST_LOCK:
        _OPAQUE_ATTN_CLASS_CACHE[attn_cls] = result
    return result


def _is_prompt_learning_peft(model: Any) -> bool:
    """Return True when ``model`` carries a prompt-learning PEFT adapter (prefix/prompt tuning)."""
    peft_cfg = getattr(model, "peft_config", None)
    if isinstance(peft_cfg, dict):
        return any(getattr(cfg, "is_prompt_learning", False) for cfg in peft_cfg.values())
    return False


def _unwrap_base_model(model: Any) -> Any:
    """Unwrap PEFT wrappers down to the underlying ``PreTrainedModel``."""
    getter = getattr(model, "get_base_model", None)
    if callable(getter):
        try:
            unwrapped = getter()
        except Exception:  # noqa: BLE001
            unwrapped = None
        if unwrapped is not None:
            return unwrapped
    # PreTrainedModel instances holding in-place adapters (load_adapter / inject_adapter_in_model)
    # define base_model_prefix on their class (never via BaseTuner.__getattr__) and must not be
    # stripped down to their inner backbone (.base_model).
    if getattr(model, "__dict__", {}).get("_hf_peft_config_loaded", False) or hasattr(
        type(model), "base_model_prefix"
    ):
        return model
    if getattr(model, "peft_config", None) is not None:
        inner = getattr(model, "model", None)
        if inner is not None and inner is not model:
            return inner
        base = getattr(model, "base_model", None)
        if base is not None:
            return getattr(base, "model", base)
    return model


def _extract_decoder_config(config: Any) -> Any:
    """Return the text decoder config for composite VLM configs, or ``config`` itself."""
    if config is None:
        return None
    getter = getattr(config, "get_text_config", None)
    if callable(getter):
        try:
            return getter(decoder=True)
        except TypeError:
            return getter()
    text_cfg = getattr(config, "text_config", None)
    return text_cfg if text_cfg is not None else config


def _require_supported_architecture(model: Any = None, config: Any = None) -> None:
    """Refuse encoder-decoder, cross-attention, and prompt-learning PEFT models loudly."""
    if model is not None and _is_prompt_learning_peft(model):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported with prompt-learning PEFT adapters "
            "(prefix or prompt tuning replaces custom Cache objects); use LoRA or full weights, "
            "or run without --kv-cache."
        )
    base_cfg = (
        config
        if config is not None
        else (getattr(_unwrap_base_model(model), "config", None) if model is not None else None)
    )
    if base_cfg is not None and getattr(base_cfg, "is_encoder_decoder", False):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported on encoder-decoder architectures "
            "(they require EncoderDecoderCache rather than a flat decoder Cache); "
            "run without --kv-cache."
        )
    text_cfg = _extract_decoder_config(base_cfg)
    if (base_cfg is not None and getattr(base_cfg, "add_cross_attention", False)) or (
        text_cfg is not None and getattr(text_cfg, "add_cross_attention", False)
    ):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported on models with cross-attention layers "
            "(add_cross_attention=True); run without --kv-cache."
        )
    if text_cfg is not None and getattr(text_cfg, "cross_attention_layers", None):
        raise ActuatorRefusal(
            "Compressed KV cache is not supported on models with cross-attention layers; "
            "run without --kv-cache."
        )


def _get_text_decoder_and_config(model: Any) -> tuple[Any, Any, bool]:
    """Return ``(text_decoder, text_cfg, is_composite)`` without touching vision towers."""
    base = _unwrap_base_model(model)
    cfg = getattr(base, "config", None)
    sub_configs = getattr(cfg, "sub_configs", None)
    is_composite = isinstance(sub_configs, dict) and "text_config" in sub_configs
    text_cfg = _extract_decoder_config(cfg)
    if not is_composite:
        return base, text_cfg, False

    text_decoder: Any = None
    get_dec = getattr(base, "get_decoder", None)
    if callable(get_dec):
        with contextlib.suppress(AttributeError, NotImplementedError):
            text_decoder = get_dec()
    if text_decoder is None:
        text_decoder = getattr(base, "language_model", None)
    if text_decoder is None:
        inner = getattr(base, "model", None)
        if inner is not None:
            text_decoder = getattr(inner, "language_model", None)
    return (text_decoder if text_decoder is not None else base), text_cfg, True


def _decoder_attention_classes_forward_opaque_kv(text_decoder: Any) -> bool:
    """Verify every KV-updating attention class in ``text_decoder`` passes AST opaque check."""
    modules_fn = getattr(text_decoder, "modules", None)
    if not callable(modules_fn):
        return False

    seen_classes: set[type] = set()
    verified_attn_classes = 0
    for sub in modules_fn():
        if not hasattr(sub, "layer_idx"):
            continue
        cls = type(sub)
        if cls in seen_classes:
            continue
        seen_classes.add(cls)

        forward_fn = getattr(cls, "forward", None)
        if forward_fn is None:
            continue
        try:
            src = inspect.getsource(inspect.unwrap(forward_fn))
        except (OSError, TypeError, ValueError):
            looks_like_attn = (
                "Attention" in cls.__name__
                or hasattr(sub, "q_proj")
                or hasattr(sub, "kv_proj")
                or hasattr(sub, "qkv_proj")
            )
            if looks_like_attn:
                return False
            continue

        # Only inspect modules that actually update a KV cache (skips DecoderLayer & SSM/conv layers)
        if ".update(" not in src:
            continue
        if not _attention_class_forwards_opaque_kv(cls):
            return False
        verified_attn_classes += 1

    return verified_attn_classes > 0


def _model_supports_compressed_kv_attention(model: Any) -> bool:
    """Return True when ``model`` can safely dispatch fused opaque handles through AttentionInterface."""
    if _is_prompt_learning_peft(model):
        return False
    base = _unwrap_base_model(model)
    base_cfg = getattr(base, "config", None)
    if base_cfg is not None and (
        getattr(base_cfg, "is_encoder_decoder", False)
        or getattr(base_cfg, "add_cross_attention", False)
    ):
        return False
    text_decoder, text_cfg, _ = _get_text_decoder_and_config(model)
    if getattr(text_decoder, "_supports_sdpa", True) is False:
        return False
    if text_cfg is not None:
        if getattr(text_cfg, "add_cross_attention", False):
            return False
        cap = getattr(text_cfg, "attn_logit_softcapping", None)
        if isinstance(cap, (int, float)) and not isinstance(cap, bool) and float(cap) > 0.0:
            return False
        num_shared = getattr(text_cfg, "num_kv_shared_layers", None)
        if isinstance(num_shared, int) and num_shared > 0:
            return False
        if getattr(text_cfg, "cross_attention_layers", None):
            return False
    return _decoder_attention_classes_forward_opaque_kv(text_decoder)


def _read_attn_impl(model: Any) -> str | None:
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)
    if is_composite:
        for cfg in (text_cfg, getattr(text_decoder, "config", None)):
            if cfg is not None:
                impl = getattr(cfg, "_attn_implementation", None)
                if isinstance(impl, str):
                    return impl
    base_cfg = getattr(_unwrap_base_model(model), "config", None)
    if base_cfg is not None:
        impl = getattr(base_cfg, "_attn_implementation", None)
        if isinstance(impl, str):
            return impl
    return None


def model_uses_compressed_kv_attention(model: Any) -> bool:
    """Return True when ``model`` safely dispatches its text decoder to ``ATTN_IMPL_NAME``."""
    if not _model_supports_compressed_kv_attention(model):
        return False
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)
    if is_composite:
        if text_cfg is not None and getattr(text_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME:
            return True
        dec_cfg = getattr(text_decoder, "config", None)
        return dec_cfg is not None and getattr(dec_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME
    if text_cfg is not None and getattr(text_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME:
        return True
    base_cfg = getattr(_unwrap_base_model(model), "config", None)
    return base_cfg is not None and getattr(base_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME


def enable_compressed_kv_attention(model: Any) -> str | None:
    """Register and activate fused compressed KV attention on ``model``'s text decoder.

    Returns the previous attention implementation name (or ``None``). Vision encoders on
    composite VLMs are never modified. Models whose attention modules do not pass AST
    opaque-handle verification (or use non-SDPA / softcap / KV-shared layers) stay on their
    native attention implementation so compressed caches still run safely via dequantization.
    Encoder-decoder, cross-attention, and prompt-learning PEFT models are refused loudly.
    """
    _require_supported_architecture(model=model)
    register_compressed_kv_attention()
    prev = _read_attn_impl(model)
    if not _model_supports_compressed_kv_attention(model):
        return prev
    if prev == ATTN_IMPL_NAME:
        return prev

    base = _unwrap_base_model(model)
    text_decoder, _, is_composite = _get_text_decoder_and_config(model)
    if is_composite:
        base_setter = getattr(base, "set_attn_implementation", None)
        if callable(base_setter):
            with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
                base_setter({"text_config": ATTN_IMPL_NAME})
        if not model_uses_compressed_kv_attention(model) and text_decoder is not base:
            dec_setter = getattr(text_decoder, "set_attn_implementation", None)
            if callable(dec_setter):
                with contextlib.suppress(ValueError, NotImplementedError, AttributeError):
                    dec_setter(ATTN_IMPL_NAME)
        return prev

    setter = getattr(base, "set_attn_implementation", None)
    if callable(setter):
        with contextlib.suppress(ValueError, NotImplementedError, AttributeError):
            setter(ATTN_IMPL_NAME)
        return prev

    cfg = getattr(base, "config", None)
    if cfg is not None and hasattr(cfg, "_attn_implementation"):
        cfg._attn_implementation = ATTN_IMPL_NAME
    return prev


def restore_attn_implementation(model: Any, prev: str | None) -> None:
    """Restore ``model``'s text-decoder attention implementation after scoped compressed KV use.

    Mirrors :func:`enable_compressed_kv_attention` for causal LMs, PEFT-wrapped models, and
    composite VLMs (restoring only ``text_config`` / ``text_decoder`` so vision encoders are
    never modified). Safely handles ``prev=None`` (restoring transformers' default via
    ``set_attn_implementation(None)`` or resetting bare configs back to ``None``) and ensures
    Actuator's ``fast_attention`` is restored before subsequent training backward passes.
    """
    if model is None or prev == ATTN_IMPL_NAME:
        return
    current = _read_attn_impl(model)
    if prev is not None and current == prev:
        return
    if prev is None and current != ATTN_IMPL_NAME:
        return

    base = _unwrap_base_model(model)
    text_decoder, text_cfg, is_composite = _get_text_decoder_and_config(model)

    def _direct_set(cfg_obj: Any, value: str | None) -> None:
        if cfg_obj is None:
            return
        if hasattr(cfg_obj, "_attn_implementation_internal"):
            cfg_obj._attn_implementation_internal = value
        elif hasattr(cfg_obj, "_attn_implementation"):
            cfg_obj._attn_implementation = value

    def _needs_fallback() -> bool:
        now = _read_attn_impl(model)
        if prev is None:
            return now == ATTN_IMPL_NAME
        return now != prev

    def _direct_restore_tree(root: Any, value: str | None) -> None:
        seen_cfgs: set[int] = set()
        for cfg_obj in (text_cfg, getattr(root, "config", None)):
            if cfg_obj is not None and id(cfg_obj) not in seen_cfgs:
                seen_cfgs.add(id(cfg_obj))
                _direct_set(cfg_obj, value)
        modules_fn = getattr(root, "modules", None)
        if callable(modules_fn):
            for sub in modules_fn():
                sub_cfg = getattr(sub, "config", None)
                if sub_cfg is None or id(sub_cfg) in seen_cfgs:
                    continue
                if getattr(sub_cfg, "_attn_implementation", None) == ATTN_IMPL_NAME:
                    seen_cfgs.add(id(sub_cfg))
                    _direct_set(sub_cfg, value)

    if is_composite:
        base_setter = getattr(base, "set_attn_implementation", None)
        if callable(base_setter):
            with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
                base_setter({"text_config": prev})
        if _needs_fallback() and text_decoder is not base:
            dec_setter = getattr(text_decoder, "set_attn_implementation", None)
            if callable(dec_setter):
                with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
                    dec_setter(prev)
        if _needs_fallback():
            _direct_restore_tree(text_decoder, prev)
        return

    setter = getattr(base, "set_attn_implementation", None)
    if callable(setter):
        with contextlib.suppress(ValueError, NotImplementedError, AttributeError, TypeError):
            setter(prev)
    if _needs_fallback():
        _direct_restore_tree(base, prev)


@contextlib.contextmanager
def scoped_compressed_kv_attention(model: Any) -> Iterator[str | None]:
    """Temporarily enable compressed KV attention on ``model`` and restore on exit."""
    prev = enable_compressed_kv_attention(model)
    try:
        yield prev
    finally:
        restore_attn_implementation(model, prev)


def partition_equal_length_groups(
    sequences: Sequence[Sequence[int]],
    *,
    max_group_size: int | None = None,
    by_identity: bool = False,
) -> list[list[int]]:
    """Partition sequence indices into zero-padding equal-length sub-batches.

    Keeping every sub-batch strictly equal-length (zero left-padding) ensures
    ``attention_mask is None`` inside compressed KV decode attention so the fused Triton
    Split-K kernel stays active without pad-token sink/whitening corruption or FP32 fallback.

    - ``by_identity=True``: group identical prompts together (e.g., GRPO single-prompt
      ``G``-completion sub-batches), capped at ``max_group_size``.
    - ``by_identity=False``: group sequences with the same token length together, capped at
      ``max_group_size``.
    """
    cap = None if max_group_size is None else max(1, int(max_group_size))
    groups: list[list[int]] = []
    open_by_key: dict[Any, int] = {}
    for idx, seq in enumerate(sequences):
        key: Any = tuple(seq) if by_identity else len(seq)
        g_idx = open_by_key.get(key)
        if g_idx is not None and (cap is None or len(groups[g_idx]) < cap):
            groups[g_idx].append(idx)
        else:
            open_by_key[key] = len(groups)
            groups.append([idx])
    return groups


def cache_generate_kwarg(model: Any = None) -> str:
    """Return the ``generate()`` keyword name for an explicit KV cache.

    Returns ``"cache"`` on ``transformers >= 5.24`` / ``6.x`` (avoiding the
    ``past_key_values`` deprecation warning and staying forward-compatible with
    ``transformers 6.0``), and ``"past_key_values"`` on earlier ``transformers 5.x``
    releases. Does not import ``transformers`` unless already loaded.
    """
    target = _unwrap_base_model(model) if model is not None else None
    if "transformers" in sys.modules:
        with contextlib.suppress(ImportError, AttributeError, TypeError, ValueError):
            from transformers.generation.utils import GenerationMixin

            if (
                target is None
                or isinstance(model, GenerationMixin)
                or isinstance(target, GenerationMixin)
            ):
                params = inspect.signature(
                    GenerationMixin.prepare_inputs_for_generation
                ).parameters
                return "cache" if "cache" in params else "past_key_values"
    if target is not None:
        for attr in ("prepare_inputs_for_generation", "generate"):
            fn = getattr(target, attr, None)
            if callable(fn):
                try:
                    params = inspect.signature(fn).parameters
                except (TypeError, ValueError):
                    continue
                if "cache" in params:
                    return "cache"
                if "past_key_values" in params:
                    return "past_key_values"
    return "past_key_values"


# =============================================================================
# Lazy transformers.cache_utils.Cache & CacheLayerMixin Implementation
# =============================================================================


def _unique_storage_bytes(tensors: list[Any]) -> int:
    seen: set[int] = set()
    total = 0
    for t in tensors:
        if t is None or not hasattr(t, "untyped_storage"):
            continue
        storage = t.untyped_storage()
        ptr = int(storage.data_ptr())
        if ptr == 0 or ptr in seen:
            continue
        seen.add(ptr)
        total += int(storage.nbytes())
    return total


def _collect_tensors(obj: Any, out: list[Any], seen_ids: set[int], depth: int = 0) -> None:
    if obj is None or depth > 3:
        return
    if hasattr(obj, "untyped_storage") and hasattr(obj, "ndim"):
        out.append(obj)
        return
    if isinstance(obj, (dict, list, tuple, collections.deque)):
        oid = id(obj)
        if oid in seen_ids:
            return
        seen_ids.add(oid)
        items = obj.values() if isinstance(obj, dict) else obj
        for item in items:
            _collect_tensors(item, out, seen_ids, depth + 1)


def _native_layer_tensors(layer: Any) -> list[Any]:
    tensors: list[Any] = []
    seen_ids: set[int] = set()
    layer_dict = getattr(layer, "__dict__", None)
    if isinstance(layer_dict, dict):
        for val in layer_dict.values():
            _collect_tensors(val, tensors, seen_ids, depth=0)
    return tensors


def _native_layer_bytes(layer: Any) -> int:
    return _unique_storage_bytes(_native_layer_tensors(layer))


def _native_layer_has_state(layer: Any) -> bool:
    if getattr(layer, "is_initialized", False) or getattr(layer, "is_indexer_initialized", False):
        return True
    for flag_attr in ("is_conv_states_initialized", "is_recurrent_states_initialized"):
        flags = getattr(layer, flag_attr, None)
        if isinstance(flags, dict) and any(flags.values()):
            return True
    return any(t.ndim >= 2 and t.numel() > 0 for t in _native_layer_tensors(layer))


def _has_active_recorded_history(layer: Any) -> bool:
    if bool(getattr(layer, "record_past", False)):
        return True
    layer_dict = getattr(layer, "__dict__", None)
    if isinstance(layer_dict, dict):
        for name, val in layer_dict.items():
            if val is None or name == "record_past":
                continue
            low = name.lower()
            if "history" in low or "recorded" in low or low.startswith("past_"):
                if isinstance(val, (dict, list, tuple, collections.deque)):
                    if any(v is not None for v in (val.values() if isinstance(val, dict) else val)):
                        return True
                elif hasattr(val, "numel"):
                    if int(val.numel()) > 0:
                        return True
                elif val:
                    return True
    return False


def _native_layer_device_and_batch(layer: Any) -> tuple[Any, int]:
    keys = getattr(layer, "keys", None)
    if keys is not None and keys.ndim >= 2 and keys.shape[0] > 0:
        return keys.device, int(keys.shape[0])
    for t in _native_layer_tensors(layer):
        if t.ndim >= 2 and t.shape[0] > 0:
            return t.device, int(t.shape[0])
    bs = getattr(layer, "batch_size", None)
    return getattr(layer, "device", None), (int(bs) if isinstance(bs, int) and bs > 0 else 0)


def _build_cache_classes() -> tuple[type, type]:
    """Lazily define and cache the ``CacheLayerMixin`` and ``Cache`` subclasses."""
    cached = _CACHE_CLASSES.get("pair")
    if cached is not None:
        return cached
    with _CACHE_CLASSES_LOCK:
        cached = _CACHE_CLASSES.get("pair")
        if cached is not None:
            return cached

        import torch
        from transformers import cache_utils
        from transformers.cache_utils import Cache, CacheLayerMixin, DynamicCache, DynamicLayer

        linear_attn_mixin = getattr(cache_utils, "LinearAttentionCacheLayerMixin", None)
        sliding_layer_cls = getattr(cache_utils, "DynamicSlidingWindowLayer", None)

        def _reset_native_layer(layer: Any) -> None:
            if hasattr(layer, "reset"):
                layer.reset()
            # DynamicLayer.reset() only zeroes tensors in-place, leaving old seq_len intact.
            if isinstance(layer, DynamicLayer) and getattr(layer, "is_initialized", False):
                layer.keys = torch.tensor([], dtype=layer.dtype, device=layer.device)
                layer.values = torch.tensor([], dtype=layer.dtype, device=layer.device)
                if (
                    getattr(layer, "is_indexer_initialized", False)
                    and getattr(layer, "indexer_keys", None) is not None
                ):
                    layer.indexer_keys = torch.tensor(
                        [], dtype=layer.indexer_dtype, device=layer.indexer_device
                    )

        def _native_layer_ready_for_crop0(layer: Any) -> bool:
            if linear_attn_mixin is not None and isinstance(layer, linear_attn_mixin):
                n_states = int(getattr(layer, "number_of_states", 0))
                conv = getattr(layer, "conv_states", None)
                ksizes = getattr(layer, "conv_kernel_size", None)
                if (
                    n_states <= 0
                    or not isinstance(conv, dict)
                    or not isinstance(ksizes, dict)
                    or not all(
                        conv.get(i) is not None and ksizes.get(i) is not None
                        for i in range(n_states)
                    )
                ):
                    return False
                if isinstance(layer, DynamicLayer):
                    return int(layer.get_seq_length()) > 0
                return True
            if isinstance(layer, DynamicLayer):
                return int(layer.get_seq_length()) > 0
            return _native_layer_has_state(layer)

        _LAYER_TENSOR_ATTRS = (
            "raw_k",
            "raw_v",
            "exact_k",
            "exact_v",
            "k_packed",
            "v_packed",
            "k_scale",
            "v_scale",
            "mu_k",
            "s_k",
            "mu_v",
            "s_v",
            "_mu_k_exp",
            "_s_k_exp",
            "_mu_v_exp",
            "_s_v_exp",
        )

        class _CompressedKVLayer(CacheLayerMixin):
            """Single-layer WRHT quantized KV cache with native-precision sink + recent tail."""

            is_croppable = False

            def __init__(
                self,
                layer_idx: int,
                *,
                bits: int = 4,
                use_whiten: bool = True,
                use_rht: bool = True,
                fused: bool = False,
                sink_tokens: int = 4,
                recent_tokens: int = 64,
                block_size: int = 64,
                workspace: _SharedDecodeWorkspace | None = None,
                stats_counter: dict[str, int] | None = None,
            ) -> None:
                super().__init__()
                self.layer_idx = layer_idx
                self.bits = bits
                self.use_whiten = use_whiten
                self.use_rht = use_rht
                self.fused = fused
                self.sink_tokens = sink_tokens
                self.recent_tokens = recent_tokens
                self.block_size = block_size
                self.exact_cap = sink_tokens + recent_tokens + block_size
                self.workspace = workspace if workspace is not None else _SharedDecodeWorkspace()
                self.stats_counter = stats_counter

                self.device: Any = None
                self.dtype: Any = None
                self._elem_size: int = 2
                self.batch_size: int = 0
                self.num_kv_heads: int = 0
                self.head_dim: int = 0
                self.packed_dim: int = 0

                self.passthrough: bool = False
                self.effective_rht: bool = False
                self._triton_eligible: bool = False

                self.raw_k: Any = None
                self.raw_v: Any = None

                self.exact_k: Any = None
                self.exact_v: Any = None
                self.exact_len: int = 0

                self.k_packed: Any = None
                self.v_packed: Any = None
                self.k_scale: Any = None
                self.v_scale: Any = None
                self.quant_len: int = 0
                self.quant_cap: int = 0

                self.r_mat: Any = None
                self.r_mat_t: Any = None

                self.mu_k: Any = None
                self.s_k: Any = None
                self.mu_v: Any = None
                self.s_v: Any = None
                self._exp_g: int = 0
                self._mu_k_exp: Any = None
                self._s_k_exp: Any = None
                self._mu_v_exp: Any = None
                self._s_v_exp: Any = None

                self.total_seen: int = 0
                self.is_initialized = False

            def can_use_fused_triton(self) -> bool:
                return (
                    self.fused
                    and not self.passthrough
                    and self._triton_eligible
                    and self.device is not None
                    and self.device.type == "cuda"
                    and _ATTENTION_REGISTERED
                    and _get_triton_kernels() is not None
                )

            def _clear_whiten_state(self) -> None:
                self.mu_k = None
                self.s_k = None
                self.mu_v = None
                self.s_v = None
                self._exp_g = 0
                self._mu_k_exp = None
                self._s_k_exp = None
                self._mu_v_exp = None
                self._s_v_exp = None

            def lazy_initialization(self, key_states: Any, value_states: Any) -> None:
                self.device = key_states.device
                if (
                    value_states.is_floating_point()
                    and key_states.is_floating_point()
                    and value_states.element_size() < key_states.element_size()
                ):
                    self.dtype = value_states.dtype
                    self._elem_size = int(value_states.element_size())
                else:
                    self.dtype = key_states.dtype
                    self._elem_size = int(key_states.element_size())
                self.total_seen = 0

                # Transparent unquantized fallback for non-4D or asymmetric K/V (e.g. MLA)
                if (
                    key_states.ndim != 4
                    or value_states.ndim != 4
                    or key_states.shape != value_states.shape
                ):
                    self.passthrough = True
                    self.effective_rht = False
                    self._triton_eligible = False
                    self.batch_size = int(key_states.shape[0]) if key_states.ndim >= 1 else 0
                    self.raw_k = None
                    self.raw_v = None
                    self.is_initialized = True
                    return

                b, h_kv, _, d = key_states.shape
                self.batch_size = int(b)
                self.num_kv_heads = int(h_kv)
                self.head_dim = int(d)

                pack_div = 2 if self.bits == 4 else 8
                if d < pack_div or (d % pack_div) != 0:
                    self.passthrough = True
                    self.effective_rht = False
                    self._triton_eligible = False
                    self.raw_k = None
                    self.raw_v = None
                    self.is_initialized = True
                    return

                self.passthrough = False
                self.packed_dim = (d // 2) if self.bits == 4 else (3 * (d // 8))
                is_pow2 = _is_power_of_two(d)
                self.effective_rht = bool(self.use_rht and is_pow2)
                min_triton_d = 32 if self.bits == 4 else 16
                self._triton_eligible = bool(is_pow2 and min_triton_d <= d <= 512)

                self.exact_k = torch.empty(
                    (self.batch_size, self.num_kv_heads, self.exact_cap, d),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.exact_v = torch.empty(
                    (self.batch_size, self.num_kv_heads, self.exact_cap, d),
                    dtype=self.dtype,
                    device=self.device,
                )
                self.exact_len = 0
                self.quant_len = 0
                self.quant_cap = 0

                if self.effective_rht:
                    self.r_mat, self.r_mat_t = _build_layer_rht_matrices(
                        d, self.layer_idx, device=self.device
                    )
                self.is_initialized = True

            def _ensure_quant_capacity(self, needed: int) -> None:
                if needed <= self.quant_cap:
                    return
                if self.quant_cap == 0:
                    # Single tight allocation on initial prefill (256-token granularity)
                    new_cap = ((needed + 255) // 256) * 256
                else:
                    # Geometric growth (>= 12.5% or +256 tokens, rounded to 64) for O(log N) copies
                    step = max(256, ((self.quant_cap // 8 + 63) // 64) * 64)
                    target = max(needed, self.quant_cap + step)
                    new_cap = ((target + 63) // 64) * 64

                new_kp = torch.empty(
                    (self.batch_size, self.num_kv_heads, new_cap, self.packed_dim),
                    dtype=torch.uint8,
                    device=self.device,
                )
                new_vp = torch.empty(
                    (self.batch_size, self.num_kv_heads, new_cap, self.packed_dim),
                    dtype=torch.uint8,
                    device=self.device,
                )
                new_ks = torch.empty(
                    (self.batch_size, self.num_kv_heads, new_cap),
                    dtype=torch.float16,
                    device=self.device,
                )
                new_vs = torch.empty(
                    (self.batch_size, self.num_kv_heads, new_cap),
                    dtype=torch.float16,
                    device=self.device,
                )
                if self.quant_len > 0 and self.k_packed is not None:
                    new_kp[:, :, : self.quant_len, :] = self.k_packed[:, :, : self.quant_len, :]
                    new_vp[:, :, : self.quant_len, :] = self.v_packed[:, :, : self.quant_len, :]
                    new_ks[:, :, : self.quant_len] = self.k_scale[:, :, : self.quant_len]
                    new_vs[:, :, : self.quant_len] = self.v_scale[:, :, : self.quant_len]
                self.k_packed = new_kp
                self.v_packed = new_vp
                self.k_scale = new_ks
                self.v_scale = new_vs
                self.quant_cap = new_cap

            def get_expanded_whiten(self, g: int) -> tuple[Any, Any, Any, Any]:
                if self._exp_g != g or self._mu_k_exp is None:
                    b, h_kv, _, d = self.mu_k.shape
                    self._mu_k_exp = (
                        self.mu_k.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
                    )
                    self._s_k_exp = (
                        self.s_k.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
                    )
                    self._mu_v_exp = (
                        self.mu_v.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
                    )
                    self._s_v_exp = (
                        self.s_v.expand(b, h_kv, g, d).reshape(b, h_kv * g, d).contiguous()
                    )
                    self._exp_g = g
                return self._mu_k_exp, self._s_k_exp, self._mu_v_exp, self._s_v_exp

            def _quantize_and_append(self, k: Any, v: Any) -> None:
                n = int(k.shape[2])
                if n == 0:
                    return
                if self.use_whiten:
                    k_f = k.float()
                    v_f = v.float()
                    if self.quant_len == 0:
                        self.mu_k = k_f.mean(dim=2, keepdim=True).contiguous()
                        self.s_k = (
                            (k_f - self.mu_k)
                            .pow(2)
                            .mean(dim=2, keepdim=True)
                            .sqrt()
                            .clamp_min(_WHITEN_STD_FLOOR)
                            .contiguous()
                        )
                        self.mu_v = v_f.mean(dim=2, keepdim=True).contiguous()
                        self.s_v = (
                            (v_f - self.mu_v)
                            .pow(2)
                            .mean(dim=2, keepdim=True)
                            .sqrt()
                            .clamp_min(_WHITEN_STD_FLOOR)
                            .contiguous()
                        )
                        self._exp_g = 0
                        self._mu_k_exp = None
                        self._s_k_exp = None
                        self._mu_v_exp = None
                        self._s_v_exp = None
                    k_f = (k_f - self.mu_k) / self.s_k
                    v_f = (v_f - self.mu_v) / self.s_v
                    if self.effective_rht:
                        k_in = torch.matmul(k_f, self.r_mat)
                        v_in = torch.matmul(v_f, self.r_mat)
                    else:
                        k_in = k_f
                        v_in = v_f
                elif self.effective_rht:
                    k_in = torch.matmul(k.float(), self.r_mat)
                    v_in = torch.matmul(v.float(), self.r_mat)
                else:
                    k_in = k
                    v_in = v

                if self.bits == 4:
                    kp, ks = quantize_pack_int4(k_in)
                    vp, vs = quantize_pack_int4(v_in)
                else:
                    kp, ks = quantize_pack_int3(k_in)
                    vp, vs = quantize_pack_int3(v_in)

                self._ensure_quant_capacity(self.quant_len + n)
                end = self.quant_len + n
                self.k_packed[:, :, self.quant_len : end, :] = kp
                self.v_packed[:, :, self.quant_len : end, :] = vp
                self.k_scale[:, :, self.quant_len : end] = ks
                self.v_scale[:, :, self.quant_len : end] = vs
                self.quant_len = int(end)

            def _ingest_tokens(self, key_states: Any, value_states: Any) -> None:
                q_len = int(key_states.shape[2])
                if q_len == 0:
                    return

                # Fast path for single-token decode
                if q_len == 1:
                    if self.exact_len == self.exact_cap:
                        s = self.sink_tokens
                        bs = self.block_size
                        k_flush = self.exact_k[:, :, s : s + bs, :]
                        v_flush = self.exact_v[:, :, s : s + bs, :]
                        self._quantize_and_append(k_flush, v_flush)
                        rem = self.exact_len - (s + bs)
                        if rem > 0:
                            self.exact_k[:, :, s : s + rem, :] = self.exact_k[
                                :, :, s + bs : self.exact_len, :
                            ].clone()
                            self.exact_v[:, :, s : s + rem, :] = self.exact_v[
                                :, :, s + bs : self.exact_len, :
                            ].clone()
                        self.exact_len = int(s + rem)
                    idx = self.exact_len
                    self.exact_k[:, :, idx, :] = key_states[:, :, 0, :]
                    self.exact_v[:, :, idx, :] = value_states[:, :, 0, :]
                    self.exact_len = int(idx + 1)
                    self.total_seen = int(self.total_seen + 1)
                    return

                # Fresh prefill from empty cache: keep full exact_cap before first WRHT calibration
                if self.total_seen == 0:
                    if q_len <= self.exact_cap:
                        self.exact_k[:, :, :q_len, :] = key_states
                        self.exact_v[:, :, :q_len, :] = value_states
                        self.exact_len = int(q_len)
                    else:
                        s = self.sink_tokens
                        r = self.recent_tokens
                        if s > 0:
                            self.exact_k[:, :, :s, :] = key_states[:, :, :s, :]
                            self.exact_v[:, :, :s, :] = value_states[:, :, :s, :]
                        self._quantize_and_append(
                            key_states[:, :, s : q_len - r, :],
                            value_states[:, :, s : q_len - r, :],
                        )
                        if r > 0:
                            self.exact_k[:, :, s : s + r, :] = key_states[:, :, q_len - r :, :]
                            self.exact_v[:, :, s : s + r, :] = value_states[:, :, q_len - r :, :]
                        self.exact_len = int(s + r)
                    self.total_seen = int(q_len)
                    return

                # Multi-token continuation onto non-empty cache
                s = self.sink_tokens
                if self.exact_len < s:
                    take = min(s - self.exact_len, q_len)
                    self.exact_k[:, :, self.exact_len : self.exact_len + take, :] = key_states[
                        :, :, :take, :
                    ]
                    self.exact_v[:, :, self.exact_len : self.exact_len + take, :] = value_states[
                        :, :, :take, :
                    ]
                    self.exact_len = int(self.exact_len + take)
                    self.total_seen = int(self.total_seen + take)
                    key_states = key_states[:, :, take:, :]
                    value_states = value_states[:, :, take:, :]
                    q_len = int(key_states.shape[2])
                    if q_len == 0:
                        return
                cur_recent_k = self.exact_k[:, :, s : self.exact_len, :]
                cur_recent_v = self.exact_v[:, :, s : self.exact_len, :]
                comb_k = torch.cat([cur_recent_k, key_states.to(cur_recent_k.dtype)], dim=2)
                comb_v = torch.cat([cur_recent_v, value_states.to(cur_recent_v.dtype)], dim=2)
                comb_len = int(comb_k.shape[2])
                if comb_len <= self.recent_tokens + self.block_size:
                    self.exact_k[:, :, s : s + comb_len, :] = comb_k
                    self.exact_v[:, :, s : s + comb_len, :] = comb_v
                    self.exact_len = int(s + comb_len)
                else:
                    n_flush = comb_len - self.recent_tokens
                    self._quantize_and_append(
                        comb_k[:, :, :n_flush, :], comb_v[:, :, :n_flush, :]
                    )
                    if self.recent_tokens > 0:
                        self.exact_k[:, :, s : s + self.recent_tokens, :] = comb_k[
                            :, :, n_flush:, :
                        ]
                        self.exact_v[:, :, s : s + self.recent_tokens, :] = comb_v[
                            :, :, n_flush:, :
                        ]
                    self.exact_len = int(s + self.recent_tokens)
                self.total_seen = int(self.total_seen + q_len)

            def dequantize_full_kv(self) -> tuple[Any, Any]:
                """Materialize native-dtype K and V in exact chronological order [sink, quant, recent]."""
                if self.passthrough:
                    return self.raw_k, self.raw_v
                if self.quant_len == 0:
                    return (
                        self.exact_k[:, :, : self.exact_len, :],
                        self.exact_v[:, :, : self.exact_len, :],
                    )
                kp = self.k_packed[:, :, : self.quant_len, :]
                vp = self.v_packed[:, :, : self.quant_len, :]
                ks = self.k_scale[:, :, : self.quant_len]
                vs = self.v_scale[:, :, : self.quant_len]
                if self.bits == 4:
                    k_deq = dequantize_unpack_int4(kp, ks, out_dtype=torch.float32)
                    v_deq = dequantize_unpack_int4(vp, vs, out_dtype=torch.float32)
                else:
                    k_deq = dequantize_unpack_int3(kp, ks, out_dtype=torch.float32)
                    v_deq = dequantize_unpack_int3(vp, vs, out_dtype=torch.float32)
                if self.effective_rht:
                    k_deq = torch.matmul(k_deq, self.r_mat_t)
                    v_deq = torch.matmul(v_deq, self.r_mat_t)
                if self.use_whiten:
                    k_deq = k_deq * self.s_k + self.mu_k
                    v_deq = v_deq * self.s_v + self.mu_v
                k_deq = k_deq.to(self.dtype)
                v_deq = v_deq.to(self.dtype)

                s = self.sink_tokens
                k_parts = []
                v_parts = []
                if s > 0:
                    k_parts.append(self.exact_k[:, :, :s, :])
                    v_parts.append(self.exact_v[:, :, :s, :])
                k_parts.append(k_deq)
                v_parts.append(v_deq)
                if self.exact_len > s:
                    k_parts.append(self.exact_k[:, :, s : self.exact_len, :])
                    v_parts.append(self.exact_v[:, :, s : self.exact_len, :])
                if len(k_parts) == 1:
                    return k_parts[0], v_parts[0]
                return torch.cat(k_parts, dim=2), torch.cat(v_parts, dim=2)

            def update(
                self, key_states: Any, value_states: Any, *args: Any, **kwargs: Any
            ) -> tuple[Any, Any]:
                if not self.is_initialized:
                    self.lazy_initialization(key_states, value_states)

                if self.passthrough:
                    seq_dim = -2 if key_states.ndim >= 2 else 0
                    if self.raw_k is None:
                        self.raw_k = key_states
                        self.raw_v = value_states
                    else:
                        self.raw_k = torch.cat([self.raw_k, key_states], dim=seq_dim)
                        self.raw_v = torch.cat([self.raw_v, value_states], dim=seq_dim)
                    self.total_seen = int(self.raw_k.shape[seq_dim])
                    if self.stats_counter is not None:
                        self.stats_counter["passthrough_calls"] += 1
                    return self.raw_k, self.raw_v

                prev_seen = self.total_seen
                q_len = int(key_states.shape[2])

                # Multi-token continuation: build causal output BEFORE ingesting incoming chunk
                # so incoming tokens' whitening statistics cannot leak backward within the chunk.
                if prev_seen > 0 and q_len > 1:
                    prev_k, prev_v = self.dequantize_full_kv()
                    k_out = torch.cat([prev_k, key_states.to(prev_k.dtype)], dim=2)
                    v_out = torch.cat([prev_v, value_states.to(prev_v.dtype)], dim=2)
                    self._ingest_tokens(key_states, value_states)
                    if self.stats_counter is not None:
                        self.stats_counter["deq_sdpa_calls"] += 1
                    return k_out, v_out

                self._ingest_tokens(key_states, value_states)

                # Prefill from empty cache: run exact SDPA directly on transient incoming K/V
                if prev_seen == 0 and q_len > 1:
                    if self.stats_counter is not None:
                        self.stats_counter["prefill_sdpa_calls"] += 1
                    return key_states, value_states

                # Single-token decode via fused Triton Split-K when bound to a verified model
                if q_len == 1 and self.can_use_fused_triton():
                    return _QuantizedLayerView(self), None

                # Fallback: CPU/MPS, non-power-of-2 head_dim, or unfused cache
                if self.stats_counter is not None:
                    self.stats_counter["deq_sdpa_calls"] += 1
                return self.dequantize_full_kv()

            def get_mask_sizes(self, query_length: int) -> tuple[int, int]:
                return self.get_seq_length() + int(query_length), 0

            def get_seq_length(self) -> int:
                return int(self.total_seen)

            def get_max_length(self) -> int:
                return -1

            def reset(self) -> None:
                self.raw_k = None
                self.raw_v = None
                self.exact_k = None
                self.exact_v = None
                self.k_packed = None
                self.v_packed = None
                self.k_scale = None
                self.v_scale = None
                self._clear_whiten_state()
                self.batch_size = 0
                self.num_kv_heads = 0
                self.head_dim = 0
                self.packed_dim = 0
                self.exact_len = 0
                self.quant_len = 0
                self.quant_cap = 0
                self.total_seen = 0
                self.passthrough = False
                self.effective_rht = False
                self._triton_eligible = False
                self.is_initialized = False

            def offload(self) -> None:
                if not self.is_initialized:
                    return
                for attr in _LAYER_TENSOR_ATTRS:
                    t = getattr(self, attr)
                    if t is not None:
                        setattr(self, attr, t.to("cpu", non_blocking=True))

            def prefetch(self) -> None:
                if not self.is_initialized or self.device is None:
                    return
                for attr in _LAYER_TENSOR_ATTRS:
                    t = getattr(self, attr)
                    if t is not None and t.device != self.device:
                        setattr(self, attr, t.to(self.device, non_blocking=True))

            def _preflight_crop_to(self, new_total: int) -> None:
                if not self.is_initialized or self.total_seen == 0 or self.passthrough:
                    return
                if new_total <= 0 or new_total >= self.total_seen:
                    return
                quant_end = self.sink_tokens + self.quant_len
                if self.quant_len > 0 and new_total < quant_end:
                    raise ValueError(
                        f"Cannot crop compressed KV cache layer {self.layer_idx} to {new_total} "
                        f"tokens: tokens up to {quant_end} are already quantized."
                    )

            def _apply_crop_to(self, new_total: int) -> None:
                if not self.is_initialized or self.total_seen == 0:
                    return
                new_total = int(new_total)
                if new_total >= self.total_seen:
                    return
                if new_total <= 0:
                    self.reset()
                    return
                if self.passthrough:
                    if self.raw_k is not None:
                        if self.raw_k.ndim >= 2:
                            self.raw_k = self.raw_k[..., :new_total, :].contiguous()
                            self.raw_v = self.raw_v[..., :new_total, :].contiguous()
                        else:
                            self.raw_k = self.raw_k[:new_total].contiguous()
                            self.raw_v = self.raw_v[:new_total].contiguous()
                    self.total_seen = int(new_total)
                    return

                sink_kept = min(self.sink_tokens, self.exact_len)
                if self.quant_len == 0:
                    self.exact_len = int(new_total)
                    self.total_seen = int(new_total)
                else:
                    keep_recent = new_total - sink_kept - self.quant_len
                    self.exact_len = int(sink_kept + keep_recent)
                    self.total_seen = int(new_total)

            def crop(
                self,
                tokens_to_remove: int | None = None,
                *,
                max_length: int | None = None,
            ) -> None:
                if not self.is_initialized or self.total_seen == 0:
                    return
                raw_t = None if tokens_to_remove is None else _coerce_int(tokens_to_remove)
                raw_m = None if max_length is None else _coerce_int(max_length)
                if raw_t is not None:
                    if raw_t == 0:
                        return
                    new_total = max(0, self.total_seen + raw_t) if raw_t < 0 else raw_t
                elif raw_m is not None:
                    new_total = max(0, self.total_seen + raw_m) if raw_m < 0 else raw_m
                else:
                    return
                self._preflight_crop_to(new_total)
                self._apply_crop_to(new_total)

            def batch_repeat_interleave(self, repeats: int) -> None:
                repeats = _coerce_int(repeats)
                if not self.is_initialized or repeats == 1:
                    return
                if self.passthrough:
                    if self.raw_k is not None:
                        self.raw_k = self.raw_k.repeat_interleave(repeats, dim=0).contiguous()
                        self.raw_v = self.raw_v.repeat_interleave(repeats, dim=0).contiguous()
                        self.batch_size = int(self.raw_k.shape[0])
                    return
                for attr in (
                    "exact_k",
                    "exact_v",
                    "k_packed",
                    "v_packed",
                    "k_scale",
                    "v_scale",
                    "mu_k",
                    "s_k",
                    "mu_v",
                    "s_v",
                ):
                    tensor = getattr(self, attr)
                    if tensor is not None:
                        setattr(self, attr, tensor.repeat_interleave(repeats, dim=0).contiguous())
                self._exp_g = 0
                self._mu_k_exp = None
                self._s_k_exp = None
                self._mu_v_exp = None
                self._s_v_exp = None
                if self.exact_k is not None:
                    self.batch_size = int(self.exact_k.shape[0])

            def _select_batch(self, indices: Any, *, use_index_select: bool) -> None:
                if not self.is_initialized:
                    return
                idx_t = indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices)
                if idx_t.dtype == torch.bool:
                    if use_index_select:
                        idx = (
                            torch.nonzero(idx_t.to(self.device), as_tuple=False)
                            .squeeze(-1)
                            .to(dtype=torch.long)
                        )
                    else:
                        idx = idx_t.to(self.device)
                else:
                    idx = idx_t.to(device=self.device, dtype=torch.long)

                def _pick(tensor: Any) -> Any:
                    if use_index_select:
                        return tensor.index_select(0, idx).contiguous()
                    return tensor[idx, ...].contiguous()

                if self.passthrough:
                    if self.raw_k is not None:
                        self.raw_k = _pick(self.raw_k)
                        self.raw_v = _pick(self.raw_v)
                        self.batch_size = int(self.raw_k.shape[0])
                    return
                for attr in (
                    "exact_k",
                    "exact_v",
                    "k_packed",
                    "v_packed",
                    "k_scale",
                    "v_scale",
                    "mu_k",
                    "s_k",
                    "mu_v",
                    "s_v",
                ):
                    tensor = getattr(self, attr)
                    if tensor is not None:
                        setattr(self, attr, _pick(tensor))
                self._exp_g = 0
                self._mu_k_exp = None
                self._s_k_exp = None
                self._mu_v_exp = None
                self._s_v_exp = None
                if self.exact_k is not None:
                    self.batch_size = int(self.exact_k.shape[0])

            def batch_select_indices(self, indices: Any) -> None:
                self._select_batch(indices, use_index_select=False)

            def reorder_cache(self, beam_idx: Any) -> None:
                if self.get_seq_length() > 0:
                    self._select_batch(beam_idx, use_index_select=True)

            def resident_bytes(self) -> int:
                return _unique_storage_bytes([getattr(self, attr) for attr in _LAYER_TENSOR_ATTRS])

            def logical_bytes(self) -> int:
                if not self.is_initialized:
                    return 0
                if self.passthrough:
                    return _unique_storage_bytes([self.raw_k, self.raw_v])
                exact_b = (
                    2
                    * self.batch_size
                    * self.num_kv_heads
                    * self.exact_len
                    * self.head_dim
                    * self._elem_size
                )
                q_packed_b = 2 * self.batch_size * self.num_kv_heads * self.quant_len * self.packed_dim
                q_scale_b = 2 * self.batch_size * self.num_kv_heads * self.quant_len * 2
                whiten_b = _unique_storage_bytes([self.mu_k, self.s_k, self.mu_v, self.s_v])
                return exact_b + q_packed_b + q_scale_b + whiten_b

            def uncompressed_bytes(self) -> int:
                if not self.is_initialized:
                    return 0
                if self.passthrough:
                    return self.logical_bytes()
                return (
                    2
                    * self.batch_size
                    * self.num_kv_heads
                    * self.total_seen
                    * self.head_dim
                    * self._elem_size
                )

        class _CompressedKVCacheImpl(Cache):
            """Model-agnostic ``transformers.cache_utils.Cache`` with WRHT 4-bit/3-bit compression."""

            def __init__(
                self,
                *,
                bits: int = 4,
                config: Any = None,
                sink_tokens: int = 4,
                recent_tokens: int = 64,
                block_size: int = 64,
                whiten: bool = True,
                rotate: bool = True,
                fused: bool = False,
            ) -> None:
                self.bits = bits
                self.mode = "int4" if bits == 4 else "int3"
                self.sink_tokens = sink_tokens
                self.recent_tokens = recent_tokens
                self.block_size = block_size
                self.whiten = whiten
                self.rotate = rotate
                self.fused = fused
                self.workspace = _SharedDecodeWorkspace()
                self.stats_counter: dict[str, int] = {
                    "prefill_sdpa_calls": 0,
                    "fused_decode_calls": 0,
                    "deq_sdpa_calls": 0,
                    "passthrough_calls": 0,
                }
                self._native_cfg: Any = None
                layers: list[Any] = []
                if config is not None:
                    decoder_cfg = _extract_decoder_config(config)
                    has_layers = (
                        getattr(decoder_cfg, "layer_types", None) is not None
                        or isinstance(getattr(decoder_cfg, "num_hidden_layers", None), int)
                    )
                    if decoder_cfg is not None and has_layers:
                        # Reuse upstream DynamicCache(config=...) for transformers 5.15 & 5.26+ parity
                        # and swap ONLY pure full-attention DynamicLayer entries for compressed layers.
                        self._native_cfg = (
                            config if hasattr(config, "get_text_config") else decoder_cfg
                        )
                        native_cache = DynamicCache(config=self._native_cfg)
                        for idx, native_layer in enumerate(native_cache.layers):
                            if type(native_layer) is DynamicLayer:
                                layers.append(self._make_compressed_layer(idx))
                            else:
                                layers.append(native_layer)
                super().__init__(layers=layers)

            def _make_compressed_layer(self, layer_idx: int) -> _CompressedKVLayer:
                return _CompressedKVLayer(
                    layer_idx=layer_idx,
                    bits=self.bits,
                    use_whiten=self.whiten,
                    use_rht=self.rotate,
                    fused=self.fused,
                    sink_tokens=self.sink_tokens,
                    recent_tokens=self.recent_tokens,
                    block_size=self.block_size,
                    workspace=self.workspace,
                    stats_counter=self.stats_counter,
                )

            def update(
                self,
                key_states: Any,
                value_states: Any,
                layer_idx: int,
                *args: Any,
                **kwargs: Any,
            ) -> tuple[Any, Any]:
                while len(self.layers) <= layer_idx:
                    self.layers.append(self._make_compressed_layer(len(self.layers)))
                return self.layers[layer_idx].update(key_states, value_states, *args, **kwargs)

            def get_max_length(self, layer_idx: int | None = None) -> int:
                if not self.layers:
                    return -1
                return int(super().get_max_length(layer_idx))

            @property
            def max_cache_len(self) -> int:
                return self.get_max_length()

            @property
            def is_croppable(self) -> bool:
                return False

            def reset(self) -> None:
                has_native = False
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        layer.reset()
                    else:
                        has_native = True
                if not has_native:
                    return
                if self._native_cfg is not None:
                    fresh = DynamicCache(config=self._native_cfg)
                    for idx, layer in enumerate(self.layers):
                        if not isinstance(layer, _CompressedKVLayer):
                            if idx < len(fresh.layers):
                                self.layers[idx] = fresh.layers[idx]
                            else:
                                _reset_native_layer(layer)
                    return
                for layer in self.layers:
                    if not isinstance(layer, _CompressedKVLayer):
                        _reset_native_layer(layer)

            def crop(
                self,
                tokens_to_remove: int | None = None,
                *,
                max_length: int | None = None,
            ) -> None:
                raw_t = None if tokens_to_remove is None else _coerce_int(tokens_to_remove)
                raw_m = None if max_length is None else _coerce_int(max_length)
                if raw_t is None and raw_m is None:
                    return

                # Explicit crop(0): no-op except restricting populated record_past buffers
                if raw_t == 0 and raw_m is None:
                    for layer in self.layers:
                        if (
                            not isinstance(layer, _CompressedKVLayer)
                            and getattr(layer, "record_past", False)
                            and _native_layer_ready_for_crop0(layer)
                        ):
                            layer.crop(0)
                    return

                # Explicit crop(max_length=0): full reset across all layers
                if raw_t is None and raw_m == 0:
                    self.reset()
                    return

                # Refuse partial crop BEFORE computing new_total == 0 on recurrent/indexed caches
                allowed_partial: set[type] = {_CompressedKVLayer, DynamicLayer}
                if sliding_layer_cls is not None:
                    allowed_partial.add(sliding_layer_cls)
                for layer in self.layers:
                    if type(layer) not in allowed_partial:
                        raise NotImplementedError(
                            "Partial crop() is not supported on caches with recurrent or indexed "
                            "native layers; use reset() or crop(max_length=0)."
                        )

                cur_len = max(
                    (
                        int(layer.get_seq_length())
                        for layer in self.layers
                        if hasattr(layer, "get_seq_length")
                    ),
                    default=0,
                )
                arg = raw_t if raw_t is not None else raw_m
                assert arg is not None
                if arg < 0:
                    new_total = max(0, cur_len + arg)
                else:
                    if arg >= cur_len:
                        return
                    new_total = arg

                if new_total == 0:
                    self.reset()
                    return

                delta = int(new_total - cur_len)

                # Atomic preflight before mutating ANY layer
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        layer._preflight_crop_to(new_total)
                    elif (
                        getattr(layer, "is_sliding", False)
                        and hasattr(layer, "sliding_window")
                        and layer.get_seq_length() >= layer.sliding_window
                        and not getattr(layer, "record_past", False)
                    ):
                        raise RuntimeError(
                            "`crop` was called after a sliding-window layer reached its "
                            "window size without past recording enabled. Call "
                            "`activate_past_recording()` before `crop`."
                        )

                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        layer._apply_crop_to(new_total)
                    elif hasattr(layer, "crop"):
                        layer.crop(delta)

            def batch_repeat_interleave(self, repeats: int) -> None:
                repeats = _coerce_int(repeats)
                if repeats == 1:
                    return
                fallback_batch = self.batch_size
                plan: list[tuple[str, Any, Any]] = []
                for layer in self.layers:
                    is_linear_mixin = linear_attn_mixin is not None and isinstance(
                        layer, linear_attn_mixin
                    )
                    if not is_linear_mixin and (
                        isinstance(layer, _CompressedKVLayer)
                        or hasattr(layer, "batch_repeat_interleave")
                    ):
                        plan.append(("native", layer, None))
                    elif not _native_layer_has_state(layer):
                        plan.append(("skip", layer, None))
                    elif hasattr(layer, "reorder_cache"):
                        if _has_active_recorded_history(layer):
                            raise NotImplementedError(
                                "Batch reordering/selection is not supported on native recurrent "
                                "layers with active recorded history."
                            )
                        dev, layer_b = _native_layer_device_and_batch(layer)
                        b = layer_b if layer_b > 0 else fallback_batch
                        if b <= 0:
                            raise NotImplementedError(
                                f"Cannot batch_repeat_interleave layer {type(layer).__name__}: "
                                "batch size is unknown."
                            )
                        idx = torch.arange(b, device=dev, dtype=torch.long).repeat_interleave(
                            repeats
                        )
                        plan.append(("reorder", layer, idx))
                    else:
                        raise NotImplementedError(
                            f"Cache layer {type(layer).__name__} supports neither "
                            "batch_repeat_interleave nor reorder_cache."
                        )

                for kind, layer, idx in plan:
                    if kind == "native":
                        layer.batch_repeat_interleave(repeats)
                    elif kind == "reorder":
                        layer.reorder_cache(idx)

            def batch_select_indices(self, indices: Any) -> None:
                idx_base = (
                    indices if isinstance(indices, torch.Tensor) else torch.as_tensor(indices)
                )
                plan: list[tuple[str, Any, Any]] = []
                for layer in self.layers:
                    is_linear_mixin = linear_attn_mixin is not None and isinstance(
                        layer, linear_attn_mixin
                    )
                    if not is_linear_mixin and (
                        isinstance(layer, _CompressedKVLayer)
                        or hasattr(layer, "batch_select_indices")
                    ):
                        if isinstance(layer, _CompressedKVLayer):
                            plan.append(("native", layer, idx_base))
                        else:
                            dev, _ = _native_layer_device_and_batch(layer)
                            plan.append(
                                ("native", layer, idx_base.to(dev) if dev is not None else idx_base)
                            )
                    elif not _native_layer_has_state(layer):
                        plan.append(("skip", layer, None))
                    elif hasattr(layer, "reorder_cache"):
                        if _has_active_recorded_history(layer):
                            raise NotImplementedError(
                                "Batch reordering/selection is not supported on native recurrent "
                                "layers with active recorded history."
                            )
                        dev, _ = _native_layer_device_and_batch(layer)
                        if idx_base.dtype == torch.bool:
                            idx = (
                                torch.nonzero(idx_base.to(dev), as_tuple=False)
                                .squeeze(-1)
                                .to(dtype=torch.long)
                            )
                        else:
                            idx = idx_base.to(device=dev, dtype=torch.long).reshape(-1)
                        plan.append(("reorder", layer, idx))
                    else:
                        raise NotImplementedError(
                            f"Cache layer {type(layer).__name__} supports neither "
                            "batch_select_indices nor reorder_cache."
                        )

                for kind, layer, idx in plan:
                    if kind == "native":
                        layer.batch_select_indices(idx)
                    elif kind == "reorder":
                        layer.reorder_cache(idx)

            def reorder_cache(self, beam_idx: Any) -> None:
                idx = (
                    beam_idx
                    if isinstance(beam_idx, torch.Tensor)
                    else torch.as_tensor(beam_idx, dtype=torch.long)
                )
                for layer in self.layers:
                    if hasattr(layer, "reorder_cache"):
                        layer.reorder_cache(idx)

            @property
            def batch_size(self) -> int:
                values: list[int] = []
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        if layer.is_initialized and layer.batch_size > 0:
                            values.append(layer.batch_size)
                    else:
                        bs = getattr(layer, "batch_size", None)
                        if isinstance(bs, int) and bs > 0:
                            values.append(bs)
                        else:
                            keys = getattr(layer, "keys", None)
                            if keys is not None and keys.ndim >= 2 and keys.shape[0] > 0:
                                values.append(int(keys.shape[0]))
                if not values:
                    return -1
                if len(set(values)) > 1:
                    raise ValueError(f"The batch size is not consistent across layers: {values}")
                return values[0]

            def resident_kv_mib(self) -> float:
                total = 0
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        total += layer.resident_bytes()
                    else:
                        total += _native_layer_bytes(layer)
                return total / (1024.0 * 1024.0)

            def logical_kv_mib(self) -> float:
                total = 0
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        total += layer.logical_bytes()
                    else:
                        total += _native_layer_bytes(layer)
                return total / (1024.0 * 1024.0)

            def compression_ratio(self) -> float:
                resident = 0
                uncompressed = 0
                for layer in self.layers:
                    if isinstance(layer, _CompressedKVLayer):
                        resident += layer.resident_bytes()
                        uncompressed += layer.uncompressed_bytes()
                    else:
                        nb = _native_layer_bytes(layer)
                        resident += nb
                        uncompressed += nb
                if resident <= 0:
                    return 1.0
                return uncompressed / float(resident)

        _CACHE_CLASSES["layer_cls"] = _CompressedKVLayer
        _CACHE_CLASSES["cache_cls"] = _CompressedKVCacheImpl
        _CACHE_CLASSES["pair"] = (_CompressedKVLayer, _CompressedKVCacheImpl)
        return _CompressedKVLayer, _CompressedKVCacheImpl


class _CompressedKVCacheMeta(type):
    """Metaclass preserving zero-torch import while supporting ``isinstance`` against the lazy Cache."""

    def __call__(
        cls,
        mode: str | None = None,
        *,
        bits: int | None = None,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        return cls._create(
            mode=mode,
            bits=bits,
            model=model,
            config=config,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

    def __instancecheck__(cls, instance: Any) -> bool:
        impl = _CACHE_CLASSES.get("cache_cls")
        if impl is not None and isinstance(instance, impl):
            return True
        return super().__instancecheck__(instance)

    def __subclasscheck__(cls, subclass: type) -> bool:
        impl = _CACHE_CLASSES.get("cache_cls")
        if impl is not None and issubclass(subclass, impl):
            return True
        return super().__subclasscheck__(subclass)


class CompressedKVCache(metaclass=_CompressedKVCacheMeta):
    """Opt-in WRHT 4-bit (``"int4"``) or 3-bit (``"int3"``) Hugging Face ``Cache``.

    Importing this class loads zero ML dependencies. Instantiating it validates all options
    first and returns a ``transformers.cache_utils.Cache`` instance (satisfying both
    ``isinstance(cache, CompressedKVCache)`` and ``isinstance(cache, Cache)``).

    Use :meth:`for_model` to bind the cache to a model's decoder configuration and activate
    fused Triton Split-K decode on CUDA automatically; standalone ``CompressedKVCache("int4")``
    without ``model`` defaults to ``fused=False`` so it is always safe with any attention
    implementation in the same process.
    """

    @classmethod
    def _create(
        cls,
        mode: str | None = None,
        *,
        bits: int | None = None,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        resolved_bits = _resolve_bits(mode=mode, bits=bits)
        s_tok, r_tok, blk, use_w, use_r, req_fused = _validate_cache_options(
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )
        _require_supported_architecture(model=model, config=config)
        if req_fused is True and model is None:
            raise ActuatorRefusal(
                "CompressedKVCache(..., fused=True) requires passing model=... or using "
                "CompressedKVCache.for_model(model, ...) so fused Triton decode only runs on "
                "verified attention modules."
            )
        resolved_config = (
            config
            if config is not None
            else (getattr(_unwrap_base_model(model), "config", None) if model is not None else None)
        )
        if req_fused is False:
            effective_fused = False
        else:
            effective_fused = bool(model is not None and model_uses_compressed_kv_attention(model))

        _, cache_cls = _build_cache_classes()
        return cache_cls(
            bits=resolved_bits,
            config=resolved_config,
            sink_tokens=s_tok,
            recent_tokens=r_tok,
            block_size=blk,
            whiten=use_w,
            rotate=use_r,
            fused=effective_fused,
        )

    @classmethod
    def for_model(
        cls,
        model: Any,
        mode: str = "int4",
        *,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        """Enable compressed KV attention on ``model`` (unless ``fused=False``) and return a bound cache."""
        norm_mode = normalize_kv_cache_mode(mode)
        _validate_cache_options(
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )
        _require_supported_architecture(model=model)
        if fused is not False:
            enable_compressed_kv_attention(model)
        return cls(
            mode=norm_mode,
            model=model,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

    @classmethod
    def from_mode(
        cls,
        mode: str = "int4",
        *,
        model: Any = None,
        config: Any = None,
        sink_tokens: int = 4,
        recent_tokens: int = 64,
        block_size: int = 64,
        whiten: bool = True,
        rotate: bool = True,
        fused: bool | None = None,
    ) -> Any:
        """Construct a compressed KV cache from a mode string (``"int4"`` or ``"int3"``)."""
        return cls(
            mode=mode,
            model=model,
            config=config,
            sink_tokens=sink_tokens,
            recent_tokens=recent_tokens,
            block_size=block_size,
            whiten=whiten,
            rotate=rotate,
            fused=fused,
        )

    @staticmethod
    def enable(model: Any) -> str | None:
        """Register and enable fused compressed KV attention on ``model``."""
        return enable_compressed_kv_attention(model)

    @staticmethod
    def restore(model: Any, prev: str | None) -> None:
        """Restore ``model``'s prior attention implementation after scoped compressed KV use."""
        restore_attn_implementation(model, prev)
