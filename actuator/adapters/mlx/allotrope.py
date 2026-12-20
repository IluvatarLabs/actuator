"""Clean-room unified mixed-precision KV slab allocator (Allotrope) for MLX and Python.

Pure stdlib at import time: importing this module NEVER imports ``torch`` or
``mlx``. All MLX fast-path routines load ``mlx.core`` lazily at runtime and
raise :class:`~actuator.errors.ActuatorRefusal` (``code="mlx_unavailable"``)
when MLX execution is explicitly requested on an environment without ``mlx``.

Architecture
------------
- **Single unified byte arena** (``bytearray``): partitioned into fixed-size
  64-byte-aligned sub-page chunks sized to one ``q4_g64`` KV page so a single
  contiguous buffer backs mixed-precision pages across all sequences and layers
  with O(1) free-list allocation, eviction, reuse, and zero external fragmentation:
  - ``q4_g64`` (affine 4-bit group-64): 1 arena chunk per page
  - ``q8_g64`` (affine 8-bit group-64): 2 arena chunks per page
  - ``fp16`` / ``bf16`` (16-bit full precision): 4 arena chunks per page
- **Virtual page table** (:class:`PageTableEntry`): maps
  ``(seq_id, layer_idx, logical_page_idx)`` to physical chunk indices, active
  precision tier, token count, and byte length inside the unified arena.
- **Tiered precision demotion**: keeps attention-sink pages and the recent
  sliding window in ``fp16`` while demoting older prefix pages
  ``fp16 -> q8_g64 -> q4_g64`` and immediately returning freed chunks to the
  shared arena free-list.
- **Contiguous attention staging** (:meth:`AllotropeKVSlab.dense_view`):
  gathers mixed-precision logical pages and dequantizes them into contiguous
  ``(K, V)`` tensors of shape ``[seq_len, num_kv_heads, head_dim]`` in either
  pure-Python nested lists or lazy-MLX arrays, with exact bit-compatible byte
  encoding across both paths.
"""

from __future__ import annotations

import importlib
import math
import struct
from collections.abc import Sequence
from dataclasses import dataclass
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "GROUP_SIZE",
    "VALID_PRECISIONS",
    "AllotropeKVSlab",
    "PageTableEntry",
    "RoundTripMetrics",
    "SlabConfig",
    "SlabTelemetry",
    "dequantize_affine_g64_mlx",
    "dequantize_affine_g64_py",
    "measure_roundtrip_error",
    "page_payload_bytes",
    "quantize_affine_g64_mlx",
    "quantize_affine_g64_py",
]

GROUP_SIZE = 64
VALID_PRECISIONS: tuple[str, ...] = ("fp16", "bf16", "q8_g64", "q4_g64")
_PREC_RANK: dict[str, int] = {"fp16": 0, "bf16": 0, "q8_g64": 1, "q4_g64": 2}


def _require_mlx() -> Any:
    """Lazily import ``mlx.core`` or fail closed with ``mlx_unavailable``."""
    try:
        return importlib.import_module("mlx.core")
    except Exception as exc:
        raise ActuatorRefusal(
            "Allotrope MLX fast path requires `mlx`, which is not installed in this "
            f"environment ({type(exc).__name__}: {exc}). "
            'Install it with `pip install "actuator-train[mlx]"`.',
            code="mlx_unavailable",
            facts={"component": "allotrope", "reason": "mlx_not_installed"},
            remedies=({"command": 'pip install "actuator-train[mlx]"'},),
        ) from exc


def _is_mlx_array(value: Any) -> bool:
    cls = type(value)
    return cls.__module__.startswith("mlx.") and cls.__name__ == "array"


def _align_up(n: int, alignment: int = 64) -> int:
    return ((int(n) + alignment - 1) // alignment) * alignment


def _fp16_cast(v: float) -> float:
    clamped = max(-65504.0, min(65504.0, float(v)))
    return float(struct.unpack("<e", struct.pack("<e", clamped))[0])


def _bf16_pack_scalar(v: float) -> bytes:
    packed = struct.pack("<f", max(-3.38e38, min(3.38e38, float(v))))
    (bits,) = struct.unpack("<I", packed)
    bias = 0x7FFF + ((bits >> 16) & 1)
    rounded = (bits + bias) & 0xFFFF0000
    return struct.pack("<H", (rounded >> 16) & 0xFFFF)


def _bf16_unpack_bytes(raw: bytes, num_elements: int) -> list[float]:
    out: list[float] = []
    for idx in range(num_elements):
        (u16,) = struct.unpack_from("<H", raw, idx * 2)
        (val,) = struct.unpack("<f", struct.pack("<I", u16 << 16))
        out.append(float(val))
    return out


def page_payload_bytes(num_elements: int, precision: str) -> int:
    """Exact encoded payload byte size for ``num_elements`` scalars at ``precision``."""
    if precision not in VALID_PRECISIONS:
        raise ValueError(
            f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}"
        )
    n = int(num_elements)
    if n < 0:
        raise ValueError(f"num_elements must be >= 0, got {n}")
    if n == 0:
        return 0
    if precision in {"fp16", "bf16"}:
        return n * 2
    n_groups = (n + GROUP_SIZE - 1) // GROUP_SIZE
    if precision == "q8_g64":
        # 4 bytes header (fp16 scale + fp16 bias) + 64 uint8 codes per group.
        return n_groups * (4 + GROUP_SIZE)
    # q4_g64: 4 bytes header (fp16 scale + fp16 bias) + 32 packed nibble bytes per group.
    return n_groups * (4 + GROUP_SIZE // 2)


# ---------------------------------------------------------------------------
# Pure-Python Reference & Lazy-MLX Bit-Compatible Quantization / Dequantization
# ---------------------------------------------------------------------------


def quantize_affine_g64_py(values: Sequence[float], *, bits: int) -> bytes:
    """Pure-Python reference affine group-64 quantization (``bits`` in ``{4, 8}``)."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    n = len(values)
    if n == 0:
        return b""
    qmax = 255 if bits == 8 else 15
    n_groups = (n + GROUP_SIZE - 1) // GROUP_SIZE
    buf = bytearray()

    for g in range(n_groups):
        start = g * GROUP_SIZE
        grp = [float(values[i]) if i < n else 0.0 for i in range(start, start + GROUP_SIZE)]
        mn = min(grp)
        mx_v = max(grp)
        bias = _fp16_cast(mn)
        span = mx_v - bias
        raw_scale = (span / float(qmax)) if span > 1e-8 else 0.0
        scale = _fp16_cast(raw_scale) if raw_scale > 0.0 else 0.0

        if scale == 0.0:
            # Constant or near-zero group: exact bias reconstruction with zero codes.
            buf.extend(struct.pack("<ee", 1.0, bias))
            codes = [0] * GROUP_SIZE
        else:
            buf.extend(struct.pack("<ee", scale, bias))
            inv_scale = 1.0 / scale
            codes = [
                max(0, min(qmax, int(round((v - bias) * inv_scale))))
                for v in grp
            ]

        if bits == 8:
            buf.extend(bytes(codes))
        else:
            for j in range(0, GROUP_SIZE, 2):
                buf.append((codes[j] & 0x0F) | ((codes[j + 1] & 0x0F) << 4))

    return bytes(buf)


def dequantize_affine_g64_py(raw: bytes, num_elements: int, *, bits: int) -> list[float]:
    """Pure-Python reference affine group-64 dequantization (``bits`` in ``{4, 8}``)."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    n = int(num_elements)
    if n == 0:
        return []
    n_groups = (n + GROUP_SIZE - 1) // GROUP_SIZE
    group_stride = (4 + GROUP_SIZE) if bits == 8 else (4 + GROUP_SIZE // 2)
    expected = n_groups * group_stride
    if len(raw) < expected:
        raise ValueError(f"truncated affine g64 payload: expected {expected} bytes, got {len(raw)}")

    out: list[float] = []
    for g in range(n_groups):
        off = g * group_stride
        scale, bias = struct.unpack_from("<ee", raw, off)
        s = float(scale)
        b = float(bias)
        data_off = off + 4
        if bits == 8:
            for j in range(GROUP_SIZE):
                out.append(b + float(raw[data_off + j]) * s)
        else:
            for j in range(GROUP_SIZE // 2):
                packed = raw[data_off + j]
                lo = packed & 0x0F
                hi = (packed >> 4) & 0x0F
                out.append(b + float(lo) * s)
                out.append(b + float(hi) * s)
    return out[:n]


def _quantize_affine_g64_mlx_u8(mx: Any, values: Any, *, bits: int) -> Any:
    """Build unevaluated 1D ``mx.uint8`` affine group-64 payload using 100% vectorized MLX ops."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    arr = values if _is_mlx_array(values) else mx.array(values, dtype=mx.float32)
    flat = mx.reshape(arr.astype(mx.float32), (-1,))
    n = int(flat.size)
    if n == 0:
        return mx.zeros((0,), dtype=mx.uint8)

    qmax = 255.0 if bits == 8 else 15.0
    n_groups = (n + GROUP_SIZE - 1) // GROUP_SIZE
    padded_n = n_groups * GROUP_SIZE
    if padded_n > n:
        flat = mx.concatenate([flat, mx.zeros((padded_n - n,), dtype=mx.float32)], axis=0)
    grouped = flat.reshape((n_groups, GROUP_SIZE))

    mn = mx.min(grouped, axis=-1, keepdims=True)
    mx_v = mx.max(grouped, axis=-1, keepdims=True)
    bias_f16 = mx.clip(mn, -65504.0, 65504.0).astype(mx.float16)
    bias_f32 = bias_f16.astype(mx.float32)
    span = mx_v - bias_f32
    raw_scale = mx.where(span > 1e-8, span / qmax, 0.0)
    scale_f16_raw = mx.clip(raw_scale, -65504.0, 65504.0).astype(mx.float16)
    zero_mask = scale_f16_raw == 0.0
    scale_f16 = mx.where(zero_mask, mx.array(1.0, dtype=mx.float16), scale_f16_raw)
    scale_f32 = scale_f16.astype(mx.float32)

    q_raw = mx.clip(mx.round((grouped - bias_f32) / scale_f32), 0.0, qmax)
    q_u8 = mx.where(zero_mask, mx.zeros_like(q_raw), q_raw).astype(mx.uint8)

    header_f16 = mx.concatenate([scale_f16, bias_f16], axis=-1)  # [G, 2] float16
    header_u8 = header_f16.view(mx.uint8).reshape((n_groups, 4))

    if bits == 8:
        payload_u8 = mx.concatenate([header_u8, q_u8], axis=-1)
    else:
        mask_lo = mx.array(0x0F, dtype=mx.uint8)
        shift_4 = mx.array(4, dtype=mx.uint8)
        lo = mx.bitwise_and(q_u8[:, 0::2], mask_lo)
        hi = mx.left_shift(mx.bitwise_and(q_u8[:, 1::2], mask_lo), shift_4)
        packed = mx.bitwise_or(lo, hi)
        payload_u8 = mx.concatenate([header_u8, packed], axis=-1)

    return payload_u8.reshape((-1,))


def _dequantize_affine_g64_mlx_array(mx: Any, raw: bytes, num_elements: int, *, bits: int) -> Any:
    """Build unevaluated 1D ``mx.float32`` dequantized array using 100% vectorized MLX ops."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    n = int(num_elements)
    if n == 0:
        return mx.zeros((0,), dtype=mx.float32)

    n_groups = (n + GROUP_SIZE - 1) // GROUP_SIZE
    group_stride = (4 + GROUP_SIZE) if bits == 8 else (4 + GROUP_SIZE // 2)
    expected = n_groups * group_stride
    if len(raw) < expected:
        raise ValueError(f"truncated affine g64 payload: expected {expected} bytes, got {len(raw)}")

    raw_u8 = mx.array(memoryview(raw)[:expected], dtype=mx.uint8).reshape((n_groups, group_stride))
    header_f16 = raw_u8[:, :4].reshape((-1,)).view(mx.float16).reshape((n_groups, 2))
    scale = header_f16[:, 0:1].astype(mx.float32)
    bias = header_f16[:, 1:2].astype(mx.float32)
    code_bytes = raw_u8[:, 4:]

    if bits == 8:
        codes = code_bytes.astype(mx.float32)
    else:
        mask_lo = mx.array(0x0F, dtype=mx.uint8)
        shift_4 = mx.array(4, dtype=mx.uint8)
        lo = mx.bitwise_and(code_bytes, mask_lo).astype(mx.float32)
        hi = mx.right_shift(code_bytes, shift_4).astype(mx.float32)
        stacked = mx.stack([lo, hi], axis=-1)
        codes = stacked.reshape((n_groups, GROUP_SIZE))

    return (bias + codes * scale).reshape((-1,))[:n]


def quantize_affine_g64_mlx(values: Any, *, bits: int) -> bytes:
    """Lazy-MLX vectorized affine group-64 quantization matching the exact Python wire format."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    mx = _require_mlx()
    flat_u8 = _quantize_affine_g64_mlx_u8(mx, values, bits=bits)
    if int(flat_u8.size) == 0:
        return b""
    mx.eval(flat_u8)
    return bytes(memoryview(flat_u8))


def dequantize_affine_g64_mlx(raw: bytes, num_elements: int, *, bits: int) -> Any:
    """Lazy-MLX vectorized affine group-64 dequantization returning a 1D ``mx.float32`` array."""
    if bits not in (4, 8):
        raise ValueError(f"bits must be 4 or 8, got {bits}")
    mx = _require_mlx()
    recon = _dequantize_affine_g64_mlx_array(mx, raw, num_elements, bits=bits)
    mx.eval(recon)
    return recon


def _encode_flat_py(values: Sequence[float], precision: str) -> bytes:
    if precision == "fp16":
        buf = bytearray(len(values) * 2)
        for i, v in enumerate(values):
            clamped = max(-65504.0, min(65504.0, float(v)))
            struct.pack_into("<e", buf, i * 2, clamped)
        return bytes(buf)
    if precision == "bf16":
        return b"".join(_bf16_pack_scalar(v) for v in values)
    if precision == "q8_g64":
        return quantize_affine_g64_py(values, bits=8)
    if precision == "q4_g64":
        return quantize_affine_g64_py(values, bits=4)
    raise ValueError(f"Unsupported precision {precision!r}")


def _decode_flat_py(raw: bytes, num_elements: int, precision: str) -> list[float]:
    if precision == "fp16":
        return [float(struct.unpack_from("<e", raw, i * 2)[0]) for i in range(num_elements)]
    if precision == "bf16":
        return _bf16_unpack_bytes(raw, num_elements)
    if precision == "q8_g64":
        return dequantize_affine_g64_py(raw, num_elements, bits=8)
    if precision == "q4_g64":
        return dequantize_affine_g64_py(raw, num_elements, bits=4)
    raise ValueError(f"Unsupported precision {precision!r}")


def _encode_flat_mlx_u8(mx: Any, values: Any, precision: str) -> Any:
    arr = values if _is_mlx_array(values) else mx.array(values, dtype=mx.float32)
    flat = mx.reshape(arr.astype(mx.float32), (-1,))
    if precision == "fp16":
        return mx.clip(flat, -65504.0, 65504.0).astype(mx.float16).view(mx.uint8).reshape((-1,))
    if precision == "bf16":
        return flat.astype(mx.bfloat16).view(mx.uint8).reshape((-1,))
    if precision == "q8_g64":
        return _quantize_affine_g64_mlx_u8(mx, flat, bits=8)
    if precision == "q4_g64":
        return _quantize_affine_g64_mlx_u8(mx, flat, bits=4)
    raise ValueError(f"Unsupported precision {precision!r}")


def _encode_flat_mlx(values: Any, precision: str) -> bytes:
    mx = _require_mlx()
    u8 = _encode_flat_mlx_u8(mx, values, precision)
    if int(u8.size) == 0:
        return b""
    mx.eval(u8)
    return bytes(memoryview(u8))


def _decode_flat_mlx_array(mx: Any, raw: bytes, num_elements: int, precision: str) -> Any:
    n = int(num_elements)
    if n == 0:
        return mx.zeros((0,), dtype=mx.float32)
    if precision == "fp16":
        return mx.array(memoryview(raw)[: n * 2], dtype=mx.uint8).view(mx.float16).astype(mx.float32)
    if precision == "bf16":
        return mx.array(memoryview(raw)[: n * 2], dtype=mx.uint8).view(mx.bfloat16).astype(mx.float32)
    if precision == "q8_g64":
        return _dequantize_affine_g64_mlx_array(mx, raw, n, bits=8)
    if precision == "q4_g64":
        return _dequantize_affine_g64_mlx_array(mx, raw, n, bits=4)
    raise ValueError(f"Unsupported precision {precision!r}")


def _decode_flat_mlx(raw: bytes, num_elements: int, precision: str) -> Any:
    mx = _require_mlx()
    out = _decode_flat_mlx_array(mx, raw, num_elements, precision)
    mx.eval(out)
    return out


def _flatten_kv_tensor_mlx(tensor: Any, expected_heads: int, expected_dim: int) -> tuple[int, Any]:
    """Validate shape ``[T, H, D]`` and return ``(T, flat_mx_f32)`` with zero Python float loops."""
    mx = _require_mlx()
    if _is_mlx_array(tensor):
        arr = tensor
    else:
        if not isinstance(tensor, Sequence) or isinstance(tensor, (str, bytes)):
            raise TypeError(f"Expected 3D sequence or mlx.array, got {type(tensor).__name__!r}")
        if len(tensor) == 0:
            return 0, mx.zeros((0,), dtype=mx.float32)
        arr = mx.array(tensor, dtype=mx.float32)
    if arr.ndim != 3 or int(arr.shape[1]) != expected_heads or int(arr.shape[2]) != expected_dim:
        raise ValueError(
            f"Expected KV tensor shape [T, {expected_heads}, {expected_dim}], "
            f"got {tuple(arr.shape)}"
        )
    t_len = int(arr.shape[0])
    flat_arr = mx.reshape(arr.astype(mx.float32), (-1,))
    return t_len, flat_arr


def _flatten_kv_tensor(tensor: Any, expected_heads: int, expected_dim: int) -> tuple[int, list[float]]:
    """Validate shape ``[T, H, D]`` and return ``(T, flat_floats)``."""
    if _is_mlx_array(tensor):
        mx = importlib.import_module("mlx.core")
        if tensor.ndim != 3 or int(tensor.shape[1]) != expected_heads or int(tensor.shape[2]) != expected_dim:
            raise ValueError(
                f"Expected KV tensor shape [T, {expected_heads}, {expected_dim}], "
                f"got {tuple(tensor.shape)}"
            )
        t_len = int(tensor.shape[0])
        flat_arr = mx.reshape(tensor.astype(mx.float32), (-1,))
        mx.eval(flat_arr)
        return t_len, [float(v) for v in flat_arr.tolist()]

    if not isinstance(tensor, Sequence) or isinstance(tensor, (str, bytes)):
        raise TypeError(f"Expected 3D sequence or mlx.array, got {type(tensor).__name__!r}")
    t_len = len(tensor)
    flat: list[float] = []
    for tok_idx, tok_slice in enumerate(tensor):
        if len(tok_slice) != expected_heads:
            raise ValueError(
                f"Token {tok_idx}: expected {expected_heads} heads, got {len(tok_slice)}"
            )
        for h_idx, head_vec in enumerate(tok_slice):
            if len(head_vec) != expected_dim:
                raise ValueError(
                    f"Token {tok_idx} head {h_idx}: expected dim {expected_dim}, got {len(head_vec)}"
                )
            flat.extend(float(v) for v in head_vec)
    return t_len, flat


def _reshape_kv_py(flat: Sequence[float], num_tokens: int, num_heads: int, head_dim: int) -> list[list[list[float]]]:
    out: list[list[list[float]]] = []
    pos = 0
    for _ in range(num_tokens):
        tok_rows: list[list[float]] = []
        for _ in range(num_heads):
            tok_rows.append([float(v) for v in flat[pos : pos + head_dim]])
            pos += head_dim
        out.append(tok_rows)
    return out


# ---------------------------------------------------------------------------
# Telemetry & Round-Trip Reconstruction Accuracy
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class RoundTripMetrics:
    """Quantization round-trip error and compression summary."""

    precision: str
    num_elements: int
    max_abs_error: float
    mean_abs_error: float
    rmse: float
    relative_l2_error: float
    compression_ratio: float

    def as_dict(self) -> dict[str, Any]:
        return {
            "precision": self.precision,
            "num_elements": self.num_elements,
            "max_abs_error": round(self.max_abs_error, 8),
            "mean_abs_error": round(self.mean_abs_error, 8),
            "rmse": round(self.rmse, 8),
            "relative_l2_error": round(self.relative_l2_error, 8),
            "compression_ratio": round(self.compression_ratio, 6),
        }


def _flatten_any(obj: Any) -> list[float]:
    if _is_mlx_array(obj):
        mx = importlib.import_module("mlx.core")
        flat = mx.reshape(obj.astype(mx.float32), (-1,))
        mx.eval(flat)
        return [float(v) for v in flat.tolist()]
    if isinstance(obj, (list, tuple)):
        out: list[float] = []
        for item in obj:
            out.extend(_flatten_any(item))
        return out
    return [float(obj)]


def measure_roundtrip_error(
    original: Any,
    reconstructed: Any,
    *,
    precision: str = "q4_g64",
) -> RoundTripMetrics:
    """Measure max-abs, mean-abs, RMSE, and relative L2 reconstruction error."""
    orig_f = _flatten_any(original)
    rec_f = _flatten_any(reconstructed)
    if len(orig_f) != len(rec_f):
        raise ValueError(
            f"Length mismatch in measure_roundtrip_error: {len(orig_f)} vs {len(rec_f)}"
        )
    n = len(orig_f)
    if n == 0:
        return RoundTripMetrics(
            precision=precision,
            num_elements=0,
            max_abs_error=0.0,
            mean_abs_error=0.0,
            rmse=0.0,
            relative_l2_error=0.0,
            compression_ratio=1.0,
        )

    max_abs = 0.0
    abs_sum = 0.0
    sq_err_sum = 0.0
    sq_orig_sum = 0.0
    for a, b in zip(orig_f, rec_f, strict=True):
        diff = abs(a - b)
        if diff > max_abs:
            max_abs = diff
        abs_sum += diff
        sq_err_sum += diff * diff
        sq_orig_sum += a * a

    rmse = math.sqrt(sq_err_sum / n)
    rel_l2 = math.sqrt(sq_err_sum) / max(math.sqrt(sq_orig_sum), 1e-12)
    fp16_bytes = page_payload_bytes(n, "fp16")
    prec_bytes = page_payload_bytes(n, precision)
    ratio = (fp16_bytes / prec_bytes) if prec_bytes > 0 else 1.0

    return RoundTripMetrics(
        precision=precision,
        num_elements=n,
        max_abs_error=max_abs,
        mean_abs_error=abs_sum / n,
        rmse=rmse,
        relative_l2_error=rel_l2,
        compression_ratio=ratio,
    )


# ---------------------------------------------------------------------------
# Unified Mixed-Precision Virtual Page-Table KV Slab Allocator
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class SlabConfig:
    """Configuration for :class:`AllotropeKVSlab`."""

    num_layers: int = 1
    num_kv_heads: int = 4
    head_dim: int = 64
    page_tokens: int = 16
    arena_bytes: int | None = None
    max_fp16_pages: int = 64
    default_precision: str = "fp16"

    def __post_init__(self) -> None:
        if self.num_layers < 1:
            raise ValueError(f"num_layers must be >= 1, got {self.num_layers}")
        if self.num_kv_heads < 1:
            raise ValueError(f"num_kv_heads must be >= 1, got {self.num_kv_heads}")
        if self.head_dim < 1:
            raise ValueError(f"head_dim must be >= 1, got {self.head_dim}")
        if self.page_tokens < 1:
            raise ValueError(f"page_tokens must be >= 1, got {self.page_tokens}")
        if self.default_precision not in VALID_PRECISIONS:
            raise ValueError(
                f"default_precision must be one of {VALID_PRECISIONS}, got {self.default_precision!r}"
            )
        if self.arena_bytes is not None and self.arena_bytes <= 0:
            raise ValueError(f"arena_bytes must be > 0, got {self.arena_bytes}")
        if self.max_fp16_pages < 1:
            raise ValueError(f"max_fp16_pages must be >= 1, got {self.max_fp16_pages}")


@dataclass(frozen=True)
class PageTableEntry:
    """Virtual-to-physical mapping for one mixed-precision KV page inside the unified arena."""

    seq_id: str
    layer_idx: int
    logical_page_idx: int
    precision: str
    num_tokens: int
    chunk_ids: tuple[int, ...]
    k_byte_length: int
    v_byte_length: int

    @property
    def total_payload_bytes(self) -> int:
        return self.k_byte_length + self.v_byte_length

    def as_dict(self) -> dict[str, Any]:
        return {
            "seq_id": self.seq_id,
            "layer_idx": self.layer_idx,
            "logical_page_idx": self.logical_page_idx,
            "precision": self.precision,
            "num_tokens": self.num_tokens,
            "chunk_ids": list(self.chunk_ids),
            "k_byte_length": self.k_byte_length,
            "v_byte_length": self.v_byte_length,
        }


@dataclass(frozen=True)
class SlabTelemetry:
    """Live arena utilization, compression ratio, and allocator lifecycle metrics."""

    arena_bytes: int
    chunk_bytes: int
    total_chunks: int
    used_chunks: int
    free_chunks: int
    used_arena_bytes: int
    used_payload_bytes: int
    fp16_equivalent_bytes: int
    arena_compression_ratio: float
    payload_compression_ratio: float
    active_sequences: int
    active_pages: int
    page_counts_by_precision: dict[str, int]
    total_allocations: int
    total_evictions: int
    free_list_reuses: int
    total_demotions: int

    def as_dict(self) -> dict[str, Any]:
        return {
            "arena_bytes": self.arena_bytes,
            "chunk_bytes": self.chunk_bytes,
            "total_chunks": self.total_chunks,
            "used_chunks": self.used_chunks,
            "free_chunks": self.free_chunks,
            "used_arena_bytes": self.used_arena_bytes,
            "used_payload_bytes": self.used_payload_bytes,
            "fp16_equivalent_bytes": self.fp16_equivalent_bytes,
            "arena_compression_ratio": round(self.arena_compression_ratio, 6),
            "payload_compression_ratio": round(self.payload_compression_ratio, 6),
            "active_sequences": self.active_sequences,
            "active_pages": self.active_pages,
            "page_counts_by_precision": dict(self.page_counts_by_precision),
            "total_allocations": self.total_allocations,
            "total_evictions": self.total_evictions,
            "free_list_reuses": self.free_list_reuses,
            "total_demotions": self.total_demotions,
        }


class AllotropeKVSlab:
    """Unified single-arena virtual page-table KV cache with mixed-precision tiers.

    Stores K and V pages across ``fp16``, ``bf16``, ``q8_g64``, and ``q4_g64``
    inside one pre-allocated contiguous ``bytearray`` arena. Supports page
    allocation, incremental token append, precision demotion (releasing freed
    chunks back to the shared free-list), sequence truncation/eviction, and
    contiguous ``dense_view`` dequantization staging for attention.
    """

    def __init__(self, config: SlabConfig | None = None, **kwargs: Any) -> None:
        if config is None:
            config = SlabConfig(**kwargs)
        elif kwargs:
            raise ValueError("Pass either a SlabConfig instance or keyword arguments, not both")
        self._config = config
        self._elems_per_token_kv = config.num_kv_heads * config.head_dim
        self._full_page_elems_one = config.page_tokens * self._elems_per_token_kv

        # Each page stores K payload followed by V payload.
        q4_full_bytes = 2 * page_payload_bytes(self._full_page_elems_one, "q4_g64")
        self._chunk_bytes = _align_up(max(64, q4_full_bytes), 64)

        fp16_full_bytes = 2 * page_payload_bytes(self._full_page_elems_one, "fp16")
        fp16_chunks = max(1, math.ceil(fp16_full_bytes / self._chunk_bytes))

        if config.arena_bytes is not None:
            total_chunks = max(fp16_chunks, config.arena_bytes // self._chunk_bytes)
        else:
            total_chunks = config.max_fp16_pages * fp16_chunks

        self._total_chunks = int(total_chunks)
        self._arena = bytearray(self._total_chunks * self._chunk_bytes)
        # LIFO free-list initialized so chunk 0 is allocated first.
        self._free_chunks: list[int] = list(range(self._total_chunks - 1, -1, -1))
        self._ever_freed_chunks: set[int] = set()

        # Virtual page table: (seq_id, layer_idx) -> list[PageTableEntry]
        self._page_tables: dict[tuple[str, int], list[PageTableEntry]] = {}
        self._total_allocations = 0
        self._total_evictions = 0
        self._free_list_reuses = 0
        self._total_demotions = 0

    @property
    def config(self) -> SlabConfig:
        return self._config

    @property
    def arena_bytes(self) -> int:
        return len(self._arena)

    @property
    def chunk_bytes(self) -> int:
        return self._chunk_bytes

    def _validate_layer(self, layer_idx: int) -> int:
        li = int(layer_idx)
        if li < 0 or li >= self._config.num_layers:
            raise ValueError(
                f"layer_idx {li} out of range [0, {self._config.num_layers})"
            )
        return li

    def _chunks_needed(self, payload_bytes: int) -> int:
        return max(1, math.ceil(max(1, payload_bytes) / self._chunk_bytes))

    def _alloc_chunks(self, count: int) -> tuple[int, ...]:
        if len(self._free_chunks) < count:
            raise ActuatorRefusal(
                f"Allotrope KV slab arena exhausted: requested {count} chunk(s) "
                f"({count * self._chunk_bytes} bytes), only {len(self._free_chunks)} chunk(s) free.",
                code="out_of_memory",
                facts={
                    "requested_chunks": count,
                    "free_chunks": len(self._free_chunks),
                    "total_chunks": self._total_chunks,
                    "arena_bytes": len(self._arena),
                },
            )
        chosen: list[int] = []
        for _ in range(count):
            cid = self._free_chunks.pop()
            if cid in self._ever_freed_chunks:
                self._free_list_reuses += 1
            chosen.append(cid)
        self._total_allocations += 1
        return tuple(chosen)

    def _release_chunks(self, chunk_ids: Sequence[int]) -> None:
        for cid in reversed(chunk_ids):
            self._ever_freed_chunks.add(int(cid))
            self._free_chunks.append(int(cid))

    def _write_chunks(self, chunk_ids: Sequence[int], payload: bytes) -> None:
        cb = self._chunk_bytes
        remaining = len(payload)
        src_off = 0
        for cid in chunk_ids:
            dst_off = cid * cb
            take = min(cb, remaining)
            if take > 0:
                self._arena[dst_off : dst_off + take] = payload[src_off : src_off + take]
                src_off += take
                remaining -= take

    def _read_chunks(self, chunk_ids: Sequence[int], total_len: int) -> bytes:
        cb = self._chunk_bytes
        out = bytearray(total_len)
        dst_off = 0
        remaining = total_len
        for cid in chunk_ids:
            src_off = cid * cb
            take = min(cb, remaining)
            if take > 0:
                out[dst_off : dst_off + take] = self._arena[src_off : src_off + take]
                dst_off += take
                remaining -= take
        return bytes(out)

    def _store_page(
        self,
        seq_id: str,
        layer_idx: int,
        logical_page_idx: int,
        k_flat: Any,
        v_flat: Any,
        num_tokens: int,
        precision: str,
        *,
        use_mlx: bool = False,
        reuse_chunks: Sequence[int] | None = None,
    ) -> PageTableEntry:
        if precision not in VALID_PRECISIONS:
            raise ValueError(
                f"Unsupported precision {precision!r}; expected one of {VALID_PRECISIONS}"
            )
        if use_mlx:
            mx = _require_mlx()
            k_u8 = _encode_flat_mlx_u8(mx, k_flat, precision)
            v_u8 = _encode_flat_mlx_u8(mx, v_flat, precision)
            mx.eval(k_u8, v_u8)
            k_bytes = bytes(memoryview(k_u8)) if int(k_u8.size) > 0 else b""
            v_bytes = bytes(memoryview(v_u8)) if int(v_u8.size) > 0 else b""
        else:
            k_bytes = _encode_flat_py(k_flat, precision)
            v_bytes = _encode_flat_py(v_flat, precision)
        payload = k_bytes + v_bytes
        need = self._chunks_needed(len(payload))

        if reuse_chunks is not None:
            existing = list(reuse_chunks)
            if len(existing) == need:
                chunk_ids = tuple(existing)
            elif len(existing) > need:
                chunk_ids = tuple(existing[:need])
                self._release_chunks(existing[need:])
            else:
                extra = self._alloc_chunks(need - len(existing))
                chunk_ids = tuple(existing) + extra
        else:
            chunk_ids = self._alloc_chunks(need)

        self._write_chunks(chunk_ids, payload)
        return PageTableEntry(
            seq_id=seq_id,
            layer_idx=layer_idx,
            logical_page_idx=logical_page_idx,
            precision=precision,
            num_tokens=num_tokens,
            chunk_ids=chunk_ids,
            k_byte_length=len(k_bytes),
            v_byte_length=len(v_bytes),
        )

    def _load_page_flat_py(self, entry: PageTableEntry) -> tuple[list[float], list[float]]:
        raw = self._read_chunks(entry.chunk_ids, entry.total_payload_bytes)
        n_elems = entry.num_tokens * self._elems_per_token_kv
        k_raw = raw[: entry.k_byte_length]
        v_raw = raw[entry.k_byte_length : entry.total_payload_bytes]
        return (
            _decode_flat_py(k_raw, n_elems, entry.precision),
            _decode_flat_py(v_raw, n_elems, entry.precision),
        )

    def _load_page_flat_mlx(self, entry: PageTableEntry) -> tuple[Any, Any]:
        mx = _require_mlx()
        raw = self._read_chunks(entry.chunk_ids, entry.total_payload_bytes)
        n_elems = entry.num_tokens * self._elems_per_token_kv
        k_raw = raw[: entry.k_byte_length]
        v_raw = raw[entry.k_byte_length : entry.total_payload_bytes]
        k_arr = _decode_flat_mlx_array(mx, k_raw, n_elems, entry.precision)
        v_arr = _decode_flat_mlx_array(mx, v_raw, n_elems, entry.precision)
        mx.eval(k_arr, v_arr)
        return k_arr, v_arr

    def sequence_length(self, seq_id: str, *, layer_idx: int = 0) -> int:
        """Total cached tokens for ``(seq_id, layer_idx)``."""
        li = self._validate_layer(layer_idx)
        entries = self._page_tables.get((str(seq_id), li), ())
        return sum(e.num_tokens for e in entries)

    def page_table(self, seq_id: str, *, layer_idx: int = 0) -> tuple[PageTableEntry, ...]:
        """Return immutable virtual page-table entries for ``(seq_id, layer_idx)``."""
        li = self._validate_layer(layer_idx)
        return tuple(self._page_tables.get((str(seq_id), li), ()))

    def append(
        self,
        seq_id: str,
        k: Any,
        v: Any,
        *,
        layer_idx: int = 0,
        precision: str | None = None,
        use_mlx: bool = False,
    ) -> list[PageTableEntry]:
        """Atomically append ``k`` and ``v`` tensors of shape ``[T, num_kv_heads, head_dim]``.

        Calculates ALL required chunks (including any partial tail page expansion)
        and verifies arena capacity BEFORE mutating any page-table or arena state;
        if capacity is insufficient, raises :class:`ActuatorRefusal`
        (``code="out_of_memory"``) with zero tokens added.
        """
        sid = str(seq_id)
        li = self._validate_layer(layer_idx)
        prec = precision or self._config.default_precision
        if prec not in VALID_PRECISIONS:
            raise ValueError(f"Unsupported precision {prec!r}; expected one of {VALID_PRECISIONS}")
        mx: Any = None
        if use_mlx:
            mx = _require_mlx()
            t_k, k_flat = _flatten_kv_tensor_mlx(k, self._config.num_kv_heads, self._config.head_dim)
            t_v, v_flat = _flatten_kv_tensor_mlx(v, self._config.num_kv_heads, self._config.head_dim)
        else:
            t_k, k_flat = _flatten_kv_tensor(k, self._config.num_kv_heads, self._config.head_dim)
            t_v, v_flat = _flatten_kv_tensor(v, self._config.num_kv_heads, self._config.head_dim)
        if t_k != t_v:
            raise ValueError(f"K and V token lengths disagree: {t_k} vs {t_v}")
        if t_k == 0:
            return []

        ptok = self._config.page_tokens
        stride = self._elems_per_token_kv
        existing_table = self._page_tables.get((sid, li))

        # Upfront atomic capacity check BEFORE allocating or mutating any state!
        tok_rem = t_k
        net_extra_chunks = 0
        if existing_table and existing_table[-1].num_tokens < ptok:
            tail = existing_table[-1]
            room = ptok - tail.num_tokens
            take = min(room, tok_rem)
            new_tail_bytes = 2 * page_payload_bytes((tail.num_tokens + take) * stride, tail.precision)
            new_tail_chunks = self._chunks_needed(new_tail_bytes)
            if new_tail_chunks > len(tail.chunk_ids):
                net_extra_chunks += new_tail_chunks - len(tail.chunk_ids)
            tok_rem -= take
        while tok_rem > 0:
            take = min(ptok, tok_rem)
            page_bytes = 2 * page_payload_bytes(take * stride, prec)
            net_extra_chunks += self._chunks_needed(page_bytes)
            tok_rem -= take

        if len(self._free_chunks) < net_extra_chunks:
            raise ActuatorRefusal(
                f"Allotrope KV slab arena exhausted: append of {t_k} token(s) requires "
                f"{net_extra_chunks} additional chunk(s) ({net_extra_chunks * self._chunk_bytes} bytes), "
                f"only {len(self._free_chunks)} chunk(s) free.",
                code="out_of_memory",
                facts={
                    "requested_tokens": t_k,
                    "requested_chunks": net_extra_chunks,
                    "free_chunks": len(self._free_chunks),
                    "total_chunks": self._total_chunks,
                    "arena_bytes": len(self._arena),
                },
            )

        table = self._page_tables.setdefault((sid, li), [])
        touched: list[PageTableEntry] = []
        tok_cursor = 0

        # Fill existing partially-full tail page first if present.
        if table and table[-1].num_tokens < ptok:
            tail = table[-1]
            room = ptok - tail.num_tokens
            take = min(room, t_k - tok_cursor)
            sl_start = tok_cursor * stride
            sl_end = (tok_cursor + take) * stride
            if use_mlx:
                old_k, old_v = self._load_page_flat_mlx(tail)
                new_k = mx.concatenate([old_k, k_flat[sl_start:sl_end]], axis=0)
                new_v = mx.concatenate([old_v, v_flat[sl_start:sl_end]], axis=0)
            else:
                old_k, old_v = self._load_page_flat_py(tail)
                new_k = old_k + k_flat[sl_start:sl_end]
                new_v = old_v + v_flat[sl_start:sl_end]
            updated = self._store_page(
                sid,
                li,
                tail.logical_page_idx,
                new_k,
                new_v,
                tail.num_tokens + take,
                tail.precision,
                use_mlx=use_mlx,
                reuse_chunks=tail.chunk_ids,
            )
            table[-1] = updated
            touched.append(updated)
            tok_cursor += take

        # Allocate fresh pages for remaining tokens.
        while tok_cursor < t_k:
            take = min(ptok, t_k - tok_cursor)
            sl_start = tok_cursor * stride
            sl_end = (tok_cursor + take) * stride
            entry = self._store_page(
                sid,
                li,
                len(table),
                k_flat[sl_start:sl_end],
                v_flat[sl_start:sl_end],
                take,
                prec,
                use_mlx=use_mlx,
            )
            table.append(entry)
            touched.append(entry)
            tok_cursor += take

        return touched

    def demote_page(
        self,
        seq_id: str,
        logical_page_idx: int,
        target_precision: str,
        *,
        layer_idx: int = 0,
        use_mlx: bool = False,
    ) -> PageTableEntry:
        """Re-encode one page to ``target_precision``, releasing freed arena chunks."""
        sid = str(seq_id)
        li = self._validate_layer(layer_idx)
        if target_precision not in VALID_PRECISIONS:
            raise ValueError(
                f"Unsupported target_precision {target_precision!r}; expected one of {VALID_PRECISIONS}"
            )
        if use_mlx:
            _require_mlx()

        table = self._page_tables.get((sid, li))
        if not table or logical_page_idx < 0 or logical_page_idx >= len(table):
            raise IndexError(
                f"Logical page {logical_page_idx} not found for seq_id={sid!r}, layer={li}"
            )
        old_entry = table[logical_page_idx]
        if old_entry.precision == target_precision:
            return old_entry

        if use_mlx:
            k_flat, v_flat = self._load_page_flat_mlx(old_entry)
        else:
            k_flat, v_flat = self._load_page_flat_py(old_entry)
        new_entry = self._store_page(
            sid,
            li,
            old_entry.logical_page_idx,
            k_flat,
            v_flat,
            old_entry.num_tokens,
            target_precision,
            use_mlx=use_mlx,
            reuse_chunks=old_entry.chunk_ids,
        )
        table[logical_page_idx] = new_entry
        if _PREC_RANK[target_precision] > _PREC_RANK[old_entry.precision]:
            self._total_demotions += 1
        return new_entry

    def apply_tiering_policy(
        self,
        seq_id: str,
        *,
        layer_idx: int | None = None,
        sink_pages: int = 1,
        recent_window_pages: int = 2,
        mid_precision: str = "q8_g64",
        cold_precision: str = "q4_g64",
        mid_window_pages: int = 2,
        use_mlx: bool = False,
    ) -> list[PageTableEntry]:
        """Keep sink + recent window pages in ``fp16`` and demote older prefix pages.

        For a sequence of ``P`` pages on each targeted layer:
        - Pages ``[0, sink_pages)`` stay in ``fp16`` (attention sinks).
        - Pages ``[P - recent_window_pages, P)`` stay in ``fp16`` (active recency window).
        - Pages immediately before the recent window (up to ``mid_window_pages``)
          are demoted to ``mid_precision`` (default ``q8_g64``).
        - Older interior prefix pages between sinks and the mid band are demoted
          to ``cold_precision`` (default ``q4_g64``).
        """
        if sink_pages < 0 or recent_window_pages < 0 or mid_window_pages < 0:
            raise ValueError("sink_pages, recent_window_pages, and mid_window_pages must be >= 0")
        sid = str(seq_id)
        layers = (
            [self._validate_layer(layer_idx)]
            if layer_idx is not None
            else [li for (s, li) in sorted(self._page_tables) if s == sid]
        )
        demoted: list[PageTableEntry] = []

        for li in layers:
            table = self._page_tables.get((sid, li), [])
            n_pages = len(table)
            recent_start = max(sink_pages, n_pages - recent_window_pages)
            mid_start = max(sink_pages, recent_start - mid_window_pages)

            for p_idx in range(sink_pages, recent_start):
                entry = table[p_idx]
                target = cold_precision if p_idx < mid_start else mid_precision
                if _PREC_RANK[target] > _PREC_RANK[entry.precision]:
                    updated = self.demote_page(
                        sid,
                        p_idx,
                        target,
                        layer_idx=li,
                        use_mlx=use_mlx,
                    )
                    demoted.append(updated)
        return demoted

    def truncate_sequence(
        self,
        seq_id: str,
        new_token_len: int,
        *,
        layer_idx: int | None = None,
    ) -> int:
        """Roll back sequence length to ``new_token_len``, freeing trimmed tail pages."""
        sid = str(seq_id)
        target = max(0, int(new_token_len))
        layers = (
            [self._validate_layer(layer_idx)]
            if layer_idx is not None
            else [li for (s, li) in sorted(self._page_tables) if s == sid]
        )
        freed_pages = 0
        stride = self._elems_per_token_kv

        for li in layers:
            table = self._page_tables.get((sid, li))
            if not table:
                continue
            cur_len = sum(e.num_tokens for e in table)
            if target >= cur_len:
                continue
            if target == 0:
                for entry in table:
                    self._release_chunks(entry.chunk_ids)
                    self._total_evictions += 1
                    freed_pages += 1
                table.clear()
                continue

            kept_tokens = 0
            keep_idx = 0
            while keep_idx < len(table) and kept_tokens + table[keep_idx].num_tokens <= target:
                kept_tokens += table[keep_idx].num_tokens
                keep_idx += 1

            remainder = target - kept_tokens
            if remainder > 0 and keep_idx < len(table):
                # Trim the boundary page to exact `remainder` tokens.
                partial = table[keep_idx]
                k_flat, v_flat = self._load_page_flat_py(partial)
                trimmed_entry = self._store_page(
                    sid,
                    li,
                    partial.logical_page_idx,
                    k_flat[: remainder * stride],
                    v_flat[: remainder * stride],
                    remainder,
                    partial.precision,
                    reuse_chunks=partial.chunk_ids,
                )
                table[keep_idx] = trimmed_entry
                drop_from = keep_idx + 1
            else:
                drop_from = keep_idx

            for entry in table[drop_from:]:
                self._release_chunks(entry.chunk_ids)
                self._total_evictions += 1
                freed_pages += 1
            del table[drop_from:]

        return freed_pages

    def evict_page(self, seq_id: str, logical_page_idx: int, *, layer_idx: int = 0) -> None:
        """Evict one logical page and return its physical chunks to the shared free-list."""
        sid = str(seq_id)
        li = self._validate_layer(layer_idx)
        table = self._page_tables.get((sid, li))
        if not table or logical_page_idx < 0 or logical_page_idx >= len(table):
            raise IndexError(
                f"Logical page {logical_page_idx} not found for seq_id={sid!r}, layer={li}"
            )
        removed = table.pop(logical_page_idx)
        self._release_chunks(removed.chunk_ids)
        self._total_evictions += 1
        # Re-index subsequent logical pages cleanly.
        for idx in range(logical_page_idx, len(table)):
            e = table[idx]
            table[idx] = PageTableEntry(
                seq_id=e.seq_id,
                layer_idx=e.layer_idx,
                logical_page_idx=idx,
                precision=e.precision,
                num_tokens=e.num_tokens,
                chunk_ids=e.chunk_ids,
                k_byte_length=e.k_byte_length,
                v_byte_length=e.v_byte_length,
            )

    def evict_sequence(self, seq_id: str) -> int:
        """Evict all layers/pages belonging to ``seq_id`` and return freed page count."""
        sid = str(seq_id)
        keys = [key for key in list(self._page_tables) if key[0] == sid]
        freed_pages = 0
        for key in keys:
            entries = self._page_tables.pop(key)
            for entry in entries:
                self._release_chunks(entry.chunk_ids)
                self._total_evictions += 1
                freed_pages += 1
        return freed_pages

    def dense_view(
        self,
        seq_id: str,
        *,
        layer_idx: int = 0,
        as_mlx: bool = False,
        mlx_dtype: str = "fp32",
    ) -> tuple[Any, Any]:
        """Dequantize all mixed-precision pages into contiguous ``(K, V)`` for attention.

        Returns ``(K, V)`` of shape ``[seq_len, num_kv_heads, head_dim]`` as
        nested Python lists when ``as_mlx=False`` or contiguous ``mlx.core.array``
        tensors when ``as_mlx=True``.
        """
        sid = str(seq_id)
        li = self._validate_layer(layer_idx)
        table = self._page_tables.get((sid, li), ())
        heads = self._config.num_kv_heads
        dim = self._config.head_dim

        if as_mlx:
            mx = _require_mlx()
            target_dt = mx.float16 if mlx_dtype == "fp16" else (
                mx.bfloat16 if mlx_dtype == "bf16" else mx.float32
            )
            if not table:
                empty = mx.zeros((0, heads, dim), dtype=target_dt)
                mx.eval(empty)
                return empty, empty
            k_parts: list[Any] = []
            v_parts: list[Any] = []
            for entry in table:
                kf, vf = self._load_page_flat_mlx(entry)
                k_parts.append(kf.reshape((entry.num_tokens, heads, dim)))
                v_parts.append(vf.reshape((entry.num_tokens, heads, dim)))
            k_dense = mx.concatenate(k_parts, axis=0).astype(target_dt)
            v_dense = mx.concatenate(v_parts, axis=0).astype(target_dt)
            mx.eval(k_dense, v_dense)
            return k_dense, v_dense

        if not table:
            return [], []
        k_all: list[float] = []
        v_all: list[float] = []
        total_tokens = 0
        for entry in table:
            kf, vf = self._load_page_flat_py(entry)
            k_all.extend(kf)
            v_all.extend(vf)
            total_tokens += entry.num_tokens
        return (
            _reshape_kv_py(k_all, total_tokens, heads, dim),
            _reshape_kv_py(v_all, total_tokens, heads, dim),
        )

    def telemetry(self) -> SlabTelemetry:
        """Compute live arena usage, compression ratios, and page counts by precision."""
        used_chunks = self._total_chunks - len(self._free_chunks)
        used_arena = used_chunks * self._chunk_bytes
        used_payload = 0
        fp16_equiv = 0
        active_pages = 0
        active_seqs: set[str] = set()
        counts: dict[str, int] = {p: 0 for p in VALID_PRECISIONS}

        for (sid, _), entries in self._page_tables.items():
            if entries:
                active_seqs.add(sid)
            for entry in entries:
                active_pages += 1
                counts[entry.precision] = counts.get(entry.precision, 0) + 1
                used_payload += entry.total_payload_bytes
                fp16_equiv += 2 * page_payload_bytes(
                    entry.num_tokens * self._elems_per_token_kv, "fp16"
                )

        arena_ratio = (fp16_equiv / used_arena) if used_arena > 0 else 1.0
        payload_ratio = (fp16_equiv / used_payload) if used_payload > 0 else 1.0

        return SlabTelemetry(
            arena_bytes=len(self._arena),
            chunk_bytes=self._chunk_bytes,
            total_chunks=self._total_chunks,
            used_chunks=used_chunks,
            free_chunks=len(self._free_chunks),
            used_arena_bytes=used_arena,
            used_payload_bytes=used_payload,
            fp16_equivalent_bytes=fp16_equiv,
            arena_compression_ratio=arena_ratio,
            payload_compression_ratio=payload_ratio,
            active_sequences=len(active_seqs),
            active_pages=active_pages,
            page_counts_by_precision=counts,
            total_allocations=self._total_allocations,
            total_evictions=self._total_evictions,
            free_list_reuses=self._free_list_reuses,
            total_demotions=self._total_demotions,
        )
