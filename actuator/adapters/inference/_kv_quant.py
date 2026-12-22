"""Lazy Walsh-Hadamard / RHT transforms and 4-bit/3-bit KV quantization kernels.

Pure stdlib at import time; ``torch`` is imported lazily inside functions.
"""

from __future__ import annotations

import math
import threading
from typing import Any

# Max (1960) optimal uniform 8-level mid-riser Gaussian clip:
# delta* = 0.5860 * sigma -> outermost level = 3.5 * 0.5860 * sigma = 2.051 * sigma
_THREE_BIT_GAUSSIAN_RMS_CLIP = 2.051
_DEFAULT_RHT_SEED = 20261215
_WHITEN_STD_FLOOR = 0.05
_FP16_MAX = 65504.0
_FP16_DOT_Q_MAX_ABS = 1024.0
_MAX_TRANSFORM_CACHE_ENTRIES = 512

_TRANSFORM_LOCK = threading.Lock()
_HADAMARD_CACHE: dict[tuple[int, str, Any], tuple[Any, Any]] = {}
_RHT_CACHE: dict[tuple[int, int, str, int], tuple[Any, Any, Any]] = {}

_DEVICE_CAP_LOCK = threading.Lock()
_DEVICE_CAP_CACHE: dict[int, tuple[int, int]] = {}


def _coerce_int(value: Any) -> int:
    if isinstance(value, bool):
        raise TypeError(f"Expected integer token count, got bool {value!r}")
    if hasattr(value, "item"):
        value = value.item()
    return int(value)


def _is_power_of_two(n: int) -> bool:
    return n > 0 and (n & (n - 1)) == 0


def _next_power_of_two(n: int) -> int:
    return 1 if n <= 1 else (1 << (n - 1).bit_length())


def _use_fp16_dot(device: Any) -> bool:
    """Return True on pre-Ampere CUDA GPUs (SM < 8.0) lacking BF16 tensor cores."""
    import torch

    if device.type != "cuda" or getattr(torch.version, "hip", None) is not None:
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
        h = torch.cat([torch.cat([h, h], dim=1), torch.cat([h, -h], dim=1)], dim=0)
    h = (h / math.sqrt(float(dim))).to(dtype).contiguous()
    event = _record_cuda_event(device)
    with _TRANSFORM_LOCK:
        if len(_HADAMARD_CACHE) >= _MAX_TRANSFORM_CACHE_ENTRIES:
            _HADAMARD_CACHE.clear()
        _HADAMARD_CACHE[key] = (h, event)
    _sync_and_record_stream(device, None, h)
    return h


def _build_layer_rht_matrices(
    dim: int, layer_idx: int, device: Any, seed: int = _DEFAULT_RHT_SEED
) -> tuple[Any, Any]:
    """Build deterministic per-layer orthogonal RHT matrices ``(r_mat, r_mat_t)``."""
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
    d = (
        torch.randint(0, 2, (dim,), generator=gen, dtype=torch.int8).to(torch.float32) * 2.0 - 1.0
    ).to(device)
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
    """Per-token symmetric-around-7.5 4-bit quantization with half-split nibble packing."""
    import torch

    x_f32 = x.float()
    max_abs = x_f32.abs().amax(dim=-1)
    scale_fp16 = (max_abs.clamp_min(1e-8) / 7.5).clamp_max(_FP16_MAX).to(torch.float16)
    scale_eff = scale_fp16.float().clamp_min(1e-7)
    q = torch.clamp(torch.round(x_f32 / scale_eff.unsqueeze(-1) + 7.5), 0.0, 15.0).to(torch.uint8)
    half = x.shape[-1] // 2
    return (q[..., :half] | (q[..., half:] << 4)).contiguous(), scale_fp16.contiguous()


def dequantize_unpack_int4(packed: Any, scale: Any, out_dtype: Any = None) -> Any:
    """Exact reference dequantization for half-split 4-bit packed tensors."""
    import torch

    dtype = torch.float32 if out_dtype is None else out_dtype
    lo = (packed & 0x0F).to(torch.float32) - 7.5
    hi = ((packed >> 4) & 0x0F).to(torch.float32) - 7.5
    return (torch.cat([lo, hi], dim=-1) * scale.float().unsqueeze(-1)).to(dtype)


def quantize_pack_int3(x: Any) -> tuple[Any, Any]:
    """Per-token symmetric-around-3.5 3-bit quantization with exact 3.0 bits/val bit-plane packing."""
    import torch

    x_f32 = x.float()
    max_abs = x_f32.abs().amax(dim=-1)
    rms = torch.sqrt(torch.mean(x_f32 * x_f32, dim=-1).clamp_min(1e-12))
    clip = torch.minimum(max_abs, _THREE_BIT_GAUSSIAN_RMS_CLIP * rms).clamp_min(1e-8)
    scale_fp16 = (clip / 3.5).clamp_max(_FP16_MAX).to(torch.float16)
    scale_eff = scale_fp16.float().clamp_min(1e-7)
    q = torch.clamp(torch.round(x_f32 / scale_eff.unsqueeze(-1) + 3.5), 0.0, 7.0).to(torch.uint8)
    bytes_per_plane = x.shape[-1] // 8
    q_grp = q.view(*q.shape[:-1], bytes_per_plane, 8)
    weights = (1 << torch.arange(8, device=x.device, dtype=torch.int32)).view(1, 1, 1, 1, 8)
    p0 = (((q_grp & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    p1 = ((((q_grp >> 1) & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    p2 = ((((q_grp >> 2) & 1).to(torch.int32) * weights).sum(dim=-1)).to(torch.uint8)
    return torch.cat([p0, p1, p2], dim=-1).contiguous(), scale_fp16.contiguous()


def dequantize_unpack_int3(packed: Any, scale: Any, out_dtype: Any = None) -> Any:
    """Exact reference dequantization for 3-bit bit-plane packed tensors."""
    import torch

    dtype = torch.float32 if out_dtype is None else out_dtype
    bpp = packed.shape[-1] // 3
    p0 = packed[..., :bpp]
    p1 = packed[..., bpp : 2 * bpp]
    p2 = packed[..., 2 * bpp :]
    shifts = torch.arange(8, device=packed.device, dtype=torch.uint8)
    q = (
        ((p0.unsqueeze(-1) >> shifts) & 1)
        | (((p1.unsqueeze(-1) >> shifts) & 1) << 1)
        | (((p2.unsqueeze(-1) >> shifts) & 1) << 2)
    )
    x = (q.reshape(*packed.shape[:-1], bpp * 8).to(torch.float32) - 3.5) * scale.float().unsqueeze(
        -1
    )
    return x.to(dtype)
