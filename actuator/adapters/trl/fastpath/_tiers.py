"""How much GPU and host memory a tier may use, and which tensors share storage."""

from __future__ import annotations

import os
from typing import Any

import torch

from actuator.recipes.hardware.detect import host_free, host_memory, vram_limit_gib

GIB = 1024**3
MIB = 1024**2
_APPLIED: dict[int, int] = {}


def run_device(device: Any = None) -> torch.device:
    """``device``, by default the first GPU, or the CPU in a process without one."""
    wanted = torch.device("cuda:0" if device is None else device)
    if wanted.type == "cuda" and not torch.cuda.is_available():
        return torch.device("cpu")
    return wanted


def _card(device: Any) -> int | None:
    wanted = torch.device(device)
    index = wanted.index or 0
    here = wanted.type == "cuda" and torch.cuda.is_available()
    return index if here and index < torch.cuda.device_count() else None


def apply_vram_limit(vram_limit_gb: float | None, device: Any = 0) -> int | None:
    """Cap this process on ``device`` at the recipe's or ``ACTUATOR_VRAM_LIMIT_GB``'s GiB."""
    limit = vram_limit_gib(vram_limit_gb)
    if limit is None:
        raw = os.environ.get("ACTUATOR_VRAM_LIMIT_GB", "").strip()
        if raw.lower() not in ("", "none", "null", "off"):
            raise ValueError(
                f"Invalid ACTUATOR_VRAM_LIMIT_GB={raw!r}; expected a positive number of GiB."
            )
        return None
    cap = round(limit * GIB)
    card = _card(device)
    if card is not None:
        total = torch.cuda.mem_get_info(card)[1]
        cap = min(cap, total)
        torch.cuda.set_per_process_memory_fraction(max(0.01, cap / total), device=card)
        _APPLIED[card] = cap
    return cap


def vram_cap(device: Any, declared: int | None = None) -> int | None:
    """Bytes this process may hold on ``device``: declared, applied, or from the environment."""
    if declared is not None:
        return int(declared)
    limit = vram_limit_gib()
    fallback = None if limit is None else round(limit * GIB)
    return _APPLIED.get(torch.device(device).index or 0, fallback)


def free_vram(device: Any, cap: int | None = None) -> int:
    """Bytes still free on ``device`` for a process held to ``cap``; 0 without a GPU."""
    card = _card(device)
    if card is None:
        return 0
    free, total = torch.cuda.mem_get_info(card)
    if cap is None:
        return free
    return min(free, max(0, min(cap, total) - torch.cuda.memory_allocated(card)))


def vram_for_model(device: Any, declared: int | None, held: int = 0) -> int:
    """Bytes for weights and training on ``device``, ``held`` of which the model already has."""
    cap = vram_cap(device, declared)
    cap = None if cap is None else max(0, cap - cuda_context(cap))
    vram = free_vram(device, cap) + held
    return vram if cap is None else min(vram, cap)


def step_reserve(vram: int, *, floor_mib: int) -> int:
    """Bytes of a ``vram`` budget left to activations, gradients and fragmentation."""
    if vram >= 4 * GIB:
        return min(int(4.75 * GIB), max(int(2.25 * GIB), int(vram * 0.28)))
    if vram <= 0:
        return 0
    if floor_mib >= 256:
        return min(2 * GIB, max(256 * MIB, int(vram * 0.15)))
    return min(256 * MIB, max(floor_mib * MIB, vram // 16))


def cuda_context(cap: int | None) -> int:
    """Bytes the CUDA context itself takes out of a cap of 12 GiB or more."""
    return int(0.85 * GIB) if cap is not None and cap >= 12 * GIB else 0


def available_host_ram() -> int:
    return host_free() or host_memory() or 0


def usable_host_ram(available: int) -> int:
    """The share of ``available`` host memory that streamed layers may pin."""
    if available > 24 * GIB:
        return min(int(available * 0.50), available - 16 * GIB)
    return int(available * 0.55) if available > 0 else 16 * GIB


def align_up(value: int, step: int) -> int:
    return -(-value // step) * step


def storage_key(tensor: torch.Tensor) -> tuple[Any, ...] | None:
    """Equal for tensors over the same bytes; ``None`` for one that holds no bytes."""
    if tensor.is_meta or tensor.numel() == 0:
        return None
    start = tensor.untyped_storage().data_ptr()
    return (
        tensor.device,
        start,
        tensor.storage_offset(),
        tensor.shape,
        tensor.stride(),
        tensor.dtype,
    )
