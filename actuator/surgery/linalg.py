"""Small shared SVD helpers for LoRA factors and weight deltas."""

from __future__ import annotations

from typing import Any


def lora_qr_svd(b_mat: Any, a_mat: Any, *, scale: float = 1.0, full: bool = True) -> Any:
    """SVD of ``scale * (B @ A)`` through reduced QR of the factors: ``(QB, QA, U, S, Vh)``.

    With ``full=False`` only the singular values.
    """
    import torch

    qb, rb = torch.linalg.qr(b_mat, mode="reduced")
    qa, ra = torch.linalg.qr(a_mat.T, mode="reduced")
    core = scale * (rb @ ra.T)
    if not full:
        return torch.linalg.svdvals(core)
    return (qb, qa, *torch.linalg.svd(core, full_matrices=False))


def top_svd(mat: Any, k: int) -> tuple[Any, Any, Any]:
    """The ``k`` leading ``(U, S, V)`` of a matrix; large ones use a seeded randomized SVD."""
    import torch

    small = min(mat.shape)
    if small <= 512 or 4 * k >= small:
        u, s, vh = torch.linalg.svd(mat, full_matrices=False)
        return u[:, :k], s[:k], vh[:k].T
    devices = [mat.device] if mat.device.type == "cuda" else []
    with torch.random.fork_rng(devices=devices):
        torch.manual_seed(0)
        u, s, v = torch.svd_lowrank(mat, q=min(small, max(k + 16, 2 * k)), niter=4)
    return u[:, :k], s[:k], v[:, :k]
