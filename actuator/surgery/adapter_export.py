"""Dual export for directional surgery: reversible PEFT LoRA adapters and merged checkpoints.

- :func:`export_surgery_adapter`: writes standard PEFT LoRA tensors (``lora_A``, ``lora_B`` with
  ``lora_alpha == r`` so ``B @ A == DeltaW``) directly from closed-form low-rank ``factors``
  (zero SVD, ``<1s`` export for 8B+ models) or falls back to thin QR/SVD factorization when raw
  dense ``deltas`` are passed, writing ``adapter_model.safetensors`` + ``adapter_config.json`` +
  ``surgery.json``.
- :func:`export_surgery_merged`: saves a standalone Hugging Face checkpoint + tokenizer.
"""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal

__all__ = [
    "SURGERY_METADATA_SCHEMA",
    "export_surgery_adapter",
    "export_surgery_merged",
    "factor_delta_svd",
]

SURGERY_METADATA_SCHEMA = "actuator.surgery/v1"


def _thin_svd_truncated(mat: Any, r_cap: int) -> tuple[Any, Any, Any]:
    """Compute top-``q`` thin SVD using deterministic randomized subspace iteration on large mats."""
    import torch

    out_features, in_features = int(mat.shape[0]), int(mat.shape[1])
    min_dim = min(out_features, in_features)
    if min_dim <= 256 or r_cap * 4 >= min_dim:
        return torch.linalg.svd(mat, full_matrices=False)

    q = min(min_dim, r_cap + 16)
    gen = torch.Generator(device="cpu").manual_seed(0)
    if out_features <= in_features:
        omega = torch.randn((in_features, q), generator=gen, dtype=torch.float32).to(
            device=mat.device
        )
        q_basis, _ = torch.linalg.qr(mat @ omega, mode="reduced")
        for _ in range(2):
            z_basis, _ = torch.linalg.qr(mat.transpose(0, 1) @ q_basis, mode="reduced")
            q_basis, _ = torch.linalg.qr(mat @ z_basis, mode="reduced")
        small_b = q_basis.transpose(0, 1) @ mat
        u_small, s_vals, vh_mat = torch.linalg.svd(small_b, full_matrices=False)
        u_mat = q_basis @ u_small
        return u_mat, s_vals, vh_mat

    mat_t = mat.transpose(0, 1)
    omega = torch.randn((out_features, q), generator=gen, dtype=torch.float32).to(
        device=mat.device
    )
    q_basis, _ = torch.linalg.qr(mat_t @ omega, mode="reduced")
    for _ in range(2):
        z_basis, _ = torch.linalg.qr(mat @ q_basis, mode="reduced")
        q_basis, _ = torch.linalg.qr(mat_t @ z_basis, mode="reduced")
    small_b = q_basis.transpose(0, 1) @ mat_t
    u_small, s_vals, vh_small = torch.linalg.svd(small_b, full_matrices=False)
    v_mat = q_basis @ u_small
    u_mat = vh_small.transpose(0, 1)
    return u_mat, s_vals, v_mat.transpose(0, 1)


def _gram_frobenius_norm_sq(b_mat: Any, a_mat: Any) -> float:
    """Compute ``||B @ A||_F^2`` in ``O(r^2 * (out + in))`` without forming ``[out, in]``."""
    b_f64 = b_mat.detach().double()
    a_f64 = a_mat.detach().double()
    gram_b = b_f64.transpose(0, 1) @ b_f64
    gram_a = a_f64 @ a_f64.transpose(0, 1)
    val = float((gram_b * gram_a).sum().item())
    return max(0.0, val) if math.isfinite(val) else float("inf")


def _factor_cast_rel_error(
    lora_b: Any, lora_a: Any, b_cast: Any, a_cast: Any, *, eps: float = 1e-12
) -> tuple[float, float]:
    """Return ``(||B @ A||_F, ||B_cast @ A_cast - B @ A||_F / ||B @ A||_F)`` without dense matmul."""
    import torch

    base_norm_sq = _gram_frobenius_norm_sq(lora_b, lora_a)
    base_norm = math.sqrt(base_norm_sq) if math.isfinite(base_norm_sq) else float("inf")
    if base_norm <= eps or not math.isfinite(base_norm):
        return 0.0, 0.0

    if b_cast.dtype == torch.float32 and a_cast.dtype == torch.float32:
        return base_norm, 0.0

    b_c = b_cast.detach().float()
    a_c = a_cast.detach().float()
    b_ref = lora_b.detach().float().to(device=b_c.device)
    a_ref = lora_a.detach().float().to(device=a_c.device)
    diff_b = torch.cat([b_c - b_ref, b_ref], dim=1)
    diff_a = torch.cat([a_c, a_c - a_ref], dim=0)
    err_norm = math.sqrt(_gram_frobenius_norm_sq(diff_b, diff_a))
    return base_norm, err_norm / (base_norm + eps)


def _compress_explicit_factors(
    lora_b: Any,
    lora_a: Any,
    *,
    max_rank: int,
    tol: float,
    eps: float = 1e-12,
) -> tuple[Any, Any, int, float]:
    """Return ``(lora_A, lora_B, r, rel_err_f32)`` using zero SVD when ``r <= max_rank``."""
    import torch

    b_f32 = lora_b.detach().float()
    a_f32 = lora_a.detach().float()
    if b_f32.ndim != 2 or a_f32.ndim != 2:
        raise ValueError(
            f"Expected 2D factors (lora_B, lora_A), got shapes {tuple(b_f32.shape)} and "
            f"{tuple(a_f32.shape)}"
        )
    if int(b_f32.shape[1]) != int(a_f32.shape[0]):
        raise ValueError(
            f"Factor rank mismatch: lora_B has {b_f32.shape[1]} columns vs lora_A "
            f"{a_f32.shape[0]} rows"
        )
    rank_in = int(b_f32.shape[1])
    if rank_in < 1:
        raise ValueError("Explicit low-rank factors must have rank >= 1")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")

    if rank_in <= max_rank:
        return a_f32.contiguous(), b_f32.contiguous(), rank_in, 0.0

    # Thin QR compression when explicit factor rank exceeds max_rank (tiny [r, r] SVD only).
    q_b, r_b = torch.linalg.qr(b_f32, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_f32.transpose(0, 1), mode="reduced")
    core = r_b @ r_a.transpose(0, 1)
    u_c, s_c, vh_c = torch.linalg.svd(core, full_matrices=False)
    s_sq = s_c.square()
    total_sq = float(s_sq.sum().item())
    total_norm = math.sqrt(max(0.0, total_sq))
    r_cap = min(int(max_rank), int(s_c.numel()))
    cum_sq = torch.cumsum(s_sq, dim=0)
    chosen_r = r_cap
    for cand_r in range(1, r_cap + 1):
        tail_sq = max(0.0, total_sq - float(cum_sq[cand_r - 1].item()))
        if math.sqrt(tail_sq) / (total_norm + eps) <= tol:
            chosen_r = cand_r
            break
    sqrt_s = torch.sqrt(s_c[:chosen_r].clamp_min(0.0))
    new_b = ((q_b @ u_c[:, :chosen_r]) * sqrt_s.unsqueeze(0)).contiguous()
    new_a = (sqrt_s.unsqueeze(1) * (vh_c[:chosen_r, :] @ q_a.transpose(0, 1))).contiguous()
    tail_sq = max(0.0, total_sq - float(cum_sq[chosen_r - 1].item()))
    rel_err = math.sqrt(tail_sq) / (total_norm + eps)
    return new_a, new_b, chosen_r, rel_err


def factor_delta_svd(
    delta: Any,
    *,
    target_rank: int = 8,
    max_rank: int = 64,
    tol: float = 1e-4,
    eps: float = 1e-12,
) -> tuple[Any, Any, int, float]:
    """Factor 2D delta ``[out_features, in_features]`` into ``(lora_A, lora_B, r, rel_err)``.

    Starts from the smallest rank achieving ``sqrt(sum(S[r:]^2)) / ||DeltaW||_F <= tol`` (up to
    ``max_rank``) and splits singular values symmetrically so ``lora_B @ lora_A`` reconstructs
    ``delta`` cleanly with balanced conditioning.
    """
    import torch

    if delta.ndim != 2:
        raise ValueError(f"Expected 2D delta matrix, got shape {tuple(delta.shape)}")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    mat = delta.detach().float()
    out_features, in_features = int(mat.shape[0]), int(mat.shape[1])
    max_possible = min(out_features, in_features)
    r_cap = max(1, min(int(max_rank), max_possible))
    r_floor = max(1, min(int(target_rank), r_cap))

    total_sq = float(mat.square().sum().item())
    delta_norm = math.sqrt(max(0.0, total_sq)) if math.isfinite(total_sq) else float("inf")
    if delta_norm <= eps or not math.isfinite(delta_norm):
        lora_a = torch.zeros((1, in_features), dtype=torch.float32, device=mat.device)
        lora_b = torch.zeros((out_features, 1), dtype=torch.float32, device=mat.device)
        return lora_a, lora_b, 1, 0.0

    u_mat, s_vals, vh_mat = _thin_svd_truncated(mat, r_cap)

    # Exact Frobenius tail energy against ||mat||_F^2 for every candidate rank r in 1..r_cap.
    s_sq = s_vals.square()
    cum_sq = torch.cumsum(s_sq, dim=0)
    avail_r = min(r_cap, int(s_vals.numel()))

    chosen_r = avail_r
    for cand_r in range(1, avail_r + 1):
        tail_sq = max(0.0, total_sq - float(cum_sq[cand_r - 1].item()))
        tail_rel = math.sqrt(tail_sq) / (delta_norm + eps)
        if tail_rel <= tol:
            chosen_r = cand_r
            break
    else:
        chosen_r = max(min(r_floor, avail_r), avail_r)

    # Compute factors and verify actual matrix reconstruction error, promoting rank if numerical
    # rounding pushed error slightly over tol.
    while True:
        sqrt_s = torch.sqrt(s_vals[:chosen_r].clamp_min(0.0))
        lora_b = (u_mat[:, :chosen_r] * sqrt_s.unsqueeze(0)).contiguous()
        lora_a = (sqrt_s.unsqueeze(1) * vh_mat[:chosen_r, :]).contiguous()
        recon = lora_b @ lora_a
        rel_err = float((recon - mat).norm(p="fro").item() / (delta_norm + eps))
        if rel_err <= tol or chosen_r >= avail_r:
            break
        chosen_r = min(avail_r, max(chosen_r + 1, min(chosen_r * 2, avail_r)))

    return lora_a, lora_b, chosen_r, rel_err


def _resolve_storage_dtype(dtype: str | Any) -> Any:
    import torch

    if not isinstance(dtype, str):
        return dtype
    mapping = {
        "bf16": torch.bfloat16,
        "bfloat16": torch.bfloat16,
        "fp16": torch.float16,
        "float16": torch.float16,
        "fp32": torch.float32,
        "float32": torch.float32,
    }
    key = dtype.strip().lower()
    if key not in mapping:
        raise ActuatorRefusal(f"Unsupported adapter export dtype {dtype!r}.")
    return mapping[key]


def export_surgery_adapter(
    deltas: Mapping[str, Any] | None,
    base_model_id: str,
    out_dir: str | Path,
    *,
    factors: Mapping[str, tuple[Any, Any]] | None = None,
    target_rank: int = 8,
    max_rank: int = 64,
    tol: float = 1e-4,
    dtype: str | Any = "float32",
    fan_in_fan_out: bool = False,
    metadata: Mapping[str, Any] | None = None,
    tokenizer: Any = None,
) -> dict[str, Any]:
    """Export closed-form ``factors`` or dense ``deltas`` into a standard PEFT LoRA adapter.

    When explicit ``factors`` (mapping ``module_name -> (lora_B, lora_A)`` with shapes
    ``([out_features, r], [r, in_features])``) are provided, writes them directly with zero SVD.
    Otherwise falls back to thin QR/SVD factorization on ``deltas``. Every module uses
    ``alpha == r`` (via global ``r``/``lora_alpha`` plus per-module ``rank_pattern``/
    ``alpha_pattern`` whenever ranks differ across layers), so PEFT applies
    ``(alpha / r) * (lora_B @ lora_A) == lora_B @ lora_A == DeltaW`` identically.
    """
    from safetensors.torch import save_file

    from actuator.recipes.schema import hub_source

    use_explicit_factors = factors is not None
    if use_explicit_factors:
        if not factors:
            raise ActuatorRefusal("Cannot export a surgery adapter: factors mapping is empty.")
    elif not deltas:
        raise ActuatorRefusal("Cannot export a surgery adapter: deltas mapping is empty.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    storage_dtype = _resolve_storage_dtype(dtype)

    tensors: dict[str, Any] = {}
    ranks: dict[str, int] = {}
    rel_errors: dict[str, float] = {}
    exceeded_tol: list[str] = []

    if use_explicit_factors:
        assert factors is not None
        for name in sorted(factors):
            lora_b_raw, lora_a_raw = factors[name]
            lora_a, lora_b, chosen_r, rel_err_f32 = _compress_explicit_factors(
                lora_b_raw,
                lora_a_raw,
                max_rank=max_rank,
                tol=tol,
            )
            a_cast = lora_a.to(dtype=storage_dtype).contiguous().cpu()
            b_cast = lora_b.to(dtype=storage_dtype).contiguous().cpu()

            base_norm, rel_err_cast = _factor_cast_rel_error(lora_b, lora_a, b_cast, a_cast)
            if base_norm <= 1e-12:
                continue

            tensors[f"base_model.model.{name}.lora_A.weight"] = a_cast
            tensors[f"base_model.model.{name}.lora_B.weight"] = b_cast
            ranks[name] = chosen_r
            rel_errors[name] = max(rel_err_f32, rel_err_cast)
            if rel_errors[name] > tol:
                exceeded_tol.append(name)
    else:
        assert deltas is not None
        for name in sorted(deltas):
            delta = deltas[name]
            delta_f32 = delta.detach().float()
            if float(delta_f32.norm(p="fro").item()) <= 1e-12:
                continue

            lora_a, lora_b, chosen_r, rel_err_f32 = factor_delta_svd(
                delta_f32,
                target_rank=target_rank,
                max_rank=max_rank,
                tol=tol,
            )
            a_cast = lora_a.to(dtype=storage_dtype).contiguous().cpu()
            b_cast = lora_b.to(dtype=storage_dtype).contiguous().cpu()

            # Verify actual post-cast reconstruction error so low-precision rounding is reported honestly.
            delta_norm = float(delta_f32.norm(p="fro").item())
            cast_recon = b_cast.float() @ a_cast.float()
            rel_err = float(
                (cast_recon - delta_f32.cpu()).norm(p="fro").item() / (delta_norm + 1e-12)
            )

            tensors[f"base_model.model.{name}.lora_A.weight"] = a_cast
            tensors[f"base_model.model.{name}.lora_B.weight"] = b_cast
            ranks[name] = chosen_r
            rel_errors[name] = max(rel_err_f32, rel_err)
            if rel_errors[name] > tol:
                exceeded_tol.append(name)

    if not tensors:
        raise ActuatorRefusal(
            "All surgery weight deltas were effectively zero; no adapter weights were written."
        )

    rank_counts = Counter(ranks.values())
    default_rank = int(rank_counts.most_common(1)[0][0])
    rank_pattern = {name: r for name, r in sorted(ranks.items()) if r != default_rank}
    alpha_pattern = dict(rank_pattern)

    base_source, base_revision = hub_source(str(base_model_id))
    adapter_config: dict[str, Any] = {
        "peft_type": "LORA",
        "auto_mapping": None,
        "base_model_name_or_path": base_source,
        "revision": base_revision,
        "task_type": "CAUSAL_LM",
        "inference_mode": True,
        "r": default_rank,
        "lora_alpha": default_rank,
        "lora_dropout": 0.0,
        "bias": "none",
        "fan_in_fan_out": bool(fan_in_fan_out),
        "target_modules": sorted(ranks),
        "rank_pattern": rank_pattern,
        "alpha_pattern": alpha_pattern,
        "modules_to_save": None,
    }

    weights_path = out_path / "adapter_model.safetensors"
    config_path = out_path / "adapter_config.json"
    surgery_path = out_path / "surgery.json"

    save_file(tensors, str(weights_path), metadata={"format": "pt"})
    config_path.write_text(json.dumps(adapter_config, indent=2) + "\n", encoding="utf-8")

    max_err = max(rel_errors.values())
    mean_err = sum(rel_errors.values()) / len(rel_errors)
    extra_meta = dict(metadata or {})
    surgery_meta: dict[str, Any] = {
        "schema": SURGERY_METADATA_SCHEMA,
        "output": "adapter",
        "factorization": "closed_form" if use_explicit_factors else "svd",
        "base_model": str(base_model_id),
        "modules": len(ranks),
        "default_rank": default_rank,
        "min_rank": min(ranks.values()),
        "max_rank_used": max(ranks.values()),
        "max_rank_limit": int(max_rank),
        "tol": float(tol),
        "max_rel_error": round(max_err, 8),
        "mean_rel_error": round(mean_err, 8),
        "exceeded_tol_modules": exceeded_tol,
        "dtype": str(storage_dtype).replace("torch.", ""),
        "fan_in_fan_out": bool(fan_in_fan_out),
        **(
            {"norm_preserve_applied": bool(extra_meta["norm_preserve_applied"])}
            if "norm_preserve_applied" in extra_meta
            else {}
        ),
        "ranks": ranks,
        "extra": extra_meta,
    }
    surgery_path.write_text(json.dumps(surgery_meta, indent=2) + "\n", encoding="utf-8")

    written_files = [weights_path.name, config_path.name, surgery_path.name]
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_path))
        written_files = sorted(p.name for p in out_path.iterdir() if p.is_file())

    return {
        "adapter_dir": str(out_path),
        "factorization": "closed_form" if use_explicit_factors else "svd",
        "modules": len(ranks),
        "default_rank": default_rank,
        "max_rank_used": max(ranks.values()),
        "max_rel_error": max_err,
        "mean_rel_error": mean_err,
        "exceeded_tol": exceeded_tol,
        "files": written_files,
    }


def export_surgery_merged(
    model: Any,
    tokenizer: Any,
    out_dir: str | Path,
    *,
    metadata: Mapping[str, Any] | None = None,
) -> dict[str, Any]:
    """Save a full standalone Hugging Face checkpoint and tokenizer after surgery."""
    from actuator.adapters.loading import unquantized

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)

    clean_model = unquantized(model)
    clean_model.save_pretrained(str(out_path), safe_serialization=True)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_path))

    surgery_meta: dict[str, Any] = {
        "schema": SURGERY_METADATA_SCHEMA,
        "output": "merged",
        "extra": dict(metadata or {}),
    }
    (out_path / "surgery.json").write_text(
        json.dumps(surgery_meta, indent=2) + "\n", encoding="utf-8"
    )
    written_files = sorted(p.name for p in out_path.iterdir() if p.is_file())
    return {
        "model_dir": str(out_path),
        "files": written_files,
    }
