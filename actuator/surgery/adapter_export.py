"""Dual export for directional surgery: reversible PEFT LoRA adapters and merged checkpoints."""

from __future__ import annotations

import json
import math
from collections import Counter
from collections.abc import Mapping
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.surgery.targets import _validate_options, resolve_dtype

__all__ = [
    "SURGERY_METADATA_SCHEMA",
    "export_surgery_adapter",
    "export_surgery_merged",
    "factor_delta_svd",
]

SURGERY_METADATA_SCHEMA = "actuator.surgery/v1"

_EXPORT_ADAPTER_DEFAULTS: dict[str, Any] = {
    "target_rank": 8,
    "max_rank": 64,
    "tol": 1e-4,
    "dtype": "float32",
    "fan_in_fan_out": False,
}


def _thin_svd_truncated(mat: Any, r_cap: int) -> tuple[Any, Any, Any]:
    """Compute top-``q`` thin SVD using deterministic randomized subspace iteration on large mats."""
    import torch

    out_f = int(mat.shape[0])
    in_f = int(mat.shape[1])
    min_dim = min(out_f, in_f)
    if min_dim <= 256 or r_cap * 4 >= min_dim:
        return torch.linalg.svd(mat, full_matrices=False)

    q = min(min_dim, r_cap + 16)
    gen = torch.Generator(device="cpu").manual_seed(0)
    tall = out_f > in_f
    work = mat.transpose(0, 1) if tall else mat
    omega = torch.randn((int(work.shape[1]), q), generator=gen, dtype=torch.float32).to(
        device=mat.device
    )
    q_basis, _ = torch.linalg.qr(work @ omega, mode="reduced")
    for _ in range(2):
        z_basis, _ = torch.linalg.qr(work.transpose(0, 1) @ q_basis, mode="reduced")
        q_basis, _ = torch.linalg.qr(work @ z_basis, mode="reduced")
    u_small, s_vals, vh_small = torch.linalg.svd(
        q_basis.transpose(0, 1) @ work, full_matrices=False
    )
    u_work = q_basis @ u_small
    if tall:
        return vh_small.transpose(0, 1), s_vals, u_work.transpose(0, 1)
    return u_work, s_vals, vh_small


def _gram_frobenius_norm_sq(b_mat: Any, a_mat: Any) -> float:
    b64 = b_mat.detach().double()
    a64 = a_mat.detach().double()
    val = float(((b64.transpose(0, 1) @ b64) * (a64 @ a64.transpose(0, 1))).sum().item())
    return max(0.0, val) if math.isfinite(val) else float("inf")


def _factor_cast_rel_error(
    lora_b: Any, lora_a: Any, b_cast: Any, a_cast: Any, *, eps: float = 1e-12
) -> tuple[float, float]:
    import torch

    base_sq = _gram_frobenius_norm_sq(lora_b, lora_a)
    base_norm = math.sqrt(base_sq) if math.isfinite(base_sq) else float("inf")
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
    return base_norm, math.sqrt(_gram_frobenius_norm_sq(diff_b, diff_a)) / (base_norm + eps)


def _compress_explicit_factors(
    lora_b: Any, lora_a: Any, *, max_rank: int, tol: float, eps: float = 1e-12
) -> tuple[Any, Any, int, float]:
    import torch

    b_f32 = lora_b.detach().float()
    a_f32 = lora_a.detach().float()
    if b_f32.ndim != 2 or a_f32.ndim != 2:
        raise ValueError(
            (
                f"Expected 2D factors (lora_B, lora_A), got shapes {tuple(b_f32.shape)} and "
                f"{tuple(a_f32.shape)}"
            )
        )
    if int(b_f32.shape[1]) != int(a_f32.shape[0]):
        raise ValueError(
            (
                f"Factor rank mismatch: lora_B has {b_f32.shape[1]} columns vs lora_A "
                f"{a_f32.shape[0]} rows"
            )
        )
    rank_in = int(b_f32.shape[1])
    if rank_in < 1:
        raise ValueError("Explicit low-rank factors must have rank >= 1")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if rank_in <= max_rank:
        return a_f32.contiguous(), b_f32.contiguous(), rank_in, 0.0

    q_b, r_b = torch.linalg.qr(b_f32, mode="reduced")
    q_a, r_a = torch.linalg.qr(a_f32.transpose(0, 1), mode="reduced")
    u_c, s_c, vh_c = torch.linalg.svd(r_b @ r_a.transpose(0, 1), full_matrices=False)
    s_sq = s_c.square()
    total_sq = float(s_sq.sum().item())
    total_norm = math.sqrt(max(0.0, total_sq))
    r_cap = min(int(max_rank), int(s_c.numel()))
    cum_sq = torch.cumsum(s_sq, dim=0)
    chosen_r = next(
        (
            r
            for r in range(1, r_cap + 1)
            if math.sqrt(max(0.0, total_sq - float(cum_sq[r - 1].item()))) / (total_norm + eps)
            <= tol
        ),
        r_cap,
    )
    sqrt_s = torch.sqrt(s_c[:chosen_r].clamp_min(0.0))
    new_b = ((q_b @ u_c[:, :chosen_r]) * sqrt_s.unsqueeze(0)).contiguous()
    new_a = (sqrt_s.unsqueeze(1) * (vh_c[:chosen_r, :] @ q_a.transpose(0, 1))).contiguous()
    rel_err = math.sqrt(max(0.0, total_sq - float(cum_sq[chosen_r - 1].item()))) / (
        total_norm + eps
    )
    return new_a, new_b, chosen_r, rel_err


def factor_delta_svd(
    delta: Any,
    *,
    target_rank: int = 8,
    max_rank: int = 64,
    tol: float = 1e-4,
    eps: float = 1e-12,
) -> tuple[Any, Any, int, float]:
    """Factor 2D delta ``[out_features, in_features]`` into ``(lora_A, lora_B, r, rel_err)``."""
    import torch

    if delta.ndim != 2:
        raise ValueError(f"Expected 2D delta matrix, got shape {tuple(delta.shape)}")
    if max_rank < 1:
        raise ValueError(f"max_rank must be >= 1, got {max_rank}")
    if target_rank < 1:
        raise ValueError(f"target_rank must be >= 1, got {target_rank}")

    mat = delta.detach().float()
    out_f = int(mat.shape[0])
    in_f = int(mat.shape[1])
    r_cap = max(1, min(int(max_rank), min(out_f, in_f)))
    total_sq = float(mat.square().sum().item())
    delta_norm = math.sqrt(max(0.0, total_sq)) if math.isfinite(total_sq) else float("inf")
    if delta_norm <= eps or not math.isfinite(delta_norm):
        return (
            torch.zeros((1, in_f), dtype=torch.float32, device=mat.device),
            torch.zeros((out_f, 1), dtype=torch.float32, device=mat.device),
            1,
            0.0,
        )

    u_mat, s_vals, vh_mat = _thin_svd_truncated(mat, r_cap)
    cum_sq = torch.cumsum(s_vals.square(), dim=0)
    avail_r = min(r_cap, int(s_vals.numel()))
    chosen_r = next(
        (
            r
            for r in range(1, avail_r + 1)
            if math.sqrt(max(0.0, total_sq - float(cum_sq[r - 1].item()))) / (delta_norm + eps)
            <= tol
        ),
        avail_r,
    )

    while True:
        sqrt_s = torch.sqrt(s_vals[:chosen_r].clamp_min(0.0))
        lora_b = (u_mat[:, :chosen_r] * sqrt_s.unsqueeze(0)).contiguous()
        lora_a = (sqrt_s.unsqueeze(1) * vh_mat[:chosen_r, :]).contiguous()
        rel_err = float(((lora_b @ lora_a) - mat).norm(p="fro").item() / (delta_norm + eps))
        if rel_err <= tol or chosen_r >= avail_r:
            return lora_a, lora_b, chosen_r, rel_err
        chosen_r = min(avail_r, max(chosen_r + 1, min(chosen_r * 2, avail_r)))


def _pack_adapter_tensors(
    *,
    deltas: Mapping[str, Any] | None,
    factors: Mapping[str, tuple[Any, Any]] | None,
    storage_dtype: Any,
    target_rank: int,
    max_rank: int,
    tol: float,
) -> tuple[dict[str, Any], dict[str, int], dict[str, float], list[str]]:
    tensors: dict[str, Any] = {}
    ranks: dict[str, int] = {}
    rel_errors: dict[str, float] = {}
    exceeded: list[str] = []

    if factors is not None:
        for name in sorted(factors):
            lora_a, lora_b, chosen_r, err_f32 = _compress_explicit_factors(
                *factors[name], max_rank=max_rank, tol=tol
            )
            a_cast = lora_a.to(dtype=storage_dtype).contiguous().cpu()
            b_cast = lora_b.to(dtype=storage_dtype).contiguous().cpu()
            base_norm, err_cast = _factor_cast_rel_error(lora_b, lora_a, b_cast, a_cast)
            if base_norm <= 1e-12:
                continue
            tensors[f"base_model.model.{name}.lora_A.weight"] = a_cast
            tensors[f"base_model.model.{name}.lora_B.weight"] = b_cast
            ranks[name], rel_errors[name] = chosen_r, max(err_f32, err_cast)
            if rel_errors[name] > tol:
                exceeded.append(name)
    elif deltas is not None:
        for name in sorted(deltas):
            delta_f32 = deltas[name].detach().float()
            delta_norm = float(delta_f32.norm(p="fro").item())
            if delta_norm <= 1e-12:
                continue
            lora_a, lora_b, chosen_r, err_f32 = factor_delta_svd(
                delta_f32, target_rank=target_rank, max_rank=max_rank, tol=tol
            )
            a_cast = lora_a.to(dtype=storage_dtype).contiguous().cpu()
            b_cast = lora_b.to(dtype=storage_dtype).contiguous().cpu()
            err_cast = float(
                ((b_cast.float() @ a_cast.float()) - delta_f32.cpu()).norm(p="fro").item()
                / (delta_norm + 1e-12)
            )
            tensors[f"base_model.model.{name}.lora_A.weight"] = a_cast
            tensors[f"base_model.model.{name}.lora_B.weight"] = b_cast
            ranks[name], rel_errors[name] = chosen_r, max(err_f32, err_cast)
            if rel_errors[name] > tol:
                exceeded.append(name)
    return tensors, ranks, rel_errors, exceeded


def export_surgery_adapter(
    deltas: Mapping[str, Any] | None,
    base_model_id: str,
    out_dir: str | Path,
    *,
    factors: Mapping[str, tuple[Any, Any]] | None = None,
    metadata: Mapping[str, Any] | None = None,
    tokenizer: Any = None,
    **options: Any,
) -> dict[str, Any]:
    """Export closed-form ``factors`` or dense ``deltas`` into a standard PEFT LoRA adapter.

    Optional keyword arguments: ``target_rank``, ``max_rank``, ``tol``, ``dtype``, ``fan_in_fan_out``.
    """
    opts = _validate_options("export_surgery_adapter", options, _EXPORT_ADAPTER_DEFAULTS)
    from safetensors.torch import save_file

    from actuator.recipes.schema import hub_source

    use_factors = factors is not None
    if use_factors and not factors:
        raise ActuatorRefusal("Cannot export a surgery adapter: factors mapping is empty.")
    if not use_factors and not deltas:
        raise ActuatorRefusal("Cannot export a surgery adapter: deltas mapping is empty.")

    out_path = Path(out_dir)
    out_path.mkdir(parents=True, exist_ok=True)
    storage_dtype = resolve_dtype(opts["dtype"])
    tensors, ranks, rel_errors, exceeded = _pack_adapter_tensors(
        deltas=deltas,
        factors=factors,
        storage_dtype=storage_dtype,
        target_rank=opts["target_rank"],
        max_rank=opts["max_rank"],
        tol=opts["tol"],
    )
    if not tensors:
        raise ActuatorRefusal(
            "All surgery weight deltas were effectively zero; no adapter weights were written."
        )

    default_rank = int(Counter(ranks.values()).most_common(1)[0][0])
    rank_pattern = {name: r for name, r in sorted(ranks.items()) if r != default_rank}
    base_source, base_revision = hub_source(str(base_model_id))
    fan_in_fan_out = bool(opts["fan_in_fan_out"])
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
        "fan_in_fan_out": fan_in_fan_out,
        "target_modules": sorted(ranks),
        "rank_pattern": rank_pattern,
        "alpha_pattern": dict(rank_pattern),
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
        "factorization": "closed_form" if use_factors else "svd",
        "base_model": str(base_model_id),
        "modules": len(ranks),
        "default_rank": default_rank,
        "min_rank": min(ranks.values()),
        "max_rank_used": max(ranks.values()),
        "max_rank_limit": int(opts["max_rank"]),
        "tol": float(opts["tol"]),
        "max_rel_error": round(max_err, 8),
        "mean_rel_error": round(mean_err, 8),
        "exceeded_tol_modules": exceeded,
        "dtype": str(storage_dtype).replace("torch.", ""),
        "fan_in_fan_out": fan_in_fan_out,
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
        "factorization": "closed_form" if use_factors else "svd",
        "modules": len(ranks),
        "default_rank": default_rank,
        "max_rank_used": max(ranks.values()),
        "max_rel_error": max_err,
        "mean_rel_error": mean_err,
        "exceeded_tol": exceeded,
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
    unquantized(model).save_pretrained(str(out_path), safe_serialization=True)
    if tokenizer is not None and hasattr(tokenizer, "save_pretrained"):
        tokenizer.save_pretrained(str(out_path))
    surgery_meta = {
        "schema": SURGERY_METADATA_SCHEMA,
        "output": "merged",
        "extra": dict(metadata or {}),
    }
    (out_path / "surgery.json").write_text(
        json.dumps(surgery_meta, indent=2) + "\n", encoding="utf-8"
    )
    return {
        "model_dir": str(out_path),
        "files": sorted(p.name for p in out_path.iterdir() if p.is_file()),
    }
