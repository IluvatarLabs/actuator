"""Attaching, reading, and saving surgery's LoRA factors, and saving edited models."""

from __future__ import annotations

import math
from collections import Counter
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.modeling.probes import strip_peft_prefix
from actuator.surgery.linalg import lora_qr_svd

SURGERY_METADATA_SCHEMA = "actuator.surgery/v1"
_TOLERANCE = 1e-4

Factors = Mapping[str, tuple[Any, Any]]


def attach_loras(
    model: Any, names: Sequence[str], *, rank: int, alpha: float
) -> tuple[Any, dict[str, Any]]:
    """A trainable float32 LoRA on each named module: ``(PEFT model, {name: LoRA layer})``."""
    from peft import LoraConfig, get_peft_model

    from actuator.adapters.loading import _in_place

    config = LoraConfig(r=rank, lora_alpha=alpha, target_modules=list(names), bias="none")
    with _in_place(model):
        peft_model = get_peft_model(model, config)
    layers = {
        strip_peft_prefix(name): module
        for name, module in peft_model.named_modules()
        if hasattr(module, "lora_A")
    }
    for layer in layers.values():
        layer.lora_A["default"].float()
        layer.lora_B["default"].float()
    return peft_model, layers


def read_loras(layers: Mapping[str, Any]) -> dict[str, tuple[Any, Any]]:
    """``{module: (B, A)}`` with each layer's scaling folded into ``B``."""
    return {
        name: (
            layer.lora_B["default"].weight.detach().float() * layer.scaling["default"],
            layer.lora_A["default"].weight.detach().float(),
        )
        for name, layer in layers.items()
    }


def _within_rank(b_mat: Any, a_mat: Any, max_rank: int) -> tuple[Any, Any, float]:
    """``(B, A, relative error)`` with at most ``max_rank`` columns."""
    if b_mat.shape[1] <= max_rank:
        return b_mat, a_mat, 0.0
    qb, qa, u, s, vh = lora_qr_svd(b_mat, a_mat)
    dropped = s.square().flip(0).cumsum(0).flip(0).sqrt() / (s.norm() + 1e-12)
    small = int((dropped > _TOLERANCE).sum())  # the first rank whose dropped tail is negligible
    rank = max(1, min(small, max_rank))
    root = s[:rank].sqrt()
    error = float(dropped[rank]) if rank < len(s) else 0.0
    return (qb @ u[:, :rank]) * root, root.unsqueeze(1) * (vh[:rank] @ qa.T), error


def export_surgery_adapter(
    factors: Factors,
    base_model: str,
    out_dir: Path,
    *,
    max_rank: int = 64,
    fan_in_fan_out: bool = False,
    metadata: Mapping[str, Any],
    tokenizer: Any,
) -> dict[str, Any]:
    """Save ``factors`` as a standard PEFT LoRA adapter with a ``surgery.json`` record."""
    from safetensors.torch import save_file

    from actuator.adapters.loading import write_adapter_config

    tensors: dict[str, Any] = {}
    ranks: dict[str, int] = {}
    errors: dict[str, float] = {}
    for name, (given_b, given_a) in sorted(factors.items()):
        if not (given_b.isfinite().all() and given_a.isfinite().all()):
            raise ActuatorRefusal(f"The edit of {name} has NaN or infinite values; none was saved.")
        b_mat, a_mat, error = _within_rank(given_b.float(), given_a.float(), max_rank)
        if float(b_mat.norm() * a_mat.norm()) <= 1e-12:
            continue
        tensors[f"base_model.model.{name}.lora_A.weight"] = a_mat.contiguous().cpu()
        tensors[f"base_model.model.{name}.lora_B.weight"] = b_mat.contiguous().cpu()
        ranks[name] = int(b_mat.shape[1])
        errors[name] = error
    if not tensors:
        raise ActuatorRefusal(
            "All surgery weight deltas were effectively zero; no adapter written."
        )
    out_dir.mkdir(parents=True, exist_ok=True)
    rank = Counter(ranks.values()).most_common(1)[0][0]
    pattern = {name: r for name, r in ranks.items() if r != rank}
    write_adapter_config(
        out_dir,
        base_model,
        rank=rank,
        targets=ranks,
        fan_in_fan_out=fan_in_fan_out,
        rank_pattern=pattern,
        alpha_pattern=pattern,
    )
    save_file(tensors, str(out_dir / "adapter_model.safetensors"), metadata={"format": "pt"})
    info = {
        "factorization": "closed_form",
        "modules": len(ranks),
        "default_rank": rank,
        "max_rank_used": max(ranks.values()),
        "max_rel_error": round(max(errors.values()), 8),
        "mean_rel_error": round(math.fsum(errors.values()) / len(errors), 8),
    }
    exceeded = [name for name, error in errors.items() if error > _TOLERANCE]
    record = {
        "schema": SURGERY_METADATA_SCHEMA,
        "output": "adapter",
        "base_model": str(base_model),
        **info,
        "min_rank": min(ranks.values()),
        "max_rank_limit": max_rank,
        "tol": _TOLERANCE,
        "exceeded_tol_modules": exceeded,
        "dtype": "float32",
        "fan_in_fan_out": fan_in_fan_out,
        "ranks": ranks,
        "extra": dict(metadata),
    }
    if "norm_preserve_applied" in metadata:
        record["norm_preserve_applied"] = metadata["norm_preserve_applied"]
    if "heal" in metadata:
        record |= {
            k: metadata[k]
            for k in ("healed", "heal", "healing", "pre_heal_adapter_dir")
            if k in metadata
        }
    atomic_write_json(out_dir / "surgery.json", record)
    tokenizer.save_pretrained(str(out_dir))
    files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    return {"adapter_dir": str(out_dir), **info, "exceeded_tol": exceeded, "files": files}


def export_surgery_merged(
    model: Any, tokenizer: Any, out_dir: Path, *, metadata: Mapping[str, Any]
) -> dict[str, Any]:
    """Save the edited model as a standalone Hugging Face checkpoint."""
    from actuator.adapters.loading import unquantized

    out_dir.mkdir(parents=True, exist_ok=True)
    unquantized(model).save_pretrained(str(out_dir), safe_serialization=True)
    tokenizer.save_pretrained(str(out_dir))
    record = {"schema": SURGERY_METADATA_SCHEMA, "output": "merged", "extra": dict(metadata)}
    atomic_write_json(out_dir / "surgery.json", record)
    files = sorted(p.name for p in out_dir.iterdir() if p.is_file())
    return {"model_dir": str(out_dir), "files": files}
