"""Per-layer residual activation drift, and the spectrum of a LoRA adapter's updates."""

from __future__ import annotations

import contextlib
import logging
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import (
    collect_residual_activations,
    discover_decoder_layers,
    extract_lora_pairs,
    index_safetensors_dir,
    load_lora_tensors,
    resolve_lora_scale,
    strip_peft_prefix,
)
from actuator.recipes.traits import _read_json_dict
from actuator.surgery.linalg import lora_qr_svd, top_svd

_EPS = 1e-8
_LOG = logging.getLogger(__name__)


def _unavailable(reason: str, **extra: Any) -> dict[str, Any]:
    return {"available": False, "reason": reason, **extra}


def _prompt(row: Mapping[str, Any]) -> Any:
    from actuator.eval.heldout import prompt_text

    chat = row.get("messages") or row.get("prompt")
    if isinstance(chat, list):
        return chat
    return str(row["text"]) if "text" in row else prompt_text(row)


@dataclass
class LayerDrift:
    """How far each decoder layer's mean prompt activation moved from the base model's."""

    rows: Sequence[Mapping[str, Any]]
    max_length: int = 512
    device: str | None = None
    layers: int = 0
    base: dict[int, Any] = field(default_factory=dict)

    def _activations(self, model: Any, tok: Any, entries: Any) -> dict[int, Any]:
        prompts = list(filter(None, (_prompt(row) for row in self.rows)))
        return collect_residual_activations(
            model,
            tok,
            prompts,
            layer_entries=entries,
            token_position="mean_prompt",
            max_length=self.max_length,
            device=self.device,
        )

    def capture(self, model: Any, tok: Any, *, stays_loaded: bool) -> None:
        entries = discover_decoder_layers(model)
        self.layers = len(entries)
        self.base = self._activations(model, tok, entries)

    def compare(self, model: Any, tok: Any) -> dict[str, Any]:
        import torch

        entries = discover_decoder_layers(model)
        if not entries:
            return _unavailable("no text decoder layer stack discovered")
        if len(entries) != self.layers:
            return _unavailable(f"layer count differs ({self.layers} vs {len(entries)})")
        if not self.base:
            return _unavailable("no prompt sequences available for layer drift")
        trained = self._activations(model, tok, entries)
        out = []
        for i, name, _ in entries:
            if i not in self.base or i not in trained:
                continue
            b = self.base[i]
            t = trained[i]
            if b.shape != t.shape:
                return _unavailable(f"activation shape mismatch at layer {i}")
            norm = b.norm(dim=-1)
            shift = (t - b).norm(dim=-1) / (norm + _EPS)
            cosine = torch.clamp((b * t).sum(-1) / (norm * t.norm(dim=-1) + _EPS), -1.0, 1.0)
            out.append(
                {
                    "layer_index": i,
                    "layer_name": name,
                    "n_tokens": int(b.shape[0]),
                    "mean_cosine_similarity": round(float(cosine.mean()), 6),
                    "relative_l2_shift": round(float(shift.mean()), 6),
                    "max_prompt_relative_l2_shift": round(float(shift.max()), 6),
                }
            )
        if not out:
            return _unavailable("no decoder layers produced activations")
        shifts = [layer["relative_l2_shift"] for layer in out]
        cosines = [layer["mean_cosine_similarity"] for layer in out]
        shown = ("layer_index", "layer_name", "relative_l2_shift", "mean_cosine_similarity")
        top = sorted(out, key=lambda layer: layer["relative_l2_shift"], reverse=True)[:5]
        return {
            "available": True,
            "n_layers": len(out),
            "mean_relative_l2_shift": round(fmean(shifts), 6),
            "max_relative_l2_shift": max(shifts),
            "mean_cosine_similarity": round(fmean(cosines), 6),
            "min_cosine_similarity": min(cosines),
            "most_drifted_layers": [{k: layer[k] for k in shown} for layer in top],
            "layers": out,
        }


def effective_rank(singular_values: Sequence[float]) -> float:
    """``exp`` of the entropy of the normalized singular values."""
    total = math.fsum(singular_values)
    shares = [s / total for s in singular_values if s > 1e-12] if total > 1e-12 else []
    return math.exp(-math.fsum(p * math.log(p) for p in shares)) if shares else 0.0


def assess_forgetting_risk(modules: Sequence[Mapping[str, Any]], top_k: int) -> dict[str, Any]:
    """High when tuning put new leading directions, unlike any of the base's, into its weights."""
    counts = [
        (m["intruder_dimensions"], m["module"])
        for m in modules
        if m["intruder_dimensions"] is not None
    ]
    keys = ("total_intruder_dimensions", "mean_intruder_dimensions", "max_intruder_module")
    keys += ("high_forgetting_risk", "forgetting_risk_reason")
    if not counts:
        return dict.fromkeys(keys)
    total = sum(n for n, _ in counts)
    mean = total / len(counts)
    most, worst = max(counts, key=lambda c: c[0])
    high = mean >= 2.0 or most >= max(4, top_k // 4)
    where = f"mean {mean:.2f}/mod, worst {worst} {most}/{top_k}"
    reason = f"detected {total} intruder dims ({where})" if high else None
    named = {"module": worst, "intruder_dimensions": most}
    return dict(zip(keys, (total, round(mean, 4), named, high, reason), strict=True))


def _intruders(
    base: Any, b_mat: Any, a_mat: Any, scale: float, top_k: int, threshold: float
) -> tuple[float, int, float]:
    """``(base norm, intruder dimensions, smallest subspace cosine)`` (arXiv:2410.21228)."""
    import torch

    tuned = torch.addmm(base, b_mat.to(base.device), a_mat.to(base.device), alpha=scale)
    norm = float(base.norm())
    k = min(top_k, *base.shape)
    if k >= max(base.shape):
        return norm, 0, 1.0
    before = top_svd(base, k)
    after = top_svd(tuned, k)
    overlaps = [
        torch.linalg.norm(before[side].T @ after[side], dim=0).clamp(0.0, 1.0)
        for side, width in ((0, base.shape[0]), (2, base.shape[1]))
        if k < width
    ]
    cosines = torch.stack(overlaps).amin(0)
    return norm, int((cosines < threshold).sum()), round(float(cosines.min()), 6)


def _module_spectrum(
    name: str,
    pair: tuple[str, Any, Any],
    cfg: Mapping[str, Any],
    base: Any,
    opts: Mapping[str, Any],
) -> dict[str, Any]:
    import torch

    kind, *factors = pair
    if kind == "embedding":  # its delta is (B @ A).T
        factors = [m.T for m in reversed(factors)]
    a_mat, b_mat = (m.float() for m in factors)
    rank, alpha, scale = resolve_lora_scale(name, cfg, int(a_mat.shape[0]))
    values = [
        s for s in lora_qr_svd(b_mat, a_mat, scale=scale, full=False).tolist() if math.isfinite(s)
    ]
    norm = math.sqrt(math.fsum(s * s for s in values))
    ratio = intruders = cosine = None
    if base is not None and base.is_floating_point() and base.shape == (len(b_mat), a_mat.shape[1]):
        job = (b_mat, a_mat, scale, opts["top_k"], opts["threshold"])
        try:
            base_norm, intruders, cosine = _intruders(base.to(opts["device"]).float(), *job)
        except torch.OutOfMemoryError:
            _LOG.debug("CUDA OOM in LoRA intruder SVD; retrying CPU.")
            torch.cuda.empty_cache()
            base_norm, intruders, cosine = _intruders(base.float(), *job)
        ratio = round(norm / base_norm, 6) if base_norm > _EPS else None
    return {
        "module": name,
        "shape": [int(b_mat.shape[0]), int(a_mat.shape[1])],
        "rank": rank,
        "alpha": round(alpha, 6),
        "scale": round(scale, 6),
        "effective_rank": round(effective_rank(values), 4),
        "delta_frobenius": round(norm, 6),
        "frobenius_ratio": ratio,
        "top_singular_values": [round(s, 6) for s in values[: opts["top_k"]]],
        "intruder_dimensions": intruders,
        "min_subspace_cosine": cosine,
    }


def analyze_lora_spectrum(
    adapter_dir: Path,
    *,
    base_weights_dir: Path | None = None,
    top_k: int = 16,
    intruder_threshold: float = 0.5,
    device: str = "cpu",
) -> dict[str, Any]:
    if top_k < 1 or not 0.0 < intruder_threshold <= 1.0:
        raise ValueError(f"Invalid top_k={top_k} or intruder_threshold={intruder_threshold}")
    cfg = _read_json_dict(adapter_dir / "adapter_config.json")
    if cfg is None:
        raise ActuatorRefusal(f"{adapter_dir} has no readable adapter_config.json.")

    import torch
    from safetensors import safe_open

    tensors, source = load_lora_tensors(adapter_dir, framework="pt", allow_bin=False)
    pairs, _ = extract_lora_pairs(tensors, source=adapter_dir)
    device = device if device.startswith("cuda") else "cpu"
    opts = {"top_k": top_k, "threshold": intruder_threshold, "device": device}
    shards = index_safetensors_dir(base_weights_dir) if base_weights_dir else {}
    modules = []
    with contextlib.ExitStack() as stack, torch.inference_mode():
        handles: dict[Path, Any] = {}

        def base_weight(module: str) -> Any:
            name = strip_peft_prefix(module)
            other = name[6:] if name.startswith("model.") else f"model.{name}"
            for key in (f"{name}.weight", f"{other}.weight"):
                shard = shards.get(key)
                if shard is not None:
                    if shard not in handles:
                        handles[shard] = stack.enter_context(safe_open(str(shard), framework="pt"))
                    return handles[shard].get_tensor(key)
            return None

        for name, pair in sorted(pairs.items()):
            modules.append(_module_spectrum(name, pair, cfg, base_weight(name), opts))
    if not modules:
        found = {"adapter_dir": str(adapter_dir), "base_weights_available": bool(shards)}
        return _unavailable(f"no lora pairs in {source.name}", **found)
    ranks = [m["effective_rank"] for m in modules]
    norms = [m["delta_frobenius"] for m in modules]
    ratios = [m["frobenius_ratio"] for m in modules if m["frobenius_ratio"] is not None]
    risk = assess_forgetting_risk(modules, top_k)
    return {
        "available": True,
        "adapter_dir": str(adapter_dir),
        "base_weights_dir": str(base_weights_dir) if base_weights_dir else None,
        "base_weights_available": risk["total_intruder_dimensions"] is not None,
        "svd_device": device,
        "top_k": top_k,
        "intruder_threshold": float(intruder_threshold),
        "n_modules": len(modules),
        "nominal_rank": cfg.get("r"),
        "nominal_alpha": float(cfg["lora_alpha"]) if cfg.get("lora_alpha") is not None else None,
        "use_rslora": bool(cfg.get("use_rslora", False)),
        "mean_effective_rank": round(fmean(ranks), 4),
        "min_effective_rank": min(ranks),
        "max_effective_rank": max(ranks),
        "mean_delta_frobenius": round(fmean(norms), 6),
        "total_delta_frobenius": round(math.sqrt(math.fsum(n * n for n in norms)), 6),
        "mean_frobenius_ratio": round(fmean(ratios), 6) if ratios else None,
        **risk,
        "modules": modules,
    }
