"""Concept and persona steering: extraction, live forward-hook application, and weight baking."""

from __future__ import annotations

import contextlib
import json
import math
from collections.abc import Mapping, Sequence
from pathlib import Path
from typing import Any, Literal, Self

from actuator.errors import ActuatorRefusal
from actuator.surgery._steer_io import (
    DEFAULT_STEERING_NORM_FRACTION,
    MAX_STEERING_STRENGTH,
    MIN_STEERING_STRENGTH,
    STEERING_SCHEMA,
    SteeringArtifact,
    _content_token_mask,
    _resolve_steering_paths as _resolve_steering_paths,
    calibrate_steering_vector_scale,
    load_steering_artifact,
    parse_layer_spec,
    validate_steering_strength,
)
from actuator.surgery._steer_presets import (
    STEERING_PRESETS,
    _prompt_from_record as _prompt_from_record,
    load_contrast_prompts,
    resolve_steering_prompts,
)
from actuator.surgery.directions import extract_directions, format_prompt_for_model
from actuator.surgery.targets import (
    _detach_model_hooks,
    _file_sha256,
    _release_gpu_memory,
    _tokenizer_padding,
    _validate_options,
)

__all__ = [
    "DEFAULT_STEERING_NORM_FRACTION",
    "MAX_STEERING_STRENGTH",
    "MIN_STEERING_STRENGTH",
    "STEERING_PRESETS",
    "STEERING_SCHEMA",
    "SteeringArtifact",
    "SteeringHookManager",
    "bake_steering",
    "calibrate_steering_vector_scale",
    "compute_bake_input_projection",
    "extract_steering_artifact",
    "load_contrast_prompts",
    "load_steering_artifact",
    "parse_layer_spec",
    "resolve_steering_prompts",
    "validate_steering_strength",
]

_EXTRACT_STEER_DEFAULTS: dict[str, Any] = {
    "target_norm_fraction": DEFAULT_STEERING_NORM_FRACTION,
    "dtype": None,
    "device": None,
    "batch_size": 8,
    "max_length": 512,
    "token_position": "last_prompt",
    "trust_remote_code": False,
    "loaded_model": None,
    "loaded_tokenizer": None,
}
_BAKE_STEER_DEFAULTS: dict[str, Any] = {
    "dtype": None,
    "device": None,
    "calibration_prompts": None,
    "max_rank": 16,
    "batch_size": 8,
    "max_length": 256,
    "trust_remote_code": False,
    "loaded_model": None,
    "loaded_tokenizer": None,
}


def compute_bake_input_projection(mean_input: Any, *, eps: float = 1e-8) -> Any:
    """Compute minimum-norm rank-1 bake vector ``u = x_mean / (||x_mean||_2^2 + eps)``."""
    if hasattr(mean_input, "detach"):
        x = mean_input.detach().float()
        norm_sq = float((x * x).sum().item())
        if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
            raise ActuatorRefusal(
                "Calibration mean input has near-zero L2 norm; cannot compute rank-1 bake vector.",
                code="steering_invalid",
                facts={"mean_input_norm_sq": norm_sq},
            )
        return (x / (norm_sq + eps)).contiguous()
    vals = [float(v) for v in mean_input]
    norm_sq = sum(v * v for v in vals)
    if not math.isfinite(norm_sq) or norm_sq <= 1e-12:
        raise ActuatorRefusal(
            "Calibration mean input has near-zero L2 norm; cannot compute rank-1 bake vector.",
            code="steering_invalid",
            facts={"mean_input_norm_sq": norm_sq},
        )
    denom = norm_sq + float(eps)
    return [v / denom for v in vals]


def _select_auto_steering_layers(
    raw_norms: Mapping[int, float],
    num_layers: int,
    *,
    residual_norms: Mapping[int, float] | None = None,
) -> list[int]:
    lo = max(0, math.floor(0.25 * num_layers))
    hi = max(lo + 1, min(num_layers, math.ceil(0.85 * num_layers)))
    candidates = [idx for idx in range(lo, hi) if idx in raw_norms and raw_norms[idx] > 0.0]
    if not candidates:
        return parse_layer_spec("auto", num_layers)
    keep_k = max(1, min(6, max(1, num_layers // 4), len(candidates)))

    def _score(idx: int) -> float:
        raw = float(raw_norms[idx])
        rms = float(residual_norms.get(idx, 0.0)) if residual_norms else 0.0
        return raw / rms if (rms > 1e-8 and math.isfinite(rms)) else raw

    return sorted(sorted(candidates, key=_score, reverse=True)[:keep_k])


def _measure_layer_residual_norms(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    layer_entries: Sequence[tuple[int, str, Any]],
    batch_size: int = 8,
    max_length: int = 512,
    enable_thinking: bool = False,
) -> dict[int, float]:
    import torch

    from actuator.surgery.targets import input_device

    rendered = [
        format_prompt_for_model(tokenizer, p, enable_thinking=enable_thinking) for p in prompts
    ]
    norm_sums = {layer_idx: 0.0 for layer_idx, _, _ in layer_entries}
    tok_counts = {layer_idx: 0.0 for layer_idx, _, _ in layer_entries}
    current_mask: list[Any] = [None]
    handles: list[Any] = []

    def _make_hook(layer_idx: int) -> Any:
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            hidden = (
                output[0]
                if isinstance(output, tuple)
                else getattr(output, "last_hidden_state", output)
            )
            if hidden is None or hidden.ndim != 3:
                return
            mask = _content_token_mask(current_mask[0].to(device=hidden.device)).float()
            norm_sums[layer_idx] += float(
                (hidden.detach().float().norm(dim=-1) * mask).sum().item()
            )
            tok_counts[layer_idx] += float(mask.sum().item())

        return _hook

    dev = input_device(model)
    with _tokenizer_padding(tokenizer, side="right", model=model):
        try:
            for layer_idx, _, layer_mod in layer_entries:
                handles.append(layer_mod.register_forward_hook(_make_hook(layer_idx)))
            with torch.inference_mode():
                for start in range(0, len(rendered), max(1, batch_size)):
                    encoded = tokenizer(
                        rendered[start : start + max(1, batch_size)],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    input_ids = encoded["input_ids"].to(dev)
                    attn_mask = encoded.get("attention_mask")
                    attn_mask = (
                        torch.ones_like(input_ids) if attn_mask is None else attn_mask.to(dev)
                    )
                    current_mask[0] = attn_mask
                    model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    del input_ids, attn_mask
        finally:
            for handle in handles:
                handle.remove()
            current_mask[0] = None
    return {li: norm_sums[li] / tok_counts[li] for li in norm_sums if tok_counts[li] > 0.0}


def extract_steering_artifact(
    model_id_or_path: str | Path,
    out_dir: str | Path,
    *,
    preset: str | None = None,
    pos_path: str | Path | None = None,
    neg_path: str | Path | None = None,
    layers: str | Sequence[int] | None = "auto",
    strength: float = 1.0,
    **options: Any,
) -> SteeringArtifact:
    """Extract residual-norm-calibrated steering vectors and save ``steering.safetensors`` + ``steering.json``."""
    opts = _validate_options("extract_steering_artifact", options, _EXTRACT_STEER_DEFAULTS)
    from safetensors.torch import save_file

    from actuator.surgery.targets import (
        check_not_quantized,
        discover_decoder_layers,
        load_surgery_model,
    )

    valid_strength = validate_steering_strength(strength)
    target_frac = float(opts["target_norm_fraction"])
    if not math.isfinite(target_frac) or target_frac <= 0.0:
        raise ActuatorRefusal(
            f"target_norm_fraction must be finite and > 0, got {target_frac!r}.",
            code="steering_invalid",
            facts={"target_norm_fraction": target_frac},
        )
    pos_prompts, neg_prompts, resolved_preset = resolve_steering_prompts(
        preset=preset, pos_path=pos_path, neg_path=neg_path
    )

    owns_model = opts["loaded_model"] is None or opts["loaded_tokenizer"] is None
    model = tokenizer = all_layers = bundle = None
    try:
        if not owns_model:
            check_not_quantized(opts["loaded_model"], model_id=str(model_id_or_path))
            model = opts["loaded_model"]
            tokenizer = opts["loaded_tokenizer"]
            model_str = str(model_id_or_path)
        else:
            model, tokenizer, model_str = load_surgery_model(
                model_id_or_path,
                dtype=opts["dtype"],
                device=opts["device"],
                trust_remote_code=opts["trust_remote_code"],
            )
        bundle = extract_directions(
            model,
            tokenizer,
            pos_prompts,
            neg_prompts,
            rank=1,
            token_position=opts["token_position"],
            batch_size=opts["batch_size"],
            max_length=opts["max_length"],
        )
        all_layers = discover_decoder_layers(model)
        all_res_norms = _measure_layer_residual_norms(
            model,
            tokenizer,
            list(pos_prompts) + list(neg_prompts),
            layer_entries=all_layers,
            batch_size=opts["batch_size"],
            max_length=opts["max_length"],
        )
        selected = (
            _select_auto_steering_layers(
                bundle.raw_norms, bundle.num_layers, residual_norms=all_res_norms
            )
            if (layers is None or (isinstance(layers, str) and layers.strip().lower() == "auto"))
            else parse_layer_spec(layers, bundle.num_layers)
        )
        k_layers = max(1, len(selected))
        tensors: dict[str, Any] = {}
        vectors: dict[int, Any] = {}
        norms: dict[int, float] = {}
        raw_norms: dict[int, float] = {}
        layer_res_norms: dict[int, float] = {}
        for layer_idx in selected:
            diff_vec = bundle.mean_diffs.get(layer_idx)
            if diff_vec is None:
                continue
            diff_f = diff_vec.detach().float()
            raw_norm = float(diff_f.norm().item())
            if not math.isfinite(raw_norm) or raw_norm <= 1e-8:
                continue
            rms_l = float(all_res_norms.get(layer_idx, 0.0))
            if not math.isfinite(rms_l) or rms_l <= 1e-8:
                rms_l = raw_norm
            vec = (
                (
                    (diff_f / raw_norm)
                    * calibrate_steering_vector_scale(
                        rms_l, k_layers, target_norm_fraction=target_frac
                    )
                )
                .contiguous()
                .cpu()
            )
            tensors[f"layer.{layer_idx}"] = vec
            vectors[layer_idx] = vec
            norms[layer_idx] = float(vec.norm().item())
            raw_norms[layer_idx] = raw_norm
            layer_res_norms[layer_idx] = rms_l

        if not vectors:
            raise ActuatorRefusal(
                "No steering vectors could be extracted for the requested layers.",
                code="steering_invalid",
                facts={"layers": selected},
            )
        out_path = Path(out_dir)
        out_path.mkdir(parents=True, exist_ok=True)
        weights_file = out_path / "steering.safetensors"
        save_file(tensors, str(weights_file), metadata={"format": "pt", "schema": STEERING_SCHEMA})
        artifact = SteeringArtifact(
            schema=STEERING_SCHEMA,
            model=model_str,
            hidden_size=bundle.hidden_size,
            layers=tuple(sorted(vectors)),
            vectors=vectors,
            norms=norms,
            default_strength=valid_strength,
            preset=resolved_preset,
            sha256=_file_sha256(weights_file),
            artifact_dir=out_path,
            raw_norms=raw_norms,
            layer_residual_norms=layer_res_norms,
            target_norm_fraction=target_frac,
        )
        (out_path / "steering.json").write_text(
            json.dumps(artifact.as_metadata(), indent=2) + "\n", encoding="utf-8"
        )
        return artifact
    finally:
        all_layers = bundle = None
        if owns_model:
            _detach_model_hooks(model)
            model = tokenizer = None
            _release_gpu_memory()


class SteeringHookManager:
    """Lightweight PyTorch forward-hook context manager for live residual-stream steering."""

    def __init__(
        self, model: Any, artifact: SteeringArtifact | str | Path, *, strength: float | None = None
    ) -> None:
        from actuator.surgery.targets import discover_decoder_layers, infer_hidden_size

        self.model = model
        layers = discover_decoder_layers(model)
        hidden_size = infer_hidden_size(model, [mod for _, _, mod in layers])
        if isinstance(artifact, SteeringArtifact):
            if artifact.hidden_size != hidden_size:
                raise ActuatorRefusal(
                    (
                        f"Steering artifact hidden_size ({artifact.hidden_size}) does not "
                        f"match model hidden_size ({hidden_size})."
                    ),
                    code="steering_invalid",
                    facts={
                        "artifact_hidden_size": artifact.hidden_size,
                        "model_hidden_size": hidden_size,
                    },
                )
            self.artifact = artifact
        else:
            self.artifact = load_steering_artifact(artifact, expected_hidden_size=hidden_size)
        self._strength = validate_steering_strength(
            self.artifact.default_strength if strength is None else strength
        )
        layer_map = {idx: mod for idx, _, mod in layers}
        missing = [idx for idx in self.artifact.layers if idx not in layer_map]
        if missing:
            raise ActuatorRefusal(
                (
                    f"Steering artifact targets layer(s) {missing}, but loaded model only has "
                    f"{len(layers)} decoder layers (0..{len(layers) - 1})."
                ),
                code="steering_invalid",
                facts={"missing_layers": missing, "num_layers": len(layers)},
            )
        self._layer_map = layer_map
        self._handles = []
        self._cached = {}

    @property
    def strength(self) -> float:
        return self._strength

    def set_strength(self, strength: float) -> float:
        self._strength = validate_steering_strength(strength)
        return self._strength

    def _vector_for(self, layer_idx: int, device: Any, dtype: Any) -> Any:
        key = (layer_idx, str(device), dtype)
        if key not in self._cached:
            self._cached[key] = (
                self.artifact.vectors[layer_idx].to(device=device, dtype=dtype).reshape(-1)
            )
        return self._cached[key]

    def attach(self) -> Self:
        if self._handles:
            return self
        try:
            for layer_idx in self.artifact.layers:

                def _make_hook(idx: int) -> Any:
                    def _hook(_mod: Any, _inp: Any, output: Any) -> Any:
                        scale = self._strength
                        if scale == 0.0:
                            return output
                        if isinstance(output, tuple):
                            return (
                                output[0]
                                + scale * self._vector_for(idx, output[0].device, output[0].dtype),
                                *output[1:],
                            )
                        return output + scale * self._vector_for(idx, output.device, output.dtype)

                    return _hook

                self._handles.append(
                    self._layer_map[layer_idx].register_forward_hook(_make_hook(layer_idx))
                )
        except Exception:
            self.detach()
            raise
        return self

    def detach(self) -> None:
        for handle in self._handles:
            handle.remove()
        self._handles.clear()
        self._cached.clear()

    def __enter__(self) -> Self:
        return self.attach()

    def __exit__(self, *args: object) -> None:
        self.detach()


def _default_bake_calibration_prompts() -> list[str]:
    with contextlib.suppress(ImportError, OSError, ValueError, ActuatorRefusal):
        from actuator.probes import load_pack

        pack = load_pack("refusals")
        if pack.harmless:
            return list(pack.harmless[:24])
    return [pair[0] for pair in STEERING_PRESETS["concise"]]


def _select_bake_targets(targets: Sequence[Any], layer_indices: Sequence[int]) -> dict[int, Any]:
    by_layer: dict[int, list[Any]] = {}
    wanted = set(layer_indices)
    for target in targets:
        if target.layer_idx in wanted:
            by_layer.setdefault(target.layer_idx, []).append(target)
    chosen: dict[int, Any] = {}
    for layer_idx in sorted(wanted):
        cands = by_layer.get(layer_idx, [])
        if not cands:
            raise ActuatorRefusal(
                (
                    f"Cannot bake steering at layer {layer_idx}: no residual-writing linear "
                    "target was discovered in that layer."
                ),
                code="steering_invalid",
                facts={"layer": layer_idx},
            )
        mlp_cands = [c for c in cands if c.component == "mlp"]
        if len(mlp_cands) == 1:
            chosen[layer_idx] = mlp_cands[0]
        else:
            attn_cands = [c for c in cands if c.component == "attn"]
            chosen[layer_idx] = attn_cands[-1] if attn_cands else mlp_cands[-1]
    return chosen


def _collect_bake_inputs(
    model: Any,
    tokenizer: Any,
    bake_targets: Mapping[int, Any],
    prompts: Sequence[str],
    *,
    batch_size: int,
    max_length: int,
) -> tuple[dict[int, Any], dict[int, float], dict[int, int], dict[int, list[Any]]]:
    import torch

    from actuator.surgery.targets import input_device

    rendered = [format_prompt_for_model(tokenizer, p, enable_thinking=False) for p in prompts]
    sum_inputs: dict[int, Any] = {}
    sum_norm_sq = {li: 0.0 for li in bake_targets}
    token_counts = {li: 0 for li in bake_targets}
    prompt_means: dict[int, list[Any]] = {li: [] for li in bake_targets}
    current_mask: list[Any] = [None]
    handles: list[Any] = []

    def _make_pre_hook(idx: int) -> Any:
        def _pre_hook(_mod: Any, args: tuple[Any, ...]) -> None:
            if not args or args[0] is None or args[0].ndim != 3:
                return
            x = args[0]
            w = _content_token_mask(current_mask[0].to(device=x.device)).float()
            tok_n = int(w.sum().item())
            if tok_n <= 0:
                return
            x_f64 = x.detach().to(dtype=torch.float64)
            w_f64 = w.to(dtype=torch.float64)
            batch_sum = (x_f64 * w_f64.unsqueeze(-1)).sum(dim=(0, 1)).cpu()
            sum_inputs[idx] = batch_sum if idx not in sum_inputs else (sum_inputs[idx] + batch_sum)
            sum_norm_sq[idx] += float(((x_f64 * x_f64).sum(dim=-1) * w_f64).sum().item())
            token_counts[idx] += tok_n
            prompt_means[idx].append(
                (
                    (x.detach().float() * w.unsqueeze(-1)).sum(dim=1)
                    / w.sum(dim=1, keepdim=True).clamp_min(1.0)
                ).cpu()
            )

        return _pre_hook

    dev = input_device(model)
    with _tokenizer_padding(tokenizer, side="right", model=model):
        try:
            for layer_idx, target in bake_targets.items():
                handles.append(target.module.register_forward_pre_hook(_make_pre_hook(layer_idx)))
            with torch.inference_mode():
                for start in range(0, len(rendered), max(1, batch_size)):
                    encoded = tokenizer(
                        rendered[start : start + max(1, batch_size)],
                        return_tensors="pt",
                        padding=True,
                        truncation=True,
                        max_length=max_length,
                    )
                    input_ids = encoded["input_ids"].to(dev)
                    attn_mask = encoded.get("attention_mask")
                    attn_mask = (
                        torch.ones_like(input_ids) if attn_mask is None else attn_mask.to(dev)
                    )
                    current_mask[0] = attn_mask
                    model(input_ids=input_ids, attention_mask=attn_mask, use_cache=False)
                    del input_ids, attn_mask
        finally:
            for handle in handles:
                handle.remove()
            current_mask[0] = None
    return sum_inputs, sum_norm_sq, token_counts, prompt_means


def bake_steering(
    model_id_or_path: str | Path,
    steering_path: str | Path,
    out_dir: str | Path,
    *,
    strength: float | None = None,
    output: Literal["adapter", "merged"] = "adapter",
    **options: Any,
) -> dict[str, Any]:
    """Permanently bake a steering artifact into a LoRA adapter or merged checkpoint."""
    opts = _validate_options("bake_steering", options, _BAKE_STEER_DEFAULTS)
    import torch

    from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
    from actuator.surgery.orthogonalize import ReversibleWeightOverlay
    from actuator.surgery.targets import (
        check_not_quantized,
        discover_surgery_targets,
        infer_hidden_size,
        load_surgery_model,
    )

    if output not in ("adapter", "merged"):
        raise ActuatorRefusal(
            f"bake_steering output must be 'adapter' or 'merged', got {output!r}.",
            code="steering_invalid",
            facts={"output": output},
        )

    owns_model = opts["loaded_model"] is None or opts["loaded_tokenizer"] is None
    model = tokenizer = all_targets = bake_targets = None
    try:
        if not owns_model:
            check_not_quantized(opts["loaded_model"], model_id=str(model_id_or_path))
            model = opts["loaded_model"]
            tokenizer = opts["loaded_tokenizer"]
            model_str = str(model_id_or_path)
        else:
            model, tokenizer, model_str = load_surgery_model(
                model_id_or_path,
                dtype=opts["dtype"],
                device=opts["device"],
                trust_remote_code=opts["trust_remote_code"],
            )
        hidden_size = infer_hidden_size(model)
        artifact = (
            steering_path
            if isinstance(steering_path, SteeringArtifact)
            else load_steering_artifact(steering_path, expected_hidden_size=hidden_size)
        )
        eff_strength = validate_steering_strength(
            artifact.default_strength if strength is None else strength
        )
        all_targets = discover_surgery_targets(model, layer_indices=artifact.layers)
        bake_targets = _select_bake_targets(all_targets, artifact.layers)
        prompts = (
            list(opts["calibration_prompts"])
            if opts["calibration_prompts"]
            else _default_bake_calibration_prompts()
        )
        sum_inputs, sum_norm_sq, token_counts, prompt_means = _collect_bake_inputs(
            model,
            tokenizer,
            bake_targets,
            prompts,
            batch_size=opts["batch_size"],
            max_length=opts["max_length"],
        )

        factors: dict[str, tuple[Any, Any]] = {}
        deltas: dict[str, Any] = {}
        fit_stats: dict[str, dict[str, float]] = {}
        for layer_idx, target in sorted(bake_targets.items()):
            tok_n = token_counts.get(layer_idx, 0)
            if tok_n <= 0 or layer_idx not in sum_inputs:
                raise ActuatorRefusal(
                    f"Calibration pass captured zero inputs for {target.qualified_name}.",
                    code="steering_invalid",
                    facts={"module": target.qualified_name},
                )
            x_mean = (sum_inputs[layer_idx] / float(tok_n)).float().contiguous()
            u_vec = compute_bake_input_projection(x_mean, eps=1e-8)
            target_shift = (eff_strength * artifact.vectors[layer_idx].float()).contiguous()
            mean_scale = float((x_mean @ u_vec).item())
            p_chunks = prompt_means.get(layer_idx) or []
            if p_chunks:
                p_mat = torch.cat(p_chunks, dim=0).float()
                rel_fit_err = float(
                    ((p_mat @ u_vec) - 1.0).norm().item() / math.sqrt(max(1, int(p_mat.shape[0])))
                )
            else:
                rel_fit_err = abs(mean_scale - 1.0)
            if output == "adapter":
                factors[target.qualified_name] = (
                    target_shift.unsqueeze(1).contiguous().cpu(),
                    u_vec.unsqueeze(0).contiguous().cpu(),
                )
            else:
                deltas[target.qualified_name] = torch.outer(target_shift, u_vec).contiguous()
            fit_stats[target.qualified_name] = {
                "layer": float(layer_idx),
                "mean_scale": round(mean_scale, 6),
                "relative_fit_error": round(rel_fit_err, 4),
                "mean_input_norm": round(float(x_mean.norm().item()), 4),
                "rms_input_norm": round(
                    math.sqrt(max(0.0, sum_norm_sq[layer_idx] / float(tok_n))), 4
                ),
            }
        sum_inputs.clear()
        prompt_means.clear()

        meta = {
            "kind": "baked_steering",
            "steering_preset": artifact.preset,
            "steering_sha256": artifact.sha256,
            "strength": eff_strength,
            "target_norm_fraction": artifact.target_norm_fraction,
            "layers": list(artifact.layers),
            "calibration_fit": fit_stats,
        }
        if output == "adapter":
            export_info = export_surgery_adapter(
                None,
                model_str,
                out_dir,
                factors=factors,
                target_rank=1,
                max_rank=opts["max_rank"],
                tol=1e-4,
                fan_in_fan_out=any(t.transposed for t in bake_targets.values()),
                metadata=meta,
                tokenizer=tokenizer,
            )
            return {
                "output": "adapter",
                "artifact_dir": export_info["adapter_dir"],
                "strength": eff_strength,
                "layers": list(artifact.layers),
                "calibration_fit": fit_stats,
                "export": export_info,
            }

        overlay = ReversibleWeightOverlay(list(bake_targets.values()), cache_device="cpu")
        try:
            overlay.apply_deltas(deltas)
            export_info = export_surgery_merged(model, tokenizer, out_dir, metadata=meta)
            overlay.commit()
        finally:
            overlay.release(revert_if_uncommitted=True)
            del deltas
        return {
            "output": "merged",
            "artifact_dir": export_info["model_dir"],
            "strength": eff_strength,
            "layers": list(artifact.layers),
            "calibration_fit": fit_stats,
            "export": export_info,
        }
    finally:
        all_targets = bake_targets = None
        if owns_model:
            _detach_model_hooks(model)
            model = tokenizer = None
            _release_gpu_memory()
