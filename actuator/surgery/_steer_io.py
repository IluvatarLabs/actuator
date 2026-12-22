"""Steering artifact schema, validation, layer parsing, scaling, and artifact loading."""

from __future__ import annotations

import json
import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.surgery.targets import _file_sha256

STEERING_SCHEMA = "actuator.steering/v1"
MIN_STEERING_STRENGTH = -3.0
MAX_STEERING_STRENGTH = 3.0
DEFAULT_STEERING_NORM_FRACTION = 0.08


def validate_steering_strength(strength: float) -> float:
    """Validate that steering ``strength`` is finite and within ``[-3.0, 3.0]``."""
    try:
        val = float(strength)
    except (TypeError, ValueError):
        raise ActuatorRefusal(
            (
                f"Steering strength must be a number in [{MIN_STEERING_STRENGTH}, "
                f"{MAX_STEERING_STRENGTH}], got {strength!r}."
            ),
            code="steering_invalid",
            facts={
                "strength": strength,
                "min": MIN_STEERING_STRENGTH,
                "max": MAX_STEERING_STRENGTH,
            },
        ) from None
    if not math.isfinite(val) or val < MIN_STEERING_STRENGTH or val > MAX_STEERING_STRENGTH:
        raise ActuatorRefusal(
            (
                f"Steering strength {val} is out of bounds; choose a finite value between "
                f"{MIN_STEERING_STRENGTH} and {MAX_STEERING_STRENGTH}."
            ),
            code="steering_invalid",
            facts={"strength": val, "min": MIN_STEERING_STRENGTH, "max": MAX_STEERING_STRENGTH},
        )
    return val


def parse_layer_spec(layers: str | Sequence[int] | None, num_layers: int) -> list[int]:
    """Parse ``'auto'``, ``'START:END'``, comma-separated indices, or an explicit int sequence."""
    if num_layers < 1:
        raise ActuatorRefusal(
            f"Model reports {num_layers} decoder layers; cannot resolve steering layers.",
            code="steering_invalid",
            facts={"num_layers": num_layers},
        )
    if layers is None or (isinstance(layers, str) and layers.strip().lower() == "auto"):
        start = max(0, math.floor(0.35 * num_layers))
        return list(range(start, max(start + 1, min(num_layers, math.ceil(0.75 * num_layers)))))

    if isinstance(layers, str):
        raw = layers.strip()
        if ":" in raw:
            parts = raw.split(":")
            if len(parts) != 2:
                raise ActuatorRefusal(
                    f"Invalid --layers range {layers!r}; expected START:END (e.g. 10:20) or auto.",
                    code="steering_invalid",
                    facts={"layers": layers},
                )
            try:
                start_i = int(parts[0]) if parts[0].strip() else 0
                end_i = int(parts[1]) if parts[1].strip() else num_layers
            except ValueError:
                raise ActuatorRefusal(
                    f"Invalid integer bounds in --layers {layers!r}; expected START:END.",
                    code="steering_invalid",
                    facts={"layers": layers},
                ) from None
            if start_i < 0 or end_i > num_layers or start_i >= end_i:
                raise ActuatorRefusal(
                    (
                        f"--layers {layers!r} is out of range for a {num_layers}-layer model "
                        f"(expected 0 <= START < END <= {num_layers})."
                    ),
                    code="steering_invalid",
                    facts={"layers": layers, "num_layers": num_layers},
                )
            return list(range(start_i, end_i))
        try:
            indices = [int(tok.strip()) for tok in raw.split(",") if tok.strip()]
        except ValueError:
            raise ActuatorRefusal(
                (
                    f"Invalid --layers value {layers!r}; expected 'auto', 'START:END', or "
                    "comma-separated layer indices."
                ),
                code="steering_invalid",
                facts={"layers": layers},
            ) from None
    else:
        try:
            indices = [int(x) for x in layers]
        except (TypeError, ValueError):
            raise ActuatorRefusal(
                f"Invalid layer indices {layers!r}; expected integers.",
                code="steering_invalid",
                facts={"layers": str(layers)},
            ) from None

    if not indices:
        raise ActuatorRefusal(
            "Layer selection is empty; pass 'auto', 'START:END', or at least one layer index.",
            code="steering_invalid",
            facts={"layers": str(layers)},
        )
    bad = [i for i in indices if i < 0 or i >= num_layers]
    if bad:
        raise ActuatorRefusal(
            (
                f"Layer indices {bad} are out of range for a {num_layers}-layer model (valid: "
                f"0..{num_layers - 1})."
            ),
            code="steering_invalid",
            facts={"invalid_layers": bad, "num_layers": num_layers},
        )
    return sorted(set(indices))


def calibrate_steering_vector_scale(
    residual_norm: float,
    num_layers: int,
    *,
    target_norm_fraction: float = DEFAULT_STEERING_NORM_FRACTION,
) -> float:
    """Compute calibrated per-layer vector L2 norm ``target_frac * rms_l / sqrt(K)``."""
    rms = float(residual_norm)
    frac = float(target_norm_fraction)
    if not math.isfinite(rms) or rms <= 0.0:
        raise ValueError(f"residual_norm must be finite and > 0, got {residual_norm!r}")
    if not math.isfinite(frac) or frac <= 0.0:
        raise ValueError(
            f"target_norm_fraction must be finite and > 0, got {target_norm_fraction!r}"
        )
    return frac * rms / math.sqrt(max(1, int(num_layers)))


@dataclass(frozen=True)
class SteeringArtifact:
    """Verified portable steering vector artifact (``actuator.steering/v1``)."""

    schema: str
    model: str
    hidden_size: int
    layers: tuple[int, ...]
    vectors: dict[int, Any]
    norms: dict[int, float]
    default_strength: float
    preset: str | None
    sha256: str
    artifact_dir: Path | None = None
    raw_norms: dict[int, float] = field(default_factory=dict)
    layer_residual_norms: dict[int, float] = field(default_factory=dict)
    target_norm_fraction: float = DEFAULT_STEERING_NORM_FRACTION

    def as_metadata(self) -> dict[str, Any]:
        return {
            "schema": self.schema,
            "model": self.model,
            "hidden_size": self.hidden_size,
            "layers": list(self.layers),
            "norms": {str(k): round(float(v), 6) for k, v in sorted(self.norms.items())},
            "raw_norms": {str(k): round(float(v), 6) for k, v in sorted(self.raw_norms.items())},
            "layer_residual_norms": {
                str(k): round(float(v), 6) for k, v in sorted(self.layer_residual_norms.items())
            },
            "target_norm_fraction": round(float(self.target_norm_fraction), 6),
            "default_strength": self.default_strength,
            "preset": self.preset,
            "sha256": self.sha256,
        }


def _content_token_mask(mask: Any) -> Any:
    import torch

    active = mask.bool()
    if active.ndim == 2 and active.shape[1] > 1:
        without_bos = active.clone()
        without_bos[:, 0] = False
        return torch.where(active[:, 1:].any(dim=1, keepdim=True), without_bos, active)
    return active


def _resolve_steering_paths(path: str | Path) -> tuple[Path, Path, Path]:
    given = Path(path).expanduser()
    if given.is_dir():
        return given, given / "steering.json", given / "steering.safetensors"
    if given.name in ("steering.json", "steering.safetensors"):
        return given.parent, given.parent / "steering.json", given.parent / "steering.safetensors"
    raise ActuatorRefusal(
        (
            f"Steering artifact path {given} is neither a directory nor a steering.json / "
            "steering.safetensors file."
        ),
        code="steering_invalid",
        facts={"path": str(given)},
    )


def load_steering_artifact(
    path: str | Path, *, expected_hidden_size: int | None = None
) -> SteeringArtifact:
    """Load and strictly validate a ``steering.safetensors`` + ``steering.json`` artifact."""
    artifact_dir, meta_file, weights_file = _resolve_steering_paths(path)
    if not meta_file.is_file():
        raise ActuatorRefusal(
            f"Missing steering metadata file: {meta_file}.",
            code="steering_invalid",
            facts={"path": str(meta_file)},
        )
    if not weights_file.is_file():
        raise ActuatorRefusal(
            f"Missing steering weights file: {weights_file}.",
            code="steering_invalid",
            facts={"path": str(weights_file)},
        )
    try:
        meta = json.loads(meta_file.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(
            f"Corrupt steering.json at {meta_file}: {exc}",
            code="steering_invalid",
            facts={"path": str(meta_file)},
        ) from None
    if not isinstance(meta, Mapping) or meta.get("schema") != STEERING_SCHEMA:
        got = meta.get("schema") if isinstance(meta, Mapping) else type(meta).__name__
        raise ActuatorRefusal(
            (
                f"Unsupported steering artifact schema in {meta_file}: expected "
                f"{STEERING_SCHEMA!r}, got {got!r}."
            ),
            code="steering_invalid",
            facts={"path": str(meta_file), "expected_schema": STEERING_SCHEMA},
        )

    declared_sha = str(meta.get("sha256") or "").strip()
    actual_sha = _file_sha256(weights_file)
    if not declared_sha or declared_sha != actual_sha:
        raise ActuatorRefusal(
            (
                f"Steering artifact digest mismatch for {weights_file}: expected "
                f"{declared_sha!r}, computed {actual_sha!r}."
            ),
            code="steering_invalid",
            facts={
                "path": str(weights_file),
                "expected_sha256": declared_sha,
                "actual_sha256": actual_sha,
            },
        )

    hidden_size = meta.get("hidden_size")
    if not isinstance(hidden_size, int) or hidden_size <= 0:
        raise ActuatorRefusal(
            f"Invalid hidden_size in {meta_file}: {hidden_size!r}.",
            code="steering_invalid",
            facts={"hidden_size": hidden_size},
        )
    if expected_hidden_size is not None and hidden_size != expected_hidden_size:
        raise ActuatorRefusal(
            (
                f"Steering artifact hidden_size ({hidden_size}) does not match model "
                f"hidden_size ({expected_hidden_size})."
            ),
            code="steering_invalid",
            facts={"artifact_hidden_size": hidden_size, "model_hidden_size": expected_hidden_size},
        )

    raw_layers = meta.get("layers")
    if (
        not isinstance(raw_layers, list)
        or not raw_layers
        or not all(isinstance(i, int) and i >= 0 for i in raw_layers)
    ):
        raise ActuatorRefusal(
            f"Invalid layers list in {meta_file}: {raw_layers!r}.",
            code="steering_invalid",
            facts={"layers": raw_layers},
        )
    default_strength = validate_steering_strength(meta.get("default_strength", 1.0))

    import torch
    from safetensors.torch import load_file

    try:
        loaded = load_file(str(weights_file), device="cpu")
    except (OSError, ValueError, RuntimeError) as exc:
        raise ActuatorRefusal(
            f"Failed to read steering tensors from {weights_file}: {exc}",
            code="steering_invalid",
            facts={"path": str(weights_file)},
        ) from None

    vectors: dict[int, Any] = {}
    norms: dict[int, float] = {}
    for layer_idx in raw_layers:
        key = f"layer.{layer_idx}"
        if key not in loaded:
            raise ActuatorRefusal(
                (
                    f"Steering artifact {weights_file} is missing tensor {key!r} declared in "
                    "steering.json."
                ),
                code="steering_invalid",
                facts={"missing_key": key},
            )
        tensor = loaded[key].float()
        if tensor.ndim != 1 or int(tensor.shape[0]) != hidden_size:
            raise ActuatorRefusal(
                (
                    f"Steering tensor {key!r} has shape {tuple(tensor.shape)}, expected ("
                    f"{hidden_size},)."
                ),
                code="steering_invalid",
                facts={
                    "key": key,
                    "shape": list(tensor.shape),
                    "expected_hidden_size": hidden_size,
                },
            )
        if not bool(torch.isfinite(tensor).all().item()):
            raise ActuatorRefusal(
                f"Steering tensor {key!r} contains non-finite values.",
                code="steering_invalid",
                facts={"key": key},
            )
        vectors[layer_idx] = tensor
        norms[layer_idx] = float(tensor.norm().item())

    raw_norms_meta = meta.get("raw_norms") or {}
    res_norms_meta = meta.get("layer_residual_norms") or {}
    tnf = meta.get("target_norm_fraction", DEFAULT_STEERING_NORM_FRACTION)
    target_norm_fraction = (
        float(tnf)
        if isinstance(tnf, (int, float)) and math.isfinite(float(tnf)) and float(tnf) > 0.0
        else DEFAULT_STEERING_NORM_FRACTION
    )
    return SteeringArtifact(
        schema=STEERING_SCHEMA,
        model=str(meta.get("model") or ""),
        hidden_size=hidden_size,
        layers=tuple(sorted(vectors)),
        vectors=vectors,
        norms=norms,
        default_strength=default_strength,
        preset=meta.get("preset"),
        sha256=actual_sha,
        artifact_dir=artifact_dir,
        raw_norms={int(k): float(v) for k, v in raw_norms_meta.items()}
        if isinstance(raw_norms_meta, Mapping)
        else {},
        layer_residual_norms={int(k): float(v) for k, v in res_norms_meta.items()}
        if isinstance(res_norms_meta, Mapping)
        else {},
        target_norm_fraction=target_norm_fraction,
    )
