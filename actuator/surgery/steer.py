"""Steering vectors: extracting them, adding them while a model runs, and baking them into weights."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Self

from actuator.errors import ActuatorRefusal
from actuator.io.atomic import atomic_write_json
from actuator.io.safe_tree import sha256_file
from actuator.modeling.probes import (
    discover_decoder_layers,
    model_input_device,
    no_cache_kwargs,
    render_chat,
)
from actuator.surgery.adapter_export import export_surgery_adapter, export_surgery_merged
from actuator.surgery.directions import extract_directions
from actuator.surgery.orthogonalize import WeightOverlay
from actuator.surgery.prompts import read_prompts
from actuator.surgery.targets import (
    SurgeryTarget,
    check_held,
    discover_surgery_targets,
    infer_hidden_size,
)

STEERING_SCHEMA = "actuator.steering/v1"
_MAX_STRENGTH = 3.0
# At strength 1 all steered layers together move the residual stream by this share of its norm.
_NORM_FRACTION = 0.08
_PRESETS = Path(__file__).resolve().parent / "packs" / "steer_presets.json"


def steering_presets() -> dict[str, list[list[str]]]:
    """``{preset: [[prompt showing it, prompt showing its opposite], ...]}``."""
    return json.loads(_PRESETS.read_text("utf-8"))


def _refuse(msg: str, **facts: Any) -> ActuatorRefusal:
    return ActuatorRefusal(msg, code="steering_invalid", facts=facts)


def validate_steering_strength(strength: float) -> float:
    try:
        val = float(strength)
    except (TypeError, ValueError):
        raise _refuse(
            f"Steering strength must be in [{-_MAX_STRENGTH}, {_MAX_STRENGTH}], got {strength!r}.",
            strength=strength,
        ) from None
    if not -_MAX_STRENGTH <= val <= _MAX_STRENGTH:
        raise _refuse(f"Steering strength {val} is out of bounds.", strength=val)
    return val


def parse_layer_spec(layers: str | Sequence[int], num_layers: int) -> list[int]:
    """Layer indices from ``START:END``, comma-separated numbers, or a sequence."""
    if isinstance(layers, str) and ":" in layers:
        try:
            (start, end) = layers.split(":")
            first = int(start) if start.strip() else 0
            last = int(end) if end.strip() else num_layers
        except ValueError:
            raise _refuse(
                f"Invalid --layers range {layers!r}; expected START:END.", layers=layers
            ) from None
        if not 0 <= first < last <= num_layers:
            raise _refuse(
                f"--layers {layers!r} out of range for {num_layers} layers.", layers=layers
            )
        return list(range(first, last))
    try:
        given = layers.split(",") if isinstance(layers, str) else layers
        indices = sorted({int(i) for i in given if str(i).strip()})
    except (TypeError, ValueError):
        named = "--layers value" if isinstance(layers, str) else "layer indices"
        raise _refuse(f"Invalid {named} {layers!r}.", layers=str(layers)) from None
    bad = [i for i in indices if not 0 <= i < num_layers]
    if not indices or bad:
        msg = f"Layer indices {bad or indices} invalid for {num_layers} layers."
        raise _refuse(msg, invalid_layers=bad, num_layers=num_layers)
    return indices


def is_auto(layers: str | Sequence[int] | None) -> bool:
    return layers is None or (isinstance(layers, str) and layers.strip().lower() == "auto")


def resolve_steering_prompts(
    preset: str | None, pos: str | Path | None, neg: str | Path | None
) -> tuple[list[str], list[str], str | None]:
    """``(positive prompts, negative prompts, preset)`` from a preset or two files."""
    presets = steering_presets()
    named = ", ".join(sorted(presets))
    if preset:
        if pos is not None or neg is not None:
            raise _refuse("Pass either --preset OR --pos and --neg, not both.", preset=preset)
        key = preset.strip().lower()
        if key not in presets:
            raise _refuse(
                f"Unknown preset {preset!r}. Available: {named}.",
                preset=preset,
                valid_presets=sorted(presets),
            )
        return [p for p, _ in presets[key]], [n for _, n in presets[key]], key
    if pos is None or neg is None:
        raise _refuse(
            f"Steering requires --preset ({named}) or both --pos and --neg.",
            valid_presets=sorted(presets),
        )
    positive, negative = (read_prompts(path, code="steering_invalid") for path in (pos, neg))
    return positive, negative, None


@dataclass(frozen=True)
class SteeringArtifact:
    """``steering.safetensors`` (one vector per layer) and what ``steering.json`` says of it."""

    folder: Path
    vectors: dict[int, Any]
    metadata: dict[str, Any]

    @property
    def layers(self) -> list[int]:
        return sorted(self.vectors)


def load_steering_artifact(path: str | Path) -> SteeringArtifact:
    """Read an artifact's folder (or either file in it), checked against its own digest."""
    given = Path(path).expanduser()
    folder = given.parent if given.name in ("steering.json", "steering.safetensors") else given
    meta_file = folder / "steering.json"
    weights = folder / "steering.safetensors"
    if not meta_file.is_file() or not weights.is_file():
        raise _refuse(f"Missing steering.json or steering.safetensors in {folder}.", path=str(path))
    import torch
    from safetensors.torch import load_file

    try:
        meta = json.loads(meta_file.read_text("utf-8"))
        digest = sha256_file(weights)
        if meta["schema"] != STEERING_SCHEMA or meta["sha256"] != digest:
            raise _refuse(
                f"Invalid steering schema or digest mismatch for {weights}.", actual_sha256=digest
            )
        size = int(meta["hidden_size"])
        layers = [int(i) for i in meta["layers"]]
        validate_steering_strength(meta["default_strength"])
        tensors = load_file(str(weights), device="cpu")
    except (OSError, ValueError, KeyError, TypeError, RuntimeError) as exc:
        raise _refuse(f"Corrupt steering.json at {meta_file}: {exc}", path=str(meta_file)) from None
    vectors = {}
    for layer in layers:
        key = f"layer.{layer}"
        vector = tensors.get(key)
        if vector is None:
            raise _refuse(f"Missing tensor {key!r} in {weights}.", missing_key=key)
        if vector.shape != (size,) or not torch.isfinite(vector).all():
            raise _refuse(f"Invalid steering tensor {key!r}.", key=key)
        vectors[layer] = vector.float()
    if not vectors:
        raise _refuse(f"Invalid layers list in {meta_file}.", layers=layers)
    return SteeringArtifact(folder, vectors, meta)


def _run_hooked(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str],
    targets: Sequence[tuple[Any, Any]],
    on_batch: Callable[[Any, Any, Any], None],
    *,
    pre: bool = False,
    batch_size: int = 8,
    max_length: int = 512,
) -> None:
    """Run ``prompts`` calling ``on_batch(key, tensor, content_mask)`` on each ``(key, module)``."""
    import torch

    from actuator.adapters.trl.measure import padded

    ids = [render_chat(tokenizer, p, tokenize=True, thinking=False)[:max_length] for p in prompts]
    device = model_input_device(model)
    lengths: list[int] = []

    def content_mask(states: Any) -> Any:
        mask = torch.zeros(states.shape[:2], device=states.device)
        for row, length in enumerate(lengths):
            mask[row, min(1, length - 1) : length] = 1.0
        return mask

    def make_hook(key: Any) -> Callable[..., None]:
        def hook(_module: Any, inputs: Any, out: Any = None) -> None:
            raw = inputs[0] if pre else (out[0] if isinstance(out, tuple) else out)
            on_batch(key, raw, content_mask(raw))

        return hook

    model.eval()
    reg = "register_forward_pre_hook" if pre else "register_forward_hook"
    handles = [getattr(mod, reg)(make_hook(key)) for key, mod in targets]
    try:
        with torch.no_grad():
            for start in range(0, len(ids), batch_size):
                batch = ids[start : start + batch_size]
                lengths[:] = [len(row) for row in batch]
                mask = padded([[1] * length for length in lengths], 0).to(device)
                model(
                    input_ids=padded(batch, 0).to(device),
                    attention_mask=mask,
                    **no_cache_kwargs(model),
                )
    finally:
        for handle in handles:
            handle.remove()


def _residual_norms(model: Any, tokenizer: Any, prompts: Sequence[str]) -> dict[int, float]:
    """Each layer's mean residual-stream norm over the prompts' tokens."""
    layers = discover_decoder_layers(model, require=True)
    totals = {i: [0.0, 0.0] for i, _, _ in layers}

    def accum(layer: int, states: Any, mask: Any) -> None:
        totals[layer][0] += float((states.float().norm(dim=-1) * mask).sum())
        totals[layer][1] += float(mask.sum())

    _run_hooked(model, tokenizer, prompts, [(i, m) for i, _, m in layers], accum)
    return {i: total / count for i, (total, count) in totals.items()}


def extract_steering(
    model: Any,
    tokenizer: Any,
    name: str,
    out_dir: Path,
    *,
    preset: str | None,
    pos: str | Path | None,
    neg: str | Path | None,
    layers: str | Sequence[int] | None,
    strength: float,
) -> SteeringArtifact:
    """Save the mean-difference vector of the chosen (or most telling) layers, scaled to steer."""
    from safetensors.torch import save_file

    positive, negative, preset = resolve_steering_prompts(preset, pos, neg)
    bundle = extract_directions(model, tokenizer, positive, negative)
    norms = _residual_norms(model, tokenizer, [*positive, *negative])
    gaps = {i: gap for i, gap in bundle.raw_norms.items() if gap > 1e-8}
    if is_auto(layers):
        count = bundle.num_layers
        middle = range(count // 4, max(count // 4 + 1, math.ceil(0.85 * count)))
        telling = sorted((i for i in middle if i in gaps), key=lambda i: -gaps[i] / norms[i])
        chosen = sorted(telling[: max(1, min(6, count // 4))])
    else:
        chosen = [i for i in parse_layer_spec(layers, bundle.num_layers) if i in gaps]
    if not chosen:
        raise _refuse("No steering vectors could be extracted.", layers=str(layers))
    scale = {i: _NORM_FRACTION * norms[i] / math.sqrt(len(chosen)) for i in chosen}
    vectors = {i: (bundle.mean_diffs[i] / gaps[i] * scale[i]).contiguous() for i in chosen}
    out_dir.mkdir(parents=True, exist_ok=True)
    weights = out_dir / "steering.safetensors"
    save_file(
        {f"layer.{i}": v for i, v in vectors.items()},
        str(weights),
        metadata={"format": "pt", "schema": STEERING_SCHEMA},
    )

    def by_layer(values: Mapping[int, float]) -> dict[str, float]:
        return {str(i): round(values[i], 6) for i in chosen}

    metadata = {
        "schema": STEERING_SCHEMA,
        "model": name,
        "hidden_size": infer_hidden_size(model),
        "layers": chosen,
        "norms": by_layer(scale),
        "raw_norms": by_layer(gaps),
        "layer_residual_norms": by_layer(norms),
        "target_norm_fraction": _NORM_FRACTION,
        "default_strength": strength,
        "preset": preset,
        "sha256": sha256_file(weights),
    }
    atomic_write_json(out_dir / "steering.json", metadata)
    return SteeringArtifact(out_dir, vectors, metadata)


class SteeringHookManager:
    """Adds ``strength`` times an artifact's vectors to a live model's residual stream."""

    def __init__(self, model: Any, artifact: str | Path, *, strength: float) -> None:
        self.artifact = load_steering_artifact(artifact)
        self.strength = validate_steering_strength(strength)
        hidden = infer_hidden_size(model)
        if self.artifact.metadata["hidden_size"] != hidden:
            found = self.artifact.metadata["hidden_size"]
            raise _refuse(
                f"Steering hidden_size ({found}) incompatible with model ({hidden}).",
                artifact_hidden_size=found,
            )
        self._modules = {i: module for i, _, module in discover_decoder_layers(model, require=True)}
        missing = [i for i in self.artifact.layers if i not in self._modules]
        if missing:
            raise _refuse(f"Steering targets missing layers {missing}.", missing_layers=missing)
        self._handles: list[Any] = []

    def _hook(self, vector: Any) -> Callable[..., Any]:
        placed: list[Any] = []

        def shift(_module: Any, _inputs: Any, out: Any) -> Any:
            states = out[0] if isinstance(out, tuple) else out
            if not placed:
                placed.append(self.strength * vector.to(states.device, states.dtype))
            states = states + placed[0]
            return (states, *out[1:]) if isinstance(out, tuple) else states

        return shift

    def __enter__(self) -> Self:
        if self.strength != 0.0:
            for layer, vector in self.artifact.vectors.items():
                hook = self._modules[layer].register_forward_hook(self._hook(vector))
                self._handles.append(hook)
        return self

    def __exit__(self, *_exc: object) -> None:
        while self._handles:
            self._handles.pop().remove()


def _writer(targets: Sequence[SurgeryTarget]) -> SurgeryTarget:
    """The one map of a layer to bake into: its MLP output, or with several (experts) attention's."""
    mlp = [t for t in targets if t.component == "mlp"]
    attention = [t for t in targets if t.component == "attn"]
    return mlp[0] if len(mlp) == 1 or not attention else attention[-1]


def _mean_inputs(model: Any, tokenizer: Any, targets: Sequence[SurgeryTarget]) -> list[Any]:
    """Each target's mean input over the calibration tokens."""
    from actuator.probes import load_pack

    sums = [[0.0, 0] for _ in targets]

    def accum(slot: list[Any], states: Any, mask: Any) -> None:
        slot[0] += (states.double() * mask.unsqueeze(-1)).sum((0, 1)).cpu()
        slot[1] += int(mask.sum())

    prompts = list(load_pack("refusals").harmless[:24])
    pairs = [(s, t.module) for t, s in zip(targets, sums, strict=True)]
    _run_hooked(model, tokenizer, prompts, pairs, accum, pre=True, max_length=256)
    return [(total / max(1, tokens)).float() for total, tokens in sums]


def bake_steering(
    model: Any,
    tokenizer: Any,
    name: str,
    artifact: SteeringArtifact,
    out_dir: Path,
    *,
    strength: float,
    output: str,
) -> dict[str, Any]:
    """Make the shift permanent: rank-1 updates that map each writer's mean input to its vector."""
    by_layer: dict[int, list[SurgeryTarget]] = {}
    for target in discover_surgery_targets(model, layers=artifact.layers):
        by_layer.setdefault(target.layer_idx, []).append(target)
    missing = [i for i in artifact.layers if i not in by_layer]
    if missing:
        raise _refuse(f"No residual-writing target in layers {missing}.", layers=missing)
    targets = [_writer(by_layer[i]) for i in artifact.layers]
    if output == "merged":
        hint = "Use --bake adapter, or run where the model fits on the GPUs."
        check_held(targets, name, hint=hint)
    factors = {}
    for target, mean in zip(targets, _mean_inputs(model, tokenizer, targets), strict=True):
        size = float(mean.square().sum())
        if not 1e-12 < size < math.inf:
            raise _refuse("Calibration mean input has near-zero L2 norm.", mean_input_norm_sq=size)
        reader = mean / size  # reads 1.0 off the mean input
        shift = strength * artifact.vectors[target.layer_idx]
        factors[target.qualified_name] = (shift.unsqueeze(1), reader.unsqueeze(0))
    metadata = {
        "kind": "baked_steering",
        "steering_preset": artifact.metadata["preset"],
        "steering_sha256": artifact.metadata["sha256"],
        "strength": strength,
        "target_norm_fraction": artifact.metadata["target_norm_fraction"],
        "layers": artifact.layers,
    }
    if output == "adapter":
        fan = any(t.transposed for t in targets)
        info = export_surgery_adapter(
            factors, name, out_dir, fan_in_fan_out=fan, metadata=metadata, tokenizer=tokenizer
        )
    else:
        with WeightOverlay(targets, max(by_layer) + 1) as overlay:
            overlay.add(factors)
            info = export_surgery_merged(model, tokenizer, out_dir, metadata=metadata)
            overlay.commit()
    return {
        "output": output,
        "artifact_dir": str(out_dir),
        "strength": strength,
        "layers": artifact.layers,
        "export": info,
    }
