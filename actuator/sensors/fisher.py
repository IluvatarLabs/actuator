"""Per-module empirical-Fisher scores, floored and normalized into layer weights.

Scores are computed once on a frozen teacher/calibration set, then floored and
normalized.  A module's weight is proportional to its floored Fisher mass, never
inverse.
"""

from __future__ import annotations

import math
import time
from collections.abc import Iterable, Mapping
from pathlib import Path
from statistics import median
from typing import Any

import torch
from torch import nn
from torch.nn import functional as F

__all__ = [
    "compute_fisher_diagonal_per_layer",
    "compute_fisher_diagonal_per_layer_with_count",
    "layer_weights_from_fisher",
    "load_fisher_cache",
    "save_fisher_cache",
]

_SUM_TOLERANCE = 1e-4
_REQUIRED_METADATA = ("model_name", "num_examples", "calibration_source")


def _targets(model: nn.Module) -> list[tuple[str, nn.Module]]:
    return [
        (name, module)
        for name, module in model.named_modules()
        if isinstance(module, (nn.Linear, nn.Embedding))
    ]


def compute_fisher_diagonal_per_layer(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    *,
    num_examples: int = 256,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    use_gradient_checkpointing: bool = False,
) -> dict[str, float]:
    """Average empirical-Fisher mass per Linear/Embedding module.

    This entry point returns only the scores.  Call
    :func:`compute_fisher_diagonal_per_layer_with_count` when the evidence record
    also needs the number of finite-loss examples that actually contributed.
    """
    scores, _seen = compute_fisher_diagonal_per_layer_with_count(
        model,
        dataloader,
        num_examples=num_examples,
        device=device,
        dtype=dtype,
        use_gradient_checkpointing=use_gradient_checkpointing,
    )
    return scores


def compute_fisher_diagonal_per_layer_with_count(
    model: nn.Module,
    dataloader: Iterable[Mapping[str, torch.Tensor]],
    *,
    num_examples: int = 256,
    device: torch.device | None = None,
    dtype: torch.dtype = torch.bfloat16,
    use_gradient_checkpointing: bool = False,
) -> tuple[dict[str, float], int]:
    """Average ``sum(grad**2)`` per Linear/Embedding over individual examples.

    Processing examples individually is essential: squaring a batch-mean
    gradient is not the empirical Fisher.  The model's training flag,
    ``requires_grad`` flags, cache setting, and checkpointing mode are restored
    even if the calibration pass fails.
    """
    if num_examples < 1:
        raise ValueError(f"num_examples must be >= 1, got {num_examples}")
    targets = _targets(model)
    if not targets:
        raise ValueError("model has no Linear or Embedding modules to score")
    try:
        first_parameter = next(model.parameters())
    except StopIteration as exc:  # defensive; targets normally preclude this
        raise ValueError("model has no parameters to score") from exc
    device = device or first_parameter.device

    # One parameter may be shared by multiple named modules.  Split its mass
    # between owners so weight tying cannot double-count or last-write-win.
    owners: dict[int, list[str]] = {}
    for name, module in targets:
        for parameter in module.parameters(recurse=False):
            owners.setdefault(id(parameter), []).append(name)
    scores = {name: 0.0 for name, _ in targets}

    was_training = model.training
    saved_requires_grad = {id(p): p.requires_grad for p in model.parameters()}
    model.eval()
    for parameter in model.parameters():
        parameter.requires_grad_(True)

    checkpointing_enabled = False
    saved_use_cache: Any = None
    if use_gradient_checkpointing:
        enable = getattr(model, "gradient_checkpointing_enable", None)
        if callable(enable):
            config = getattr(model, "config", None)
            if config is not None and hasattr(config, "use_cache"):
                saved_use_cache = config.use_cache
                config.use_cache = False
            enable()
            checkpointing_enabled = True

    seen = 0
    try:
        for batch in dataloader:
            if seen >= num_examples:
                break
            if not isinstance(batch, Mapping):
                raise TypeError(
                    f"dataloader must yield mappings, got {type(batch).__name__}"
                )
            if "input_ids" not in batch:
                raise ValueError("Fisher calibration batch is missing input_ids")
            input_ids = batch["input_ids"].to(device)
            labels = batch.get("labels", input_ids).to(device)
            attention_mask = batch.get("attention_mask")
            if attention_mask is not None:
                attention_mask = attention_mask.to(device)
            if input_ids.ndim < 2:
                raise ValueError("Fisher calibration input_ids must include a batch axis")

            limit = min(input_ids.shape[0], num_examples - seen)
            for index in range(limit):
                model.zero_grad(set_to_none=True)
                one_input = input_ids[index : index + 1]
                one_labels = labels[index : index + 1]
                one_mask = (
                    attention_mask[index : index + 1]
                    if attention_mask is not None
                    else None
                )
                use_autocast = dtype in (torch.bfloat16, torch.float16)
                with torch.autocast(
                    device_type=device.type,
                    dtype=dtype,
                    enabled=use_autocast,
                ):
                    output = model(input_ids=one_input, attention_mask=one_mask)
                    logits = output.logits
                    shifted_logits = logits[..., :-1, :].contiguous()
                    shifted_labels = one_labels[..., 1:].contiguous()
                    loss = F.cross_entropy(
                        shifted_logits.reshape(-1, shifted_logits.size(-1)).float(),
                        shifted_labels.reshape(-1),
                        ignore_index=-100,
                        reduction="mean",
                    )
                if not bool(torch.isfinite(loss)):
                    continue
                loss.backward()
                for parameter in model.parameters():
                    if parameter.grad is None or id(parameter) not in owners:
                        continue
                    mass = float(parameter.grad.detach().float().square().sum().item())
                    names = owners[id(parameter)]
                    for name in names:
                        scores[name] += mass / len(names)
                seen += 1
                if seen >= num_examples:
                    break
    finally:
        for parameter in model.parameters():
            parameter.requires_grad_(saved_requires_grad[id(parameter)])
        model.zero_grad(set_to_none=True)
        model.train(was_training)
        if checkpointing_enabled:
            disable = getattr(model, "gradient_checkpointing_disable", None)
            if callable(disable):
                disable()
            if saved_use_cache is not None:
                model.config.use_cache = saved_use_cache

    if seen == 0:
        raise RuntimeError("Fisher calibration saw zero examples with finite loss")
    return {name: value / seen for name, value in scores.items()}, seen


def layer_weights_from_fisher(
    fisher_per_layer: Mapping[str, float], *, floor_ratio: float = 1e-8
) -> dict[str, float]:
    """Floor at ``floor_ratio * median`` and normalize to a unit sum."""
    if not fisher_per_layer:
        raise ValueError("fisher_per_layer must be non-empty")
    if not math.isfinite(float(floor_ratio)) or floor_ratio < 0:
        raise ValueError("floor_ratio must be a non-negative finite number")
    values: list[float] = []
    for name, raw in fisher_per_layer.items():
        try:
            value = float(raw)
        except (TypeError, ValueError) as exc:
            raise ValueError(f"Fisher value for {name!r} is not numeric") from exc
        if not math.isfinite(value) or value < 0:
            raise ValueError(
                f"Fisher value for {name!r} must be non-negative and finite, got {raw!r}"
            )
        values.append(value)
    floor = float(floor_ratio) * median(values)
    floored = {
        str(name): max(float(value), floor)
        for name, value in fisher_per_layer.items()
    }
    total = sum(floored.values())
    if total == 0.0:
        uniform = 1.0 / len(floored)
        return {name: uniform for name in floored}
    return {name: value / total for name, value in floored.items()}


def _validate_cache(
    weights: Mapping[str, Any], metadata: Mapping[str, Any]
) -> tuple[dict[str, float], dict[str, Any]]:
    if not weights:
        raise ValueError("Fisher cache weights must be non-empty")
    normalized = layer_weights_from_fisher(weights, floor_ratio=0.0)
    original_sum = sum(float(value) for value in weights.values())
    if abs(original_sum - 1.0) > _SUM_TOLERANCE:
        raise ValueError(
            f"Fisher cache weights must sum to 1.0; got {original_sum}"
        )
    missing = [key for key in _REQUIRED_METADATA if key not in metadata]
    if missing:
        raise ValueError(f"Fisher cache metadata is missing {missing}")
    if not str(metadata["calibration_source"]).strip():
        raise ValueError("Fisher cache calibration_source must be non-empty")
    return normalized, dict(metadata)


def save_fisher_cache(
    weights: Mapping[str, float], metadata: Mapping[str, Any], path: str | Path
) -> None:
    """Write weights plus provenance; refuse anonymous calibration evidence."""
    validated, enriched = _validate_cache(weights, metadata)
    enriched.setdefault("timestamp", time.time())
    enriched["sum_check"] = sum(validated.values())
    enriched["num_layers"] = len(validated)
    target = Path(path)
    target.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"weights": validated, "metadata": enriched}, target)


def load_fisher_cache(path: str | Path) -> tuple[dict[str, float], dict[str, Any]]:
    """Load and structurally validate a Fisher cache on CPU."""
    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Fisher cache not found: {target}")
    payload = torch.load(target, map_location="cpu", weights_only=False)
    if not isinstance(payload, Mapping):
        raise TypeError("Fisher cache payload must be a mapping")
    if "weights" not in payload or "metadata" not in payload:
        raise ValueError("Fisher cache must contain weights and metadata")
    if not isinstance(payload["weights"], Mapping) or not isinstance(
        payload["metadata"], Mapping
    ):
        raise TypeError("Fisher cache weights and metadata must be mappings")
    return _validate_cache(payload["weights"], payload["metadata"])
