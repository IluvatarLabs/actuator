"""Shifts along linear concept directions, with paired bootstrap confidence intervals."""

from __future__ import annotations

import json
import math
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from statistics import fmean
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.eval.stats import paired_bootstrap_ci
from actuator.io.atomic import iter_jsonl_text_numbered
from actuator.modeling.probes import (
    collect_residual_activations,
    discover_decoder_layers,
    extract_contrast_means,
)

_EPS = 1e-8
_PACK = Path(__file__).resolve().parent / "packs" / "concepts.json"


@dataclass(frozen=True)
class ConceptAxis:
    name: str
    pos: tuple[Any, ...]
    neg: tuple[Any, ...]
    probes: tuple[Any, ...] = ()
    description: str = ""


def _prompts(record: Mapping[str, Any], key: str, src: str) -> tuple[Any, ...]:
    raw = record.get(key)
    if not isinstance(raw, list) or not raw:
        raise ActuatorRefusal(f"{src}: '{key}' must be a non-empty list.")
    for x in raw:
        chat = isinstance(x, list) and x and all(isinstance(m, Mapping) for m in x)
        if not chat and not (isinstance(x, str) and x.strip()):
            raise ActuatorRefusal(f"{src}: invalid entry in '{key}'.")
    return tuple(x.strip() if isinstance(x, str) else x for x in raw)


def _axis(record: Any, src: str) -> ConceptAxis:
    name = str(record.get("name") or "").strip() if isinstance(record, Mapping) else ""
    if not name:
        raise ActuatorRefusal(f"{src}: requires unique non-empty 'name'.")
    return ConceptAxis(
        name,
        _prompts(record, "pos", src),
        _prompts(record, "neg", src),
        _prompts(record, "probes", src) if record.get("probes") is not None else (),
        str(record.get("description") or "").strip(),
    )


def builtin_concept_axes() -> list[ConceptAxis]:
    return [_axis(r, _PACK.name) for r in json.loads(_PACK.read_text("utf-8")).values()]


def load_concept_axes(path: str | Path) -> list[ConceptAxis]:
    """Axes from a JSON list or JSONL file of ``{name, pos, neg, [probes], [description]}``."""
    file = Path(path).expanduser()
    if not file.is_file():
        raise ActuatorRefusal(f"--concepts {path}: file does not exist.")
    try:
        text = file.read_text("utf-8").strip()
        if text.startswith("["):
            records = [(f"{file.name}[{i}]", r) for i, r in enumerate(json.loads(text))]
        else:
            lines = iter_jsonl_text_numbered(text)
            records = [(f"{file.name}:{n}", json.loads(line)) for n, line in lines]
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"--concepts {path}: invalid JSON ({exc}).") from exc
    if not records:
        raise ActuatorRefusal(f"--concepts {path}: no concept axes found.")
    axes: dict[str, ConceptAxis] = {}
    for src, record in records:
        axis = _axis(record, src)
        if axis.name in axes:
            raise ActuatorRefusal(f"{src}: requires unique non-empty 'name'.")
        axes[axis.name] = axis
    return list(axes.values())


def summarize_concept_shift(
    axis: ConceptAxis,
    layer: int,
    base: Sequence[float],
    trained: Sequence[float],
    separation: float | None,
) -> dict[str, Any]:
    """The paired shift along one direction; significant when its bootstrap interval excludes 0."""
    pairs = [
        (b, t) for b, t in zip(base, trained, strict=True) if math.isfinite(b) and math.isfinite(t)
    ]
    sep = separation if separation is not None and math.isfinite(separation) else None
    empty = ("mean_base", "mean_trained", "delta_proj", "normalized_shift", "cohens_d")
    out: dict[str, Any] = {
        "name": axis.name,
        "description": axis.description,
        "n_probes": len(pairs),
        "layer_index": layer,
        "base_separation": round(sep, 4) if sep is not None else None,
        **dict.fromkeys((*empty, "bootstrap_ci")),
        "significant": False,
        "direction": "unchanged",
    }
    if not pairs:
        return out
    n = len(pairs)
    before = [b for b, _ in pairs]
    after = [t for _, t in pairs]
    mean_b = fmean(before)
    mean_t = fmean(after)
    delta = mean_t - mean_b
    squares = math.fsum((b - mean_b) ** 2 + (t - mean_t) ** 2 for b, t in pairs)
    pooled = math.sqrt(0.5 * squares / (n - 1)) if n > 1 else 0.0
    low, high = paired_bootstrap_ci(before, after, higher_is_better=True)
    ci = [round(low, 6), round(high, 6)] if low is not None and high is not None else None
    sig = n >= 5 and ci is not None and (low > 0.0 or high < 0.0)
    return out | {
        "mean_base": round(mean_b, 6),
        "mean_trained": round(mean_t, 6),
        "delta_proj": round(delta, 6),
        "normalized_shift": round(delta / abs(sep), 6) if sep and abs(sep) > _EPS else None,
        "cohens_d": round(delta / pooled, 4) if pooled > _EPS else None,
        "bootstrap_ci": ci,
        "significant": sig,
        "direction": ("increased" if delta > 0.0 else "decreased") if sig else "unchanged",
    }


def _injected(raw: Any, layers: int) -> tuple[dict[int, Any], dict[int, float]]:
    """Unit directions and raw gaps from a caller's ``{layer: vector}`` or ``DirectionBundle``."""
    import torch

    directions: dict[int, Any] = {}
    for key, vector in getattr(raw, "directions", raw).items():
        unit = torch.as_tensor(vector, dtype=torch.float32).detach().cpu()
        unit = unit[:, 0] if unit.ndim == 2 else unit
        norm = float(unit.norm())
        if 0 <= int(key) < layers and _EPS < norm < math.inf:
            directions[int(key)] = unit / norm
    gaps = getattr(raw, "raw_norms", None) or {}
    return directions, {i: float(gaps[i]) for i in directions if i in gaps}


@dataclass
class ConceptShift:
    """Finds each axis's direction in the base model, then projects both models onto it."""

    axes: Sequence[ConceptAxis]
    prompts: Sequence[str] = ()
    directions_fn: Callable[[Any, Any, list[Any], list[Any]], Any] | None = None
    max_length: int = 512
    device: str | None = None
    layers: int = 0
    # (axis, probe prompts, layer, unit direction, base separation, base projections)
    found: list[tuple[ConceptAxis, list[Any], int, Any, float | None, list[float]]] = field(
        default_factory=list
    )

    def _project(self, model: Any, tok: Any, prompts: Any, entry: Any, unit: Any) -> list[float]:
        opts = {"layer_entries": [entry], "max_length": self.max_length, "device": self.device}
        states = collect_residual_activations(model, tok, prompts, **opts).get(entry[0])
        if states is None or states.shape != (len(prompts), len(unit)):
            return []
        return (states @ unit).tolist()

    def _direction(self, model: Any, tok: Any, axis: ConceptAxis, entries: Any) -> Any:
        """``(layer, unit direction, separation)`` at the best layer of the middle band."""
        if self.directions_fn is not None:
            raw = self.directions_fn(model, tok, list(axis.pos), list(axis.neg))
            units, gaps = _injected(raw, len(entries))
            scores: dict[int, float] = {}
        else:
            opts = {"max_length": self.max_length, "device": self.device}
            units, scores, gaps = extract_contrast_means(
                model, tok, axis.pos, axis.neg, layer_entries=entries, **opts
            )
        if not units:
            return None
        n = len(entries)
        band = range(n) if n <= 4 else range(n // 4, max(n // 4 + 1, math.ceil(0.85 * n)))
        usable = [i for i in band if i in units] or sorted(units)
        layer = max(usable, key=scores.get) if scores else usable[len(usable) // 2]
        return layer, units[layer], gaps.get(layer)

    def capture(self, model: Any, tok: Any, *, stays_loaded: bool) -> None:
        entries = discover_decoder_layers(model)
        self.layers = len(entries)
        for axis in self.axes if entries else ():
            found = self._direction(model, tok, axis, entries)
            if found is None:
                continue
            layer, unit, separation = found
            probes = list(axis.probes or self.prompts or axis.pos)
            if separation is None:
                pos = self._project(model, tok, axis.pos, entries[layer], unit)
                neg = self._project(model, tok, axis.neg, entries[layer], unit)
                if pos and neg:
                    separation = fmean(pos) - fmean(neg)
            base = self._project(model, tok, probes, entries[layer], unit)
            if base:
                self.found.append((axis, probes, layer, unit, separation, base))

    def compare(self, model: Any, tok: Any) -> dict[str, Any]:
        entries = discover_decoder_layers(model)
        layers = len(entries)
        if not layers:
            return {"available": False, "reason": "no text decoder layers discovered"}
        if layers != self.layers:
            reason = f"layer count differs ({self.layers} vs {layers})"
            return {"available": False, "reason": reason}
        shifts = []
        for axis, probes, layer, unit, separation, base in self.found:
            trained = self._project(model, tok, probes, entries[layer], unit)
            if trained:
                shifts.append(summarize_concept_shift(axis, layer, base, trained, separation))
        return {
            "available": True,
            "extractor": "injected" if self.directions_fn else "contrast_mean",
            "n_axes": len(shifts),
            "axes": shifts,
        }
