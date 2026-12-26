"""Removing directions from weights, reversibly in memory or as low-rank factors."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Self

from actuator.surgery.targets import SurgeryTarget

_EDGE = 0.25  # strength at the ends of the edited layer range, as a share of its peak


@dataclass(frozen=True)
class EditStrength:
    """How strongly each layer is edited: a cosine bump over a range of the model's depth."""

    alpha_attn: float = 1.0
    alpha_mlp: float = 1.0
    layer_start_frac: float = 0.0
    layer_end_frac: float = 1.0
    peak_frac: float = 0.5

    def at(self, target: SurgeryTarget, num_layers: int) -> float:
        first = min(num_layers - 1, math.floor(self.layer_start_frac * num_layers))
        last = max(first, min(num_layers, math.ceil(self.layer_end_frac * num_layers)) - 1)
        alpha = self.alpha_attn if target.component == "attn" else self.alpha_mlp
        if not first <= target.layer_idx <= last:
            return 0.0
        if first == last:
            return alpha
        peak = first + self.peak_frac * (last - first)
        reach = peak - first if target.layer_idx <= peak else last - peak
        distance = min(1.0, abs(target.layer_idx - peak) / max(reach, 1e-6))
        bump = 0.5 * (1.0 + math.cos(math.pi * distance))
        return alpha * (_EDGE + (1.0 - _EDGE) * bump)


class WeightOverlay:
    """Edits target weights in place and puts the originals back unless committed."""

    def __init__(self, targets: Sequence[SurgeryTarget], num_layers: int) -> None:
        self.targets = tuple(targets)
        self.num_layers = num_layers
        self._committed = False
        self._dirty: set[int] = set()
        self._originals = [t.module.weight.detach().to("cpu", copy=True) for t in self.targets]

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *_exc: object) -> None:
        if not self._committed:
            self.revert()
        self._originals = []

    def commit(self) -> None:
        self._committed = True

    def revert(self) -> None:
        for i in self._dirty:
            self.targets[i].module.weight.data.copy_(self._originals[i])
        self._dirty.clear()

    def _original(self, i: int) -> Any:
        """The untouched weight as float32 ``[out, in]`` on the module's device."""
        target = self.targets[i]
        weight = self._originals[i].to(target.module.weight.device).float()
        return weight.T if target.transposed else weight

    def _write(self, i: int, weight: Any) -> None:
        target = self.targets[i]
        target.module.weight.data.copy_(weight.T if target.transposed else weight)
        self._dirty.add(i)

    def _edits(
        self, directions: Mapping[int, Any], strength: EditStrength
    ) -> Iterator[tuple[int, Any, Any, float]]:
        for i, target in enumerate(self.targets):
            basis = directions.get(target.layer_idx)
            alpha = min(2.0, strength.at(target, self.num_layers))
            if basis is not None and basis.shape[1] and alpha > 0.0:
                weight = self._original(i)
                yield i, weight, basis.to(weight.device), alpha

    def apply(
        self,
        directions: Mapping[int, Any],
        strength: EditStrength,
        *,
        keep_norm: bool = False,
    ) -> None:
        """Subtract each weight's part along ``directions``, scaled back to its norm if asked."""
        self.revert()
        for i, weight, basis, alpha in self._edits(directions, strength):
            edited = weight - alpha * (basis @ (basis.T @ weight))
            if keep_norm:
                edited *= weight.norm() / (edited.norm() + 1e-8)
            self._write(i, edited)

    def factors(
        self, directions: Mapping[int, Any], strength: EditStrength
    ) -> dict[str, tuple[Any, Any]]:
        """The same edit without rescaling as exact LoRA factors ``{module: (B, A)}``."""
        out = {}
        for i, weight, basis, alpha in self._edits(directions, strength):
            name = self.targets[i].qualified_name
            out[name] = ((-alpha * basis).cpu(), (basis.T @ weight).cpu())
        return out

    def add(self, factors: Mapping[str, tuple[Any, Any]]) -> None:
        """Write ``original + B @ A`` into every module ``factors`` names."""
        self.revert()
        for i, target in enumerate(self.targets):
            if target.qualified_name in factors:
                weight = self._original(i)
                b_mat, a_mat = (m.to(weight.device) for m in factors[target.qualified_name])
                self._write(i, weight + b_mat @ a_mat)
