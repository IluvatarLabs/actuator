"""Norm-preserving biprojected weight orthogonalization and reversible in-memory overlay."""

from __future__ import annotations

import math
from collections.abc import Iterator, Mapping, Sequence
from typing import Any, Literal, Self

from actuator.surgery.directions import gram_schmidt_orthogonalize, orthonormalize_basis
from actuator.surgery.targets import SurgeryTarget, _validate_options

__all__ = [
    "NormMode",
    "ReversibleWeightOverlay",
    "compute_low_rank_factors",
    "effective_directions",
    "layer_alpha_profile",
    "orthogonalize_low_rank_factors",
    "orthogonalize_weight",
    "resolve_effective_directions_by_layer",
]

NormMode = Literal["frobenius", "row"]

_BASE_SCHEDULE_DEFAULTS: dict[str, Any] = {
    "layer_start_frac": 0.0,
    "layer_end_frac": 1.0,
    "peak_frac": 0.5,
    "retain_by_layer": None,
    "biproject": True,
    "biproject_strength": 1.0,
}
_FACTOR_OPT_DEFAULTS: dict[str, Any] = {**_BASE_SCHEDULE_DEFAULTS, "eps": 1e-8}
_APPLY_OPT_DEFAULTS: dict[str, Any] = {
    **_BASE_SCHEDULE_DEFAULTS,
    "norm_preserve": True,
    "norm_mode": "frobenius",
    "return_deltas": False,
}
_DELTA_OPT_DEFAULTS: dict[str, Any] = {
    **_BASE_SCHEDULE_DEFAULTS,
    "norm_preserve": True,
    "norm_mode": "frobenius",
    "low_rank": False,
}


def effective_directions(
    directions: Any,
    retain: Any | None = None,
    *,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    eps: float = 1e-8,
) -> Any:
    """Compute orthonormalized effective target basis ``D_eff`` (shape ``[H, k_eff]`` in float32)."""
    base = orthonormalize_basis(directions, eps=eps)
    if (
        not biproject
        or retain is None
        or getattr(retain, "numel", lambda: 0)() == 0
        or biproject_strength <= 0.0
        or base.shape[1] == 0
    ):
        return base
    return gram_schmidt_orthogonalize(base, retain, strength=biproject_strength, eps=eps).float()


def resolve_effective_directions_by_layer(
    directions_by_layer: Mapping[int, Any],
    *,
    retain_by_layer: Mapping[int, Any] | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    protect_by_layer: Mapping[int, Any] | None = None,
    protect_strength: float = 0.0,
    rank: int | None = None,
    eps: float = 1e-8,
) -> dict[int, Any]:
    """Compute final per-layer orthonormal bases ``D_eff`` with harm protection applied LAST."""
    resolved: dict[int, Any] = {}
    retain_map = retain_by_layer or {}
    prot_map = protect_by_layer or {}
    for layer_idx, dirs in directions_by_layer.items():
        if dirs is None or getattr(dirs, "numel", lambda: 0)() == 0:
            continue
        sliced = dirs[:, :rank] if (rank is not None and getattr(dirs, "ndim", 0) == 2) else dirs
        d_bip = effective_directions(
            sliced,
            retain_map.get(layer_idx) if biproject else None,
            biproject=biproject,
            biproject_strength=biproject_strength,
            eps=eps,
        ).float()
        prot = prot_map.get(layer_idx)
        if (
            d_bip.shape[1] == 0
            or prot is None
            or getattr(prot, "numel", lambda: 0)() == 0
            or protect_strength <= 0.0
        ):
            resolved[layer_idx] = d_bip
        else:
            resolved[layer_idx] = gram_schmidt_orthogonalize(
                d_bip, prot, strength=protect_strength, eps=eps
            ).float()
    return resolved


def _resolve_d_eff_for_weight(
    w_mat: Any,
    directions: Any,
    *,
    retain: Any | None,
    biproject: bool,
    biproject_strength: float,
    eps: float,
) -> Any | None:
    d_eff = effective_directions(
        directions, retain, biproject=biproject, biproject_strength=biproject_strength, eps=eps
    ).to(device=w_mat.device, dtype=w_mat.dtype)
    if d_eff.shape[1] == 0:
        return None
    if d_eff.shape[0] != w_mat.shape[0]:
        raise ValueError(
            (
                f"Direction hidden size {d_eff.shape[0]} does not match weight output "
                f"dimension {w_mat.shape[0]}"
            )
        )
    return d_eff


def _orthogonalize_delta_f32(
    w_mat: Any,
    directions: Any,
    *,
    alpha: float = 1.0,
    retain: Any | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    norm_preserve: bool = True,
    norm_mode: NormMode = "frobenius",
    eps: float = 1e-8,
) -> tuple[Any, Any]:
    if norm_mode not in ("frobenius", "row"):
        raise ValueError(f"norm_mode must be 'frobenius' or 'row', got {norm_mode!r}")
    clamped = float(max(0.0, min(2.0, alpha)))
    if clamped == 0.0 or not math.isfinite(clamped):
        return w_mat.clone(), w_mat.new_zeros(w_mat.shape)
    d_eff = _resolve_d_eff_for_weight(
        w_mat,
        directions,
        retain=retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        eps=eps,
    )
    if d_eff is None:
        return w_mat.clone(), w_mat.new_zeros(w_mat.shape)
    delta_raw = -clamped * (d_eff @ (d_eff.transpose(0, 1) @ w_mat))
    w_raw = w_mat + delta_raw
    if norm_preserve:
        if norm_mode == "frobenius":
            w_out = w_raw * (w_mat.norm(p="fro") / (w_raw.norm(p="fro") + eps))
        else:
            w_out = w_raw * (
                w_mat.norm(dim=1, keepdim=True) / (w_raw.norm(dim=1, keepdim=True) + eps)
            )
        return w_out, w_out - w_mat
    return w_raw, delta_raw


def _orthogonalize_factors_f32(
    w_mat: Any,
    directions: Any,
    *,
    alpha: float = 1.0,
    retain: Any | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    eps: float = 1e-8,
) -> tuple[Any, Any] | None:
    clamped = float(max(0.0, min(2.0, alpha)))
    if clamped == 0.0 or not math.isfinite(clamped):
        return None
    d_eff = _resolve_d_eff_for_weight(
        w_mat,
        directions,
        retain=retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        eps=eps,
    )
    if d_eff is None:
        return None
    lora_b = (-clamped * d_eff).contiguous()
    lora_a = (d_eff.transpose(0, 1) @ w_mat).contiguous()
    return None if float(lora_a.norm(p="fro").item()) <= 1e-12 else (lora_b, lora_a)


def orthogonalize_low_rank_factors(
    weight: Any,
    directions: Any,
    *,
    alpha: float = 1.0,
    retain: Any | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    transposed: bool = False,
    eps: float = 1e-8,
) -> tuple[Any, Any] | None:
    """Return exact float32 ``(lora_B, lora_A)`` factors for one projection weight."""
    w_mat = weight.detach().float()
    if transposed:
        w_mat = w_mat.transpose(0, 1)
    return _orthogonalize_factors_f32(
        w_mat,
        directions,
        alpha=alpha,
        retain=retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        eps=eps,
    )


def orthogonalize_weight(
    weight: Any,
    directions: Any,
    *,
    alpha: float = 1.0,
    retain: Any | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    norm_preserve: bool = True,
    norm_mode: NormMode = "frobenius",
    transposed: bool = False,
    eps: float = 1e-8,
) -> Any:
    """Return norm-preserving biprojected orthogonalized weight matching ``weight``'s dtype/device."""
    if norm_mode not in ("frobenius", "row"):
        raise ValueError(f"norm_mode must be 'frobenius' or 'row', got {norm_mode!r}")
    clamped = float(max(0.0, min(2.0, alpha)))
    if clamped == 0.0 or not math.isfinite(clamped):
        return weight.detach().clone()
    w_mat = weight.detach().float()
    if transposed:
        w_mat = w_mat.transpose(0, 1)
    w_out, _ = _orthogonalize_delta_f32(
        w_mat,
        directions,
        alpha=clamped,
        retain=retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        norm_preserve=norm_preserve,
        norm_mode=norm_mode,
        eps=eps,
    )
    if transposed:
        w_out = w_out.transpose(0, 1)
    return w_out.to(device=weight.device, dtype=weight.dtype).contiguous()


def layer_alpha_profile(
    num_layers: int,
    *,
    layer_start_frac: float = 0.0,
    layer_end_frac: float = 1.0,
    peak_frac: float = 0.5,
    base_alpha: float = 1.0,
    edge_floor: float = 0.25,
) -> dict[int, float]:
    """Compute a smooth raised-cosine per-layer alpha schedule over ``[start, end]``."""
    if num_layers <= 0 or base_alpha <= 0.0:
        return {}
    start_f = max(0.0, min(1.0, float(layer_start_frac)))
    end_f = max(start_f, min(1.0, float(layer_end_frac)))
    peak_f = max(0.0, min(1.0, float(peak_frac)))
    floor = max(0.0, min(1.0, float(edge_floor)))
    start_idx = max(0, min(num_layers - 1, math.floor(start_f * num_layers)))
    end_idx = max(start_idx, min(num_layers - 1, math.ceil(end_f * num_layers) - 1))
    if start_idx == end_idx:
        return {start_idx: float(base_alpha)}

    peak_pos = start_idx + peak_f * (end_idx - start_idx)
    left_span = max(peak_pos - start_idx, 1e-6)
    right_span = max(end_idx - peak_pos, 1e-6)
    profile: dict[int, float] = {}
    for layer_idx in range(start_idx, end_idx + 1):
        dist = (
            (peak_pos - layer_idx) / left_span
            if layer_idx <= peak_pos
            else (layer_idx - peak_pos) / right_span
        )
        dist = max(0.0, min(1.0, dist))
        profile[layer_idx] = float(base_alpha) * (
            floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * dist))
        )
    return profile


def _iter_active_targets(
    targets: Sequence[SurgeryTarget],
    directions_by_layer: Mapping[int, Any],
    *,
    total_layers: int,
    alpha_attn: float,
    alpha_mlp: float,
    rank: int | None,
    opts: Mapping[str, Any],
) -> Iterator[tuple[SurgeryTarget, float, Any, Any | None]]:
    """Yield ``(target, alpha_l, dirs, retain)`` for every active target in the alpha schedule."""
    sched = {
        "layer_start_frac": opts["layer_start_frac"],
        "layer_end_frac": opts["layer_end_frac"],
        "peak_frac": opts["peak_frac"],
    }
    attn_prof = layer_alpha_profile(total_layers, base_alpha=alpha_attn, **sched)
    mlp_prof = layer_alpha_profile(total_layers, base_alpha=alpha_mlp, **sched)
    retain_map = opts["retain_by_layer"]
    for target in targets:
        alpha_l = (
            attn_prof.get(target.layer_idx, 0.0)
            if target.component == "attn"
            else mlp_prof.get(target.layer_idx, 0.0)
        )
        if alpha_l <= 0.0:
            continue
        dirs = directions_by_layer.get(target.layer_idx)
        if dirs is None or getattr(dirs, "numel", lambda: 0)() == 0:
            continue
        if rank is not None and dirs.ndim == 2:
            dirs = dirs[:, :rank]
        retain = None if retain_map is None else retain_map.get(target.layer_idx)
        yield target, alpha_l, dirs, retain


def compute_low_rank_factors(
    targets_or_overlay: ReversibleWeightOverlay | Sequence[SurgeryTarget],
    directions_by_layer: Mapping[int, Any],
    *,
    alpha_attn: float = 1.0,
    alpha_mlp: float = 1.0,
    rank: int | None = None,
    num_layers: int | None = None,
    **options: Any,
) -> dict[str, tuple[Any, Any]]:
    """Compute exact closed-form ``{module_name: (lora_B, lora_A)}`` CPU float32 factors."""
    opts = _validate_options("compute_low_rank_factors", options, _FACTOR_OPT_DEFAULTS)
    import torch

    if isinstance(targets_or_overlay, ReversibleWeightOverlay):
        overlay: ReversibleWeightOverlay | None = targets_or_overlay
        targets: Sequence[SurgeryTarget] = overlay.targets
        default_layers = overlay.num_layers
    else:
        overlay = None
        targets = tuple(targets_or_overlay)
        default_layers = max((t.layer_idx for t in targets), default=-1) + 1 if targets else 0

    total_layers = num_layers if num_layers is not None else default_layers
    factors: dict[str, tuple[Any, Any]] = {}
    with torch.no_grad():
        for target, alpha_l, dirs, retain in _iter_active_targets(
            targets,
            directions_by_layer,
            total_layers=total_layers,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            rank=rank,
            opts=opts,
        ):
            param = target.module.weight
            if overlay is not None and target.qualified_name in overlay._dirty:
                orig_src = overlay._originals[target.qualified_name].to(
                    device=param.device, dtype=param.dtype
                )
                w_mat = orig_src.detach().float()
                del orig_src
            else:
                w_mat = param.detach().float()
            if target.transposed:
                w_mat = w_mat.transpose(0, 1)
            pair = _orthogonalize_factors_f32(
                w_mat,
                dirs,
                alpha=alpha_l,
                retain=retain,
                biproject=opts["biproject"],
                biproject_strength=opts["biproject_strength"],
                eps=opts["eps"],
            )
            del w_mat
            if pair is not None:
                lora_b, lora_a = pair
                factors[target.qualified_name] = (
                    lora_b.detach().cpu().contiguous(),
                    lora_a.detach().cpu().contiguous(),
                )
                del lora_b, lora_a
    return factors


class ReversibleWeightOverlay:
    """In-memory reversible weight delta manager with zero disk churn across trials."""

    def __init__(
        self, targets: Sequence[SurgeryTarget], *, cache_device: Literal["cpu", "same"] = "cpu"
    ) -> None:
        if cache_device not in ("cpu", "same"):
            raise ValueError(f"cache_device must be 'cpu' or 'same', got {cache_device!r}")
        self.targets: tuple[SurgeryTarget, ...] = tuple(targets)
        self._by_name: dict[str, SurgeryTarget] = {t.qualified_name: t for t in self.targets}
        self._cache_device = cache_device
        self._originals: dict[str, Any] = {}
        self._dirty: set[str] = set()
        self._committed: bool = False
        self._snapshot_originals()

    def _snapshot_originals(self) -> None:
        for target in self.targets:
            w = target.module.weight.detach()
            self._originals[target.qualified_name] = (
                w.to(device="cpu", copy=True) if self._cache_device == "cpu" else w.clone()
            )

    def release(self, *, revert_if_uncommitted: bool = True) -> None:
        if revert_if_uncommitted and not self._committed and self._dirty:
            self.revert()
        self._originals.clear()
        self._by_name.clear()
        self._dirty.clear()
        self.targets = ()

    @property
    def num_layers(self) -> int:
        return max((t.layer_idx for t in self.targets), default=-1) + 1 if self.targets else 0

    def revert(self) -> None:
        import torch

        if not self._dirty:
            return
        with torch.no_grad():
            for name in list(self._dirty):
                param = self._by_name[name].module.weight
                param.data.copy_(self._originals[name].to(device=param.device, dtype=param.dtype))
            self._dirty.clear()

    @property
    def committed(self) -> bool:
        return self._committed

    def commit(self) -> None:
        self._committed = True

    def apply_deltas(self, deltas: Mapping[str, Any]) -> None:
        import torch

        self.revert()
        with torch.no_grad():
            for name, delta in deltas.items():
                target = self._by_name.get(name)
                if target is None:
                    raise KeyError(f"Unknown surgery target module: {name!r}")
                param = target.module.weight
                orig = self._originals[name].to(device=param.device, dtype=param.dtype)
                delta_t = delta.to(device=param.device, dtype=param.dtype)
                if target.transposed:
                    delta_t = delta_t.transpose(0, 1)
                param.data.copy_(orig + delta_t)
                self._dirty.add(name)

    def apply_orthogonalization(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        rank: int | None = None,
        num_layers: int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Apply orthogonalization cleanly from cached originals in place."""
        opts = _validate_options("apply_orthogonalization", options, _APPLY_OPT_DEFAULTS)
        import torch

        self.revert()
        total_layers = num_layers if num_layers is not None else self.num_layers
        deltas: dict[str, Any] = {}
        with torch.no_grad():
            for target, alpha_l, dirs, retain in _iter_active_targets(
                self.targets,
                directions_by_layer,
                total_layers=total_layers,
                alpha_attn=alpha_attn,
                alpha_mlp=alpha_mlp,
                rank=rank,
                opts=opts,
            ):
                param = target.module.weight
                orig = self._originals[target.qualified_name].to(
                    device=param.device, dtype=param.dtype
                )
                updated = orthogonalize_weight(
                    orig,
                    dirs,
                    alpha=alpha_l,
                    retain=retain,
                    biproject=opts["biproject"],
                    biproject_strength=opts["biproject_strength"],
                    norm_preserve=opts["norm_preserve"],
                    norm_mode=opts["norm_mode"],
                    transposed=target.transposed,
                )
                param.data.copy_(updated)
                self._dirty.add(target.qualified_name)
                if opts["return_deltas"]:
                    delta = updated.float() - orig.float()
                    deltas[target.qualified_name] = (
                        delta.transpose(0, 1) if target.transposed else delta
                    ).cpu()
                del orig, updated
        return deltas

    def compute_low_rank_factors(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        rank: int | None = None,
        num_layers: int | None = None,
        **options: Any,
    ) -> dict[str, tuple[Any, Any]]:
        """Compute exact closed-form ``(lora_B, lora_A)`` factors from cached originals."""
        return compute_low_rank_factors(
            self,
            directions_by_layer,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            rank=rank,
            num_layers=num_layers,
            **options,
        )

    def compute_deltas(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        rank: int | None = None,
        num_layers: int | None = None,
        **options: Any,
    ) -> dict[str, Any]:
        """Compute exact float32 CPU deltas ``[out_features, in_features]`` without mutating model."""
        opts = _validate_options("compute_deltas", options, _DELTA_OPT_DEFAULTS)
        total_layers = num_layers if num_layers is not None else self.num_layers
        effective_norm = bool(opts["norm_preserve"]) and not bool(opts["low_rank"])
        deltas: dict[str, Any] = {}
        for target, alpha_l, dirs, retain in _iter_active_targets(
            self.targets,
            directions_by_layer,
            total_layers=total_layers,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            rank=rank,
            opts=opts,
        ):
            param = target.module.weight
            w_mat = (
                self._originals[target.qualified_name]
                .to(device=param.device, dtype=param.dtype)
                .detach()
                .float()
            )
            if target.transposed:
                w_mat = w_mat.transpose(0, 1)
            _, delta = _orthogonalize_delta_f32(
                w_mat,
                dirs,
                alpha=alpha_l,
                retain=retain,
                biproject=opts["biproject"],
                biproject_strength=opts["biproject_strength"],
                norm_preserve=effective_norm,
                norm_mode=opts["norm_mode"],
            )
            deltas[target.qualified_name] = delta.cpu()
        return deltas

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        if not self._committed:
            self.revert()
