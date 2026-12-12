"""Norm-preserving biprojected weight orthogonalization and reversible in-memory overlay.

Updates residual-writing projection matrices ``W`` (shape ``[H, d_in]``) in float32:
1. Optional biprojection against a harmless retain subspace ``R``:
   ``D_eff = orthonormalize(D - s * R (R^T D))``
2. Directional projection removal:
   ``W_raw = W - alpha * D_eff (D_eff^T W)``
3. Optional norm preservation (Frobenius or per-row L2 restoration) before casting back to the
   target weight's original dtype.

:class:`ReversibleWeightOverlay` caches original weights on CPU (or target device) and applies
or reverts candidate trial updates in place with zero disk writes per trial.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from typing import Any, Literal, Self

from actuator.surgery.directions import gram_schmidt_orthogonalize, orthonormalize_basis
from actuator.surgery.targets import SurgeryTarget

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
    return gram_schmidt_orthogonalize(
        base,
        retain,
        strength=biproject_strength,
        eps=eps,
    ).float()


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
    """Compute final per-layer orthonormal bases ``D_eff`` with harm protection applied LAST.

    Applies, per layer:
    1. Rank truncation ``D[:, :rank]`` and orthonormalization.
    2. Optional harmless biprojection against ``retain_by_layer`` (``biproject_strength``).
    3. Optional harm-subspace protection LAST against ``protect_by_layer``
       (``protect_strength``), so ``protect_strength == 1.0`` guarantees ``H^T D_eff == 0``
       identically for every ``biproject_strength in [0, 1]`` (projections do not commute).

    Pass the returned mapping downstream with ``biproject=False`` across Pareto search,
    closed-form LoRA export, merged export, and healing so every path uses the exact same basis.
    """
    resolved: dict[int, Any] = {}
    retain_map = retain_by_layer or {}
    prot_map = protect_by_layer or {}
    for layer_idx, dirs in directions_by_layer.items():
        if dirs is None or getattr(dirs, "numel", lambda: 0)() == 0:
            continue
        sliced = dirs[:, :rank] if (rank is not None and getattr(dirs, "ndim", 0) == 2) else dirs
        retain = retain_map.get(layer_idx) if biproject else None
        d_bip = effective_directions(
            sliced,
            retain,
            biproject=biproject,
            biproject_strength=biproject_strength,
            eps=eps,
        ).float()
        if d_bip.shape[1] == 0:
            resolved[layer_idx] = d_bip
            continue
        prot = prot_map.get(layer_idx)
        if prot is None or getattr(prot, "numel", lambda: 0)() == 0 or protect_strength <= 0.0:
            resolved[layer_idx] = d_bip
        else:
            resolved[layer_idx] = gram_schmidt_orthogonalize(
                d_bip,
                prot,
                strength=protect_strength,
                eps=eps,
            ).float()
    return resolved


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
    """Compute ``(w_out_f32, delta_f32)`` in float32 on a standard ``[H, d_in]`` weight matrix.

    When ``norm_preserve=False``, ``delta_f32`` is the exact rank-``k`` projection delta
    ``-alpha * D_eff (D_eff^T W)`` with zero scalar rescaling and zero bf16/fp16 rounding noise.
    """
    if norm_mode not in ("frobenius", "row"):
        raise ValueError(f"norm_mode must be 'frobenius' or 'row', got {norm_mode!r}")

    clamped_alpha = float(max(0.0, min(2.0, alpha)))
    if clamped_alpha == 0.0 or not math.isfinite(clamped_alpha):
        return w_mat.clone(), w_mat.new_zeros(w_mat.shape)

    d_eff = effective_directions(
        directions,
        retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        eps=eps,
    ).to(device=w_mat.device, dtype=w_mat.dtype)

    if d_eff.shape[1] == 0:
        return w_mat.clone(), w_mat.new_zeros(w_mat.shape)

    if d_eff.shape[0] != w_mat.shape[0]:
        raise ValueError(
            f"Direction hidden size {d_eff.shape[0]} does not match weight output dimension "
            f"{w_mat.shape[0]}"
        )

    projected = d_eff @ (d_eff.transpose(0, 1) @ w_mat)
    delta_raw = -clamped_alpha * projected
    w_raw = w_mat + delta_raw

    if norm_preserve:
        if norm_mode == "frobenius":
            orig_norm = w_mat.norm(p="fro")
            raw_norm = w_raw.norm(p="fro")
            w_out = w_raw * (orig_norm / (raw_norm + eps))
        else:
            orig_rows = w_mat.norm(dim=1, keepdim=True)
            raw_rows = w_raw.norm(dim=1, keepdim=True)
            w_out = w_raw * (orig_rows / (raw_rows + eps))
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
    """Compute exact closed-form rank-k factors ``(lora_B, lora_A)`` in float32.

    For ``w_mat`` of shape ``[H, d_in]``, pure directional orthogonalization is
    ``DeltaW = -alpha * D_eff @ (D_eff^T @ W)``, which is already an exact rank-k LoRA
    factorization with ``lora_B = -alpha * D_eff`` (``[H, k]``) and ``lora_A = D_eff^T @ W``
    (``[k, d_in]``), requiring zero SVD. Returns ``None`` when the update is identically zero.
    """
    clamped_alpha = float(max(0.0, min(2.0, alpha)))
    if clamped_alpha == 0.0 or not math.isfinite(clamped_alpha):
        return None

    d_eff = effective_directions(
        directions,
        retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        eps=eps,
    ).to(device=w_mat.device, dtype=w_mat.dtype)

    if d_eff.shape[1] == 0:
        return None

    if d_eff.shape[0] != w_mat.shape[0]:
        raise ValueError(
            f"Direction hidden size {d_eff.shape[0]} does not match weight output dimension "
            f"{w_mat.shape[0]}"
        )

    lora_b = (-clamped_alpha * d_eff).contiguous()
    lora_a = (d_eff.transpose(0, 1) @ w_mat).contiguous()
    if float(lora_a.norm(p="fro").item()) <= 1e-12:
        return None
    return lora_b, lora_a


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
    """Return exact float32 ``(lora_B, lora_A)`` factors for one projection weight.

    Always returns ``lora_B`` with shape ``[out_features, k]`` and ``lora_A`` with shape
    ``[k, in_features]`` so PEFT applies ``lora_B @ lora_A`` (and transposes it automatically when
    ``fan_in_fan_out=True`` for ``Conv1D`` weights stored as ``[in_features, out_features]``).
    """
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


def compute_low_rank_factors(
    targets_or_overlay: ReversibleWeightOverlay | Sequence[SurgeryTarget],
    directions_by_layer: Mapping[int, Any],
    *,
    alpha_attn: float = 1.0,
    alpha_mlp: float = 1.0,
    layer_start_frac: float = 0.0,
    layer_end_frac: float = 1.0,
    peak_frac: float = 0.5,
    retain_by_layer: Mapping[int, Any] | None = None,
    biproject: bool = True,
    biproject_strength: float = 1.0,
    rank: int | None = None,
    num_layers: int | None = None,
    eps: float = 1e-8,
) -> dict[str, tuple[Any, Any]]:
    """Compute exact closed-form ``{module_name: (lora_B, lora_A)}`` CPU float32 factors.

    Avoids dense ``[out, in]`` delta allocation and SVD completely: for every targeted residual
    projection, returns ``lora_B = -alpha_l * D_eff`` (``[out_features, k]``) and
    ``lora_A = D_eff^T @ W`` (``[k, in_features]``), oriented for PEFT LoRA export (including
    ``Conv1D`` modules with ``fan_in_fan_out=True``).
    """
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
    attn_prof = layer_alpha_profile(
        total_layers,
        layer_start_frac=layer_start_frac,
        layer_end_frac=layer_end_frac,
        peak_frac=peak_frac,
        base_alpha=alpha_attn,
    )
    mlp_prof = layer_alpha_profile(
        total_layers,
        layer_start_frac=layer_start_frac,
        layer_end_frac=layer_end_frac,
        peak_frac=peak_frac,
        base_alpha=alpha_mlp,
    )

    factors: dict[str, tuple[Any, Any]] = {}
    with torch.no_grad():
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
            retain = None if retain_by_layer is None else retain_by_layer.get(target.layer_idx)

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
                biproject=biproject,
                biproject_strength=biproject_strength,
                eps=eps,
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

    clamped_alpha = float(max(0.0, min(2.0, alpha)))
    if clamped_alpha == 0.0 or not math.isfinite(clamped_alpha):
        return weight.detach().clone()

    orig_dtype = weight.dtype
    orig_device = weight.device
    w_mat = weight.detach().float()
    if transposed:
        w_mat = w_mat.transpose(0, 1)

    w_out, _ = _orthogonalize_delta_f32(
        w_mat,
        directions,
        alpha=clamped_alpha,
        retain=retain,
        biproject=biproject,
        biproject_strength=biproject_strength,
        norm_preserve=norm_preserve,
        norm_mode=norm_mode,
        eps=eps,
    )

    if transposed:
        w_out = w_out.transpose(0, 1)
    return w_out.to(device=orig_device, dtype=orig_dtype).contiguous()


def layer_alpha_profile(
    num_layers: int,
    *,
    layer_start_frac: float = 0.0,
    layer_end_frac: float = 1.0,
    peak_frac: float = 0.5,
    base_alpha: float = 1.0,
    edge_floor: float = 0.25,
) -> dict[int, float]:
    """Compute a smooth per-layer alpha schedule over ``[layer_start_frac, layer_end_frac]``.

    ``peak_frac`` in ``[0, 1]`` sets where the schedule peaks inside the active window (0 = start,
    0.5 = center, 1 = end). Layers outside the active window receive ``0.0``.
    """
    if num_layers <= 0 or base_alpha <= 0.0:
        return {}

    start_f = max(0.0, min(1.0, float(layer_start_frac)))
    end_f = max(start_f, min(1.0, float(layer_end_frac)))
    peak_f = max(0.0, min(1.0, float(peak_frac)))
    floor = max(0.0, min(1.0, float(edge_floor)))

    start_idx = math.floor(start_f * num_layers)
    end_idx = math.ceil(end_f * num_layers) - 1
    start_idx = max(0, min(num_layers - 1, start_idx))
    end_idx = max(start_idx, min(num_layers - 1, end_idx))

    if start_idx == end_idx:
        return {start_idx: float(base_alpha)}

    peak_pos = start_idx + peak_f * (end_idx - start_idx)
    left_span = max(peak_pos - start_idx, 1e-6)
    right_span = max(end_idx - peak_pos, 1e-6)

    profile: dict[int, float] = {}
    for layer_idx in range(start_idx, end_idx + 1):
        if layer_idx <= peak_pos:
            dist = (peak_pos - layer_idx) / left_span
        else:
            dist = (layer_idx - peak_pos) / right_span
        dist = max(0.0, min(1.0, dist))
        # Smooth raised-cosine decay from 1.0 at peak to `floor` at window boundaries.
        weight = floor + (1.0 - floor) * 0.5 * (1.0 + math.cos(math.pi * dist))
        profile[layer_idx] = float(base_alpha) * weight
    return profile


class ReversibleWeightOverlay:
    """In-memory reversible weight delta manager with zero disk churn across trials.

    Caches untouched original weights once (on CPU RAM by default so GPU VRAM stays flat) and
    applies or reverts orthogonalization updates in place under ``torch.no_grad()``.
    """

    def __init__(
        self,
        targets: Sequence[SurgeryTarget],
        *,
        cache_device: Literal["cpu", "same"] = "cpu",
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
            if self._cache_device == "cpu":
                weight = target.module.weight.detach().to(device="cpu", copy=True)
            else:
                weight = target.module.weight.detach().clone()
            self._originals[target.qualified_name] = weight

    def release(self, *, revert_if_uncommitted: bool = True) -> None:
        """Revert uncommitted edits and drop all cached weight tensors and module references."""
        if revert_if_uncommitted and not self._committed and self._dirty:
            self.revert()
        self._originals.clear()
        self._by_name.clear()
        self._dirty.clear()
        self.targets = ()

    @property
    def num_layers(self) -> int:
        if not self.targets:
            return 0
        return max(t.layer_idx for t in self.targets) + 1

    def revert(self) -> None:
        """Restore every modified target module back to its original cached weight."""
        import torch

        if not self._dirty:
            return
        with torch.no_grad():
            for name in list(self._dirty):
                target = self._by_name[name]
                orig = self._originals[name]
                param = target.module.weight
                param.data.copy_(orig.to(device=param.device, dtype=param.dtype))
            self._dirty.clear()

    @property
    def committed(self) -> bool:
        return self._committed

    def commit(self) -> None:
        """Keep currently applied weights when exiting a context manager (e.g. merged export)."""
        self._committed = True

    def apply_deltas(self, deltas: Mapping[str, Any]) -> None:
        """Apply explicit ``name -> delta`` updates (in standard ``[out, in]`` layout) from originals."""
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

    def _resolve_layer_alphas(
        self,
        *,
        num_layers: int,
        alpha_attn: float,
        alpha_mlp: float,
        layer_start_frac: float,
        layer_end_frac: float,
        peak_frac: float,
    ) -> tuple[dict[int, float], dict[int, float]]:
        attn_prof = layer_alpha_profile(
            num_layers,
            layer_start_frac=layer_start_frac,
            layer_end_frac=layer_end_frac,
            peak_frac=peak_frac,
            base_alpha=alpha_attn,
        )
        mlp_prof = layer_alpha_profile(
            num_layers,
            layer_start_frac=layer_start_frac,
            layer_end_frac=layer_end_frac,
            peak_frac=peak_frac,
            base_alpha=alpha_mlp,
        )
        return attn_prof, mlp_prof

    def apply_orthogonalization(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        layer_start_frac: float = 0.0,
        layer_end_frac: float = 1.0,
        peak_frac: float = 0.5,
        retain_by_layer: Mapping[int, Any] | None = None,
        biproject: bool = True,
        biproject_strength: float = 1.0,
        norm_preserve: bool = True,
        norm_mode: NormMode = "frobenius",
        rank: int | None = None,
        num_layers: int | None = None,
        return_deltas: bool = False,
    ) -> dict[str, Any]:
        """Apply orthogonalization cleanly from cached originals in place (no drift across calls)."""
        import torch

        self.revert()
        total_layers = num_layers if num_layers is not None else self.num_layers
        attn_prof, mlp_prof = self._resolve_layer_alphas(
            num_layers=total_layers,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            layer_start_frac=layer_start_frac,
            layer_end_frac=layer_end_frac,
            peak_frac=peak_frac,
        )
        deltas: dict[str, Any] = {}
        with torch.no_grad():
            for target in self.targets:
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
                retain = None if retain_by_layer is None else retain_by_layer.get(target.layer_idx)

                param = target.module.weight
                orig = self._originals[target.qualified_name].to(
                    device=param.device, dtype=param.dtype
                )
                updated = orthogonalize_weight(
                    orig,
                    dirs,
                    alpha=alpha_l,
                    retain=retain,
                    biproject=biproject,
                    biproject_strength=biproject_strength,
                    norm_preserve=norm_preserve,
                    norm_mode=norm_mode,
                    transposed=target.transposed,
                )
                param.data.copy_(updated)
                self._dirty.add(target.qualified_name)
                if return_deltas:
                    delta = updated.float() - orig.float()
                    if target.transposed:
                        delta = delta.transpose(0, 1)
                    deltas[target.qualified_name] = delta.cpu()
                del orig, updated
        return deltas

    def compute_low_rank_factors(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        layer_start_frac: float = 0.0,
        layer_end_frac: float = 1.0,
        peak_frac: float = 0.5,
        retain_by_layer: Mapping[int, Any] | None = None,
        biproject: bool = True,
        biproject_strength: float = 1.0,
        rank: int | None = None,
        num_layers: int | None = None,
        eps: float = 1e-8,
    ) -> dict[str, tuple[Any, Any]]:
        """Compute exact closed-form ``(lora_B, lora_A)`` factors from cached originals."""
        return compute_low_rank_factors(
            self,
            directions_by_layer,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            layer_start_frac=layer_start_frac,
            layer_end_frac=layer_end_frac,
            peak_frac=peak_frac,
            retain_by_layer=retain_by_layer,
            biproject=biproject,
            biproject_strength=biproject_strength,
            rank=rank,
            num_layers=num_layers,
            eps=eps,
        )

    def compute_deltas(
        self,
        directions_by_layer: Mapping[int, Any],
        *,
        alpha_attn: float = 1.0,
        alpha_mlp: float = 1.0,
        layer_start_frac: float = 0.0,
        layer_end_frac: float = 1.0,
        peak_frac: float = 0.5,
        retain_by_layer: Mapping[int, Any] | None = None,
        biproject: bool = True,
        biproject_strength: float = 1.0,
        norm_preserve: bool = True,
        norm_mode: NormMode = "frobenius",
        rank: int | None = None,
        num_layers: int | None = None,
        low_rank: bool = False,
    ) -> dict[str, Any]:
        """Compute exact float32 CPU deltas ``[out_features, in_features]`` without mutating model.

        When ``low_rank=True`` (or ``norm_preserve=False``), scalar full-matrix norm rescaling
        ``(s - 1) * W`` is omitted and deltas are computed directly in float32 without dtype
        round-trip noise, guaranteeing exact rank ``<= k`` for lossless SVD LoRA adapter export.
        """
        total_layers = num_layers if num_layers is not None else self.num_layers
        attn_prof, mlp_prof = self._resolve_layer_alphas(
            num_layers=total_layers,
            alpha_attn=alpha_attn,
            alpha_mlp=alpha_mlp,
            layer_start_frac=layer_start_frac,
            layer_end_frac=layer_end_frac,
            peak_frac=peak_frac,
        )
        effective_norm = bool(norm_preserve) and not low_rank
        deltas: dict[str, Any] = {}
        for target in self.targets:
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
            retain = None if retain_by_layer is None else retain_by_layer.get(target.layer_idx)

            param = target.module.weight
            w_mat = self._originals[target.qualified_name].to(
                device=param.device, dtype=param.dtype
            ).detach().float()
            if target.transposed:
                w_mat = w_mat.transpose(0, 1)
            _, delta = _orthogonalize_delta_f32(
                w_mat,
                dirs,
                alpha=alpha_l,
                retain=retain,
                biproject=biproject,
                biproject_strength=biproject_strength,
                norm_preserve=effective_norm,
                norm_mode=norm_mode,
            )
            deltas[target.qualified_name] = delta.cpu()
        return deltas

    def __enter__(self) -> Self:
        return self

    def __exit__(self, *args: object) -> None:
        if not self._committed:
            self.revert()
