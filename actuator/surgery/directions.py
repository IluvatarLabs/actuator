"""Contrastive residual-stream directions and the subspace math on them."""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.modeling.probes import collect_residual_activations, discover_decoder_layers


@dataclass
class DirectionBundle:
    """Per layer: orthonormal ``[hidden, k]`` directions, and the subspace to leave alone."""

    directions: dict[int, Any]
    retain: dict[int, Any]
    num_layers: int
    raw_norms: dict[int, float] = field(default_factory=dict)
    mean_diffs: dict[int, Any] = field(default_factory=dict)


def orthonormalize(matrix: Any) -> Any:
    """An orthonormal basis of the columns, in their order, without the dependent ones."""
    import torch

    basis = matrix.new_zeros((matrix.shape[0], 0), dtype=torch.float64)
    for column in matrix.double().T:
        size = float(column.norm())
        rest = column - basis @ (basis.T @ column)
        rest = rest - basis @ (basis.T @ rest)
        left = float(rest.norm())
        if left > max(1e-8, 1e-5 * size):
            basis = torch.cat([basis, (rest / left).unsqueeze(1)], dim=1)
    return basis.float()


def project_out(basis: Any, protect: Any, strength: float = 1.0) -> Any:
    """``basis`` with ``strength`` of its part inside ``protect`` removed, orthonormal again."""
    kept = orthonormalize(protect.to(basis.device)).double()
    given = basis.double()
    rest = given - strength * (kept @ (kept.T @ given))
    return orthonormalize(rest[:, rest.norm(dim=0) > 1e-5 * given.norm(dim=0)])


def effective_directions(
    bundle: DirectionBundle,
    *,
    rank: int = 1,
    retain_strength: float = 0.0,
    protect: Mapping[int, Any] | None = None,
    protect_strength: float = 0.0,
) -> dict[int, Any]:
    """The leading ``rank`` directions per layer, steered clear of the retained and protected."""
    out = {}
    for layer, directions in bundle.directions.items():
        basis = directions[:, :rank]
        if retain_strength > 0.0 and layer in bundle.retain:
            basis = project_out(basis, bundle.retain[layer], retain_strength)
        if protect_strength > 0.0 and protect and layer in protect:
            basis = project_out(basis, protect[layer], protect_strength)
        out[layer] = basis
    return out


def extract_directions(
    model: Any,
    tokenizer: Any,
    pos_prompts: Sequence[Any],
    neg_prompts: Sequence[Any],
    *,
    retain_prompts: Sequence[Any] = (),
    rank: int = 1,
    enable_thinking: bool = False,
) -> DirectionBundle:
    """Per layer, the mean difference between two prompt sets and its leading variations."""
    import torch

    if not pos_prompts or not neg_prompts or rank < 1:
        raise ActuatorRefusal("pos_prompts, neg_prompts must be non-empty and rank >= 1.")
    layers = discover_decoder_layers(model, require=True)
    activations = collect_residual_activations(
        model,
        tokenizer,
        [*pos_prompts, *neg_prompts, *retain_prompts],
        layer_entries=layers,
        enable_thinking=enable_thinking,
    )
    bundle = DirectionBundle({}, {}, len(layers))
    sizes = [len(pos_prompts), len(neg_prompts), len(retain_prompts)]
    for layer, states in activations.items():
        pos, neg, kept = states.split(sizes)
        mean = pos.mean(0) - neg.mean(0)
        columns = [mean.unsqueeze(1)]
        if rank > 1:
            if len(pos) == len(neg):
                spread = (pos - neg) - mean
            else:
                spread = torch.cat([pos - pos.mean(0), neg - neg.mean(0)])
            columns.append(torch.linalg.svd(spread, full_matrices=False)[2][:rank].T)
        bundle.directions[layer] = orthonormalize(torch.cat(columns, dim=1))[:, :rank]
        bundle.mean_diffs[layer] = mean
        bundle.raw_norms[layer] = float(mean.norm())
        if len(kept):
            bundle.retain[layer] = torch.linalg.svd(kept, full_matrices=False)[2][:8].T
    return bundle
