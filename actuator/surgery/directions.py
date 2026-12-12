"""Contrastive multi-direction activation extraction and shared subspace math.

Provides:
- Pure-tensor float32 subspace operations (:func:`orthonormalize_basis`,
  :func:`gram_schmidt_orthogonalize`, :func:`project_activations`) shared between directional
  surgery, over-refusal calibration, and behavioral model-diff inspection.
- 1-pass batched no-grad contrastive multi-direction extraction (:func:`extract_directions`)
  capturing per-layer decoder residual activations for rank-1 mean difference or rank-k SVD
  subspaces plus optional harmless retain subspaces.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from typing import Any, Literal

from actuator.errors import ActuatorRefusal

__all__ = [
    "DirectionBundle",
    "extract_directions",
    "format_prompt_for_model",
    "gram_schmidt_orthogonalize",
    "orthonormalize_basis",
    "project_activations",
]

TokenPosition = Literal["last_prompt", "mean_prompt"]


@dataclass
class DirectionBundle:
    """Extracted per-layer contrastive direction bases and optional retain subspaces."""

    directions: dict[int, Any]
    retain: dict[int, Any] = field(default_factory=dict)
    hidden_size: int = 0
    num_layers: int = 0
    rank: int = 1
    token_position: TokenPosition = "last_prompt"
    pos_count: int = 0
    neg_count: int = 0
    retain_count: int = 0
    raw_norms: dict[int, float] = field(default_factory=dict)
    mean_diffs: dict[int, Any] = field(default_factory=dict)
    singular_values: dict[int, list[float]] = field(default_factory=dict)

    def layers(self) -> list[int]:
        return sorted(self.directions)

    def max_available_rank(self) -> int:
        if not self.directions:
            return 0
        return max(
            int(mat.shape[1]) if getattr(mat, "ndim", 0) == 2 else (1 if mat.numel() > 0 else 0)
            for mat in self.directions.values()
        )


def _as_2d_basis(tensor: Any, *, dtype: Any | None = None) -> tuple[Any, bool]:
    """Return ``(matrix[H, k] in requested dtype (default float32), was_1d)``."""
    import torch

    target_dtype = torch.float32 if dtype is None else dtype
    mat = tensor.detach().to(dtype=target_dtype)
    if mat.ndim == 1:
        return mat.unsqueeze(1), True
    if mat.ndim == 2:
        return mat, False
    raise ValueError(f"Expected 1D [H] or 2D [H, k] basis tensor, got shape {tuple(mat.shape)}")


def _orthonormalize_2d(
    mat: Any,
    *,
    eps: float = 1e-8,
    rel_tol: float | None = None,
) -> Any:
    """Return a rank-revealing orthonormal column basis ``[H, k_eff]`` preserving order and dtype.

    Uses column-wise two-pass Gram-Schmidt so an earlier linearly dependent column (such as
    ``[e1, e1, e2]``) never discards later independent columns, while dropping any column whose
    orthogonal residual falls below ``max(eps, tol_scale * col_norm)`` to avoid renormalizing
    cancellation noise.
    """
    import torch

    if mat.shape[1] == 0 or mat.shape[0] == 0:
        return mat.new_zeros((mat.shape[0], 0), dtype=mat.dtype)

    tol_scale = float(eps) if rel_tol is None else max(float(eps), float(rel_tol))
    kept: list[Any] = []
    q_mat: Any | None = None

    for col_idx in range(mat.shape[1]):
        vec = mat[:, col_idx]
        orig_norm = float(vec.norm().item())
        if not (orig_norm > eps):
            continue
        col_tol = max(float(eps), tol_scale * orig_norm)
        if q_mat is not None:
            # Two-pass orthogonalization keeps Q^T Q = I to machine precision.
            vec = vec - q_mat @ (q_mat.transpose(0, 1) @ vec)
            vec = vec - q_mat @ (q_mat.transpose(0, 1) @ vec)
        v_norm = float(vec.norm().item())
        if not (v_norm > col_tol):
            continue
        kept.append(vec / v_norm)
        q_mat = torch.stack(kept, dim=1)

    if q_mat is None:
        return mat.new_zeros((mat.shape[0], 0), dtype=mat.dtype)
    return q_mat.contiguous()


def orthonormalize_basis(matrix: Any, *, eps: float = 1e-8) -> Any:
    """Return an orthonormal column basis ``[H, k_eff]`` in float32 preserving column order."""
    import torch

    mat, _ = _as_2d_basis(matrix, dtype=torch.float32)
    return _orthonormalize_2d(mat, eps=eps)


def gram_schmidt_orthogonalize(
    target_basis: Any,
    protect_basis: Any | None,
    *,
    strength: float = 1.0,
    eps: float = 1e-8,
) -> Any:
    """Project ``target_basis`` orthogonal to ``protect_basis`` and re-orthonormalize.

    Computes ``D_eff = orthonormalize(D - strength * Q_p (Q_p^T D))`` in float64 with
    scale-aware annihilation and a second Gram-Schmidt re-orthogonalization pass when
    ``strength == 1.0`` so float32 cancellation residuals never get renormalized back onto
    ``protect_basis``. Preserves 1D ``[H]`` shape when ``target_basis`` is 1D (returning a
    zero vector if fully collinear with ``protect_basis``), and returns ``[H, k_eff]`` for 2D.
    """
    import torch

    out_dtype = target_basis.dtype
    target_rel_tol = max(float(eps), 1e-12 if out_dtype == torch.float64 else 1e-5)
    target_2d, was_1d = _as_2d_basis(target_basis, dtype=torch.float64)

    if protect_basis is None or getattr(protect_basis, "numel", lambda: 0)() == 0 or strength <= 0.0:
        ortho = _orthonormalize_2d(target_2d, eps=eps, rel_tol=target_rel_tol)
    else:
        prot_rel_tol = max(
            float(eps), 1e-12 if getattr(protect_basis, "dtype", None) == torch.float64 else 1e-5
        )
        joint_rel_tol = max(target_rel_tol, prot_rel_tol)
        prot_2d, _ = _as_2d_basis(
            protect_basis.to(device=target_2d.device), dtype=torch.float64
        )
        q_prot = _orthonormalize_2d(prot_2d, eps=eps, rel_tol=prot_rel_tol)
        if q_prot.shape[1] == 0:
            ortho = _orthonormalize_2d(target_2d, eps=eps, rel_tol=target_rel_tol)
        else:
            clamped = float(max(0.0, min(1.0, strength)))
            orig_norms = target_2d.norm(dim=0)
            proj = q_prot @ (q_prot.transpose(0, 1) @ target_2d)
            residual = target_2d - clamped * proj
            tol = torch.maximum(
                orig_norms * joint_rel_tol, torch.full_like(orig_norms, float(eps))
            )
            keep = residual.norm(dim=0) > tol
            if not bool(keep.any()):
                ortho = target_2d.new_zeros((target_2d.shape[0], 0), dtype=torch.float64)
            else:
                residual = residual[:, keep]
                kept_orig_norms = orig_norms[keep]
                if clamped >= 1.0 - 1e-7:
                    # Second Gram-Schmidt pass removes residual cancellation along Q_p.
                    residual = residual - q_prot @ (q_prot.transpose(0, 1) @ residual)
                    tol2 = torch.maximum(
                        kept_orig_norms * joint_rel_tol,
                        torch.full_like(kept_orig_norms, float(eps)),
                    )
                    keep2 = residual.norm(dim=0) > tol2
                    residual = residual[:, keep2]
                ortho = _orthonormalize_2d(residual, eps=eps, rel_tol=joint_rel_tol)
                if clamped >= 1.0 - 1e-7 and ortho.shape[1] > 0:
                    # Final polish guarantees Q_p^T ortho == 0 even for ill-conditioned rank-k spans.
                    ortho = ortho - q_prot @ (q_prot.transpose(0, 1) @ ortho)
                    ortho = _orthonormalize_2d(ortho, eps=eps, rel_tol=joint_rel_tol)

    if was_1d:
        if ortho.shape[1] == 0:
            return torch.zeros(
                target_2d.shape[0], device=target_2d.device, dtype=out_dtype
            )
        return ortho[:, 0].to(dtype=out_dtype)
    return ortho.to(dtype=out_dtype)


def project_activations(activations: Any, directions: Any, *, normalize: bool = True) -> Any:
    """Project activations ``[..., H]`` onto ``directions`` (``[H]`` or ``[H, k]``) in float32.

    When ``directions`` is 1D ``[H]``, returns scalar projections of shape ``[...]``.
    When ``directions`` is 2D ``[H, k]``, returns coordinates of shape ``[..., k]``.
    """
    acts = activations.detach().float()
    dirs_2d, was_1d = _as_2d_basis(directions)
    dirs_2d = dirs_2d.to(device=acts.device)

    if acts.shape[-1] != dirs_2d.shape[0]:
        raise ValueError(
            f"Activation hidden size {acts.shape[-1]} does not match direction size "
            f"{dirs_2d.shape[0]}"
        )

    if dirs_2d.shape[1] == 0:
        out_shape = acts.shape[:-1] if was_1d else (*acts.shape[:-1], 0)
        return acts.new_zeros(out_shape)

    if normalize:
        norms = dirs_2d.norm(dim=0, keepdim=True).clamp_min(1e-8)
        dirs_2d = dirs_2d / norms

    coords = acts @ dirs_2d
    return coords.squeeze(-1) if was_1d else coords


def _reads_thinking(tokenizer: Any) -> bool:
    template = getattr(tokenizer, "chat_template", None)
    if isinstance(template, dict):
        template = template.get("default")
    if not template:
        return False
    try:
        from transformers.utils.chat_template_utils import _get_template_variables

        return "enable_thinking" in _get_template_variables(template)
    except Exception:  # noqa: BLE001
        return "enable_thinking" in str(template)


def format_prompt_for_model(
    tokenizer: Any,
    prompt: str | Sequence[Mapping[str, Any]],
    *,
    enable_thinking: bool = False,
) -> str:
    """Format a user prompt or chat turns with the tokenizer's chat template when present."""
    has_template = bool(getattr(tokenizer, "chat_template", None))
    if isinstance(prompt, str):
        if not has_template:
            return prompt
        turns: Any = [{"role": "user", "content": prompt}]
    else:
        turns = [dict(turn) for turn in prompt]
        if not has_template:
            return "\n".join(
                f"{m.get('role', 'user')}: {m.get('content', '')}" for m in turns
            ) + "\nassistant: "

    kwargs: dict[str, Any] = {"add_generation_prompt": True, "tokenize": False}
    if _reads_thinking(tokenizer):
        kwargs["enable_thinking"] = enable_thinking
    try:
        rendered = tokenizer.apply_chat_template(turns, **kwargs)
    except TypeError:
        kwargs.pop("enable_thinking", None)
        rendered = tokenizer.apply_chat_template(turns, **kwargs)
    return str(rendered)


def _extract_hidden_tensor(output: Any) -> Any:
    if isinstance(output, tuple):
        return output[0]
    if hasattr(output, "last_hidden_state"):
        return output.last_hidden_state
    return output


def _collect_residual_activations(
    model: Any,
    tokenizer: Any,
    prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    layer_entries: Sequence[tuple[int, str, Any]],
    token_position: TokenPosition = "last_prompt",
    batch_size: int = 8,
    max_length: int = 512,
    enable_thinking: bool = False,
) -> dict[int, Any]:
    """Capture per-layer residual activations over ``prompts`` in a single batched pass."""
    import torch

    from actuator.surgery.targets import input_device

    if token_position not in ("last_prompt", "mean_prompt"):
        raise ValueError(
            f"token_position must be 'last_prompt' or 'mean_prompt', got {token_position!r}"
        )
    if batch_size < 1:
        raise ValueError(f"batch_size must be >= 1, got {batch_size}")
    if max_length < 1:
        raise ValueError(f"max_length must be >= 1, got {max_length}")

    rendered = [
        format_prompt_for_model(tokenizer, prompt, enable_thinking=enable_thinking)
        for prompt in prompts
    ]

    orig_padding_side = getattr(tokenizer, "padding_side", "right")
    orig_pad_token = getattr(tokenizer, "pad_token", None)
    orig_pad_token_id = getattr(tokenizer, "pad_token_id", None)
    if tokenizer.pad_token_id is None:
        if getattr(tokenizer, "eos_token", None) is not None:
            tokenizer.pad_token = tokenizer.eos_token
        elif getattr(tokenizer, "unk_token", None) is not None:
            tokenizer.pad_token = tokenizer.unk_token
    tokenizer.padding_side = "right"

    buckets: dict[int, list[Any]] = {layer_idx: [] for layer_idx, _, _ in layer_entries}
    current_mask: list[Any] = [None]
    handles: list[Any] = []

    def _make_hook(layer_idx: int) -> Any:
        def _hook(_module: Any, _inputs: Any, output: Any) -> None:
            hidden = _extract_hidden_tensor(output)
            if hidden is None or hidden.ndim != 3:
                return
            mask = current_mask[0].to(device=hidden.device)
            if token_position == "last_prompt":
                # Works identically for right- or left-padded masks.
                seq_len = mask.shape[1]
                flipped = torch.flip(mask.long(), dims=[1])
                last_idx = (seq_len - 1 - flipped.argmax(dim=1)).clamp(0, seq_len - 1)
                batch_idx = torch.arange(hidden.shape[0], device=hidden.device)
                pooled = hidden[batch_idx, last_idx].detach().float().cpu()
            else:
                weights = mask.float().unsqueeze(-1)
                denom = weights.sum(dim=1).clamp_min(1.0)
                pooled = ((hidden.float() * weights).sum(dim=1) / denom).detach().cpu()
            buckets[layer_idx].append(pooled)

        return _hook

    dev = input_device(model)
    was_training = bool(getattr(model, "training", False))
    try:
        model.eval()
        for layer_idx, _, layer_mod in layer_entries:
            handles.append(layer_mod.register_forward_hook(_make_hook(layer_idx)))

        with torch.inference_mode():
            for start in range(0, len(rendered), batch_size):
                batch_texts = rendered[start : start + batch_size]
                encoded = tokenizer(
                    batch_texts,
                    return_tensors="pt",
                    padding=True,
                    truncation=True,
                    max_length=max_length,
                )
                input_ids = encoded["input_ids"].to(dev)
                attention_mask = encoded.get("attention_mask")
                if attention_mask is None:
                    attention_mask = torch.ones_like(input_ids)
                else:
                    attention_mask = attention_mask.to(dev)
                current_mask[0] = attention_mask
                model(input_ids=input_ids, attention_mask=attention_mask, use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
        tokenizer.padding_side = orig_padding_side
        if orig_pad_token is None and orig_pad_token_id is None:
            tokenizer.pad_token = None
        if was_training:
            model.train()

    return {
        layer_idx: torch.cat(chunks, dim=0)
        for layer_idx, chunks in buckets.items()
        if chunks
    }


def _compute_contrast_basis(
    h_pos: Any, h_neg: Any, *, rank: int
) -> tuple[Any, Any, float, list[float]]:
    """Compute rank-1 mean difference or rank-k SVD subspace from ``h_pos`` and ``h_neg``."""
    import torch

    pos_f = h_pos.float()
    neg_f = h_neg.float()
    mu_pos = pos_f.mean(dim=0)
    mu_neg = neg_f.mean(dim=0)
    mean_diff = mu_pos - mu_neg
    raw_norm = float(mean_diff.norm().item())

    if rank == 1:
        basis = orthonormalize_basis(mean_diff)
        svals = [raw_norm] if raw_norm > 0.0 else []
        return basis, mean_diff, raw_norm, svals

    # Preserve the primary mean-difference direction and augment with centered difference SVD.
    if pos_f.shape[0] == neg_f.shape[0]:
        diffs = pos_f - neg_f
        centered = diffs - diffs.mean(dim=0, keepdim=True)
    else:
        centered = torch.cat([pos_f - mu_pos.unsqueeze(0), neg_f - mu_neg.unsqueeze(0)], dim=0)

    extra_cols: list[Any] = []
    if raw_norm > 1e-8:
        extra_cols.append((mean_diff / raw_norm).unsqueeze(1))

    svals: list[float] = []
    if centered.shape[0] >= 1:
        _, singular, vh = torch.linalg.svd(centered, full_matrices=False)
        svals = [float(v) for v in singular[:rank].tolist()]
        need = min(rank, vh.shape[0])
        if need > 0:
            extra_cols.append(vh[:need].transpose(0, 1))

    if not extra_cols:
        basis = pos_f.new_zeros((pos_f.shape[1], 0), dtype=torch.float32)
        return basis, mean_diff, raw_norm, svals

    combined = torch.cat(extra_cols, dim=1)
    basis = orthonormalize_basis(combined)[:, :rank].contiguous()
    return basis, mean_diff, raw_norm, svals


def _compute_retain_basis(h_retain: Any, *, max_rank: int | None = None) -> Any:
    """Compute top principal subspace of harmless activations for biprojection."""
    import torch

    ret_f = h_retain.float()
    if ret_f.ndim != 2 or ret_f.shape[0] == 0:
        return ret_f.new_zeros((ret_f.shape[-1], 0), dtype=torch.float32)
    target_k = max_rank if max_rank is not None else min(8, ret_f.shape[0], ret_f.shape[1])
    target_k = max(1, min(int(target_k), ret_f.shape[0], ret_f.shape[1]))
    _, _, vh = torch.linalg.svd(ret_f, full_matrices=False)
    return orthonormalize_basis(vh[:target_k].transpose(0, 1))


def extract_directions(
    model: Any,
    tokenizer: Any,
    pos_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    neg_prompts: Sequence[str | Sequence[Mapping[str, Any]]],
    *,
    retain_prompts: Sequence[str | Sequence[Mapping[str, Any]]] | None = None,
    rank: int = 1,
    token_position: TokenPosition = "last_prompt",
    batch_size: int = 8,
    max_length: int = 512,
    layer_indices: Sequence[int] | None = None,
    retain_rank: int | None = None,
    enable_thinking: bool = False,
) -> DirectionBundle:
    """Extract per-layer contrastive direction bases in one batched no-grad forward pass."""
    from actuator.surgery.targets import discover_decoder_layers, infer_hidden_size

    if not pos_prompts:
        raise ActuatorRefusal("pos_prompts must contain at least one prompt.")
    if not neg_prompts:
        raise ActuatorRefusal("neg_prompts must contain at least one prompt.")
    if rank < 1:
        raise ActuatorRefusal(f"rank must be >= 1, got {rank}.")

    all_layers = discover_decoder_layers(model)
    hidden_size = infer_hidden_size(model, [mod for _, _, mod in all_layers])
    if layer_indices is not None:
        wanted = {int(i) for i in layer_indices}
        selected = [entry for entry in all_layers if entry[0] in wanted]
    else:
        selected = all_layers

    if not selected:
        raise ActuatorRefusal("No decoder layers matched layer_indices for direction extraction.")

    combined_prompts: list[Any] = list(pos_prompts) + list(neg_prompts)
    n_pos = len(pos_prompts)
    n_neg = len(neg_prompts)
    n_ret = len(retain_prompts) if retain_prompts else 0
    if retain_prompts:
        combined_prompts.extend(retain_prompts)

    acts = _collect_residual_activations(
        model,
        tokenizer,
        combined_prompts,
        layer_entries=selected,
        token_position=token_position,
        batch_size=batch_size,
        max_length=max_length,
        enable_thinking=enable_thinking,
    )

    directions: dict[int, Any] = {}
    retain_bases: dict[int, Any] = {}
    raw_norms: dict[int, float] = {}
    mean_diffs: dict[int, Any] = {}
    singular_values: dict[int, list[float]] = {}

    for layer_idx, _, _ in selected:
        layer_acts = acts.get(layer_idx)
        if layer_acts is None:
            continue
        h_pos = layer_acts[:n_pos]
        h_neg = layer_acts[n_pos : n_pos + n_neg]
        basis, mean_diff, norm_val, svals = _compute_contrast_basis(h_pos, h_neg, rank=rank)
        directions[layer_idx] = basis
        mean_diffs[layer_idx] = mean_diff
        raw_norms[layer_idx] = norm_val
        singular_values[layer_idx] = svals
        if n_ret > 0:
            h_ret = layer_acts[n_pos + n_neg :]
            retain_bases[layer_idx] = _compute_retain_basis(h_ret, max_rank=retain_rank)

    return DirectionBundle(
        directions=directions,
        retain=retain_bases,
        hidden_size=hidden_size,
        num_layers=len(all_layers),
        rank=rank,
        token_position=token_position,
        pos_count=n_pos,
        neg_count=n_neg,
        retain_count=n_ret,
        raw_norms=raw_norms,
        mean_diffs=mean_diffs,
        singular_values=singular_values,
    )
