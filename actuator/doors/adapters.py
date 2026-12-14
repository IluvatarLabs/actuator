"""LoRA adapter inspection, compatibility checks, and weight-free composition.

Supports two exact adapter-combination modes directly on PEFT safetensors
without loading base-model weights onto a GPU:

- :func:`compose_lora_soup` — weighted combination via exact rank concatenation
  (``method="cat"``) or exact QR-reduced truncated SVD (``method="svd"``).
  PEFT's ``linear`` mode is explicitly refused because averaging ``A`` and ``B``
  separately introduces cross-terms ``B_i @ A_j`` that corrupt the combined
  update.
- :func:`compose_super_adapter` — multi-harness orthogonal rank concatenation
  via ``cat`` with pairwise ``Delta W`` cosine reporting and non-orthogonality
  warnings.

Zero ``torch``, ``peft``, or ``safetensors`` imports occur at module import
time so CLI validation, compatibility checks, and metadata inspection remain
instantaneous in base installs.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from collections import Counter
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

from actuator.errors import ActuatorRefusal, install_command
from actuator.recipes.stages import intersect_acl_scopes, validate_acl_scope

__all__ = [
    "AdapterCompositionError",
    "AdapterMetadata",
    "compose_lora_soup",
    "compose_super_adapter",
    "compute_pairwise_lora_cosine",
    "inspect_adapter",
    "validate_adapter_compatibility",
]

_QUANTIZED_LINEAGES = frozenset({"nf4", "affine4"})
_FULL_PRECISION_LINEAGES = frozenset({"bf16", "fp16"})
_VALID_LINEAGES = frozenset({"bf16", "fp16", "nf4", "affine4", "unknown"})

_LORA_A_RE = re.compile(r"^(?P<prefix>.+?)\.lora_A(?:\.[^.]+)?\.weight$")
_LORA_B_RE = re.compile(r"^(?P<prefix>.+?)\.lora_B(?:\.[^.]+)?\.weight$")
_LORA_EMB_A_RE = re.compile(r"^(?P<prefix>.+?)\.lora_embedding_A(?:\.[^.]+)?$")
_LORA_EMB_B_RE = re.compile(r"^(?P<prefix>.+?)\.lora_embedding_B(?:\.[^.]+)?$")

_SUPER_ADAPTER_COSINE_WARN = 0.1


class AdapterCompositionError(ActuatorRefusal, ValueError):
    """Actionable refusal raised when adapters cannot be inspected or composed."""


@dataclass(frozen=True)
class AdapterMetadata:
    """Pure-JSON metadata describing a saved PEFT LoRA adapter directory."""

    path: Path
    base_model: str
    r: int
    lora_alpha: float
    target_modules: tuple[str, ...]
    use_rslora: bool
    use_dora: bool
    modules_to_save: tuple[str, ...]
    precision_lineage: str
    acl_scope: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": str(self.path),
            "base_model": self.base_model,
            "r": self.r,
            "lora_alpha": self.lora_alpha,
            "target_modules": list(self.target_modules),
            "use_rslora": self.use_rslora,
            "use_dora": self.use_dora,
            "modules_to_save": list(self.modules_to_save),
            "precision_lineage": self.precision_lineage,
            "acl_scope": self.acl_scope,
        }


def _read_json_dict(path: Path) -> dict[str, Any] | None:
    if not path.is_file():
        return None
    try:
        loaded = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError):
        return None
    return loaded if isinstance(loaded, dict) else None


def _normalize_str_tuple(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        text = raw.strip()
        return (text,) if text else ()
    if isinstance(raw, (list, tuple, set)):
        items = [str(item).strip() for item in raw if str(item).strip()]
        return tuple(sorted(dict.fromkeys(items)))
    return ()


def _normalize_precision_lineage(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    token = raw.strip().lower()
    if token in ("bf16", "bfloat16"):
        return "bf16"
    if token in ("fp16", "float16", "half"):
        return "fp16"
    if token in ("nf4", "4bit", "4-bit", "qlora", "bnb_4bit"):
        return "nf4"
    if token in ("affine4", "mlx_4bit", "mlx4"):
        return "affine4"
    return token if token in _VALID_LINEAGES else "unknown"


def _precision_from_receipt(receipt: Mapping[str, Any]) -> str:
    for section_key in ("run", "recipe"):
        section = receipt.get(section_key)
        if not isinstance(section, Mapping):
            continue
        quant = section.get("quantization")
        if quant:
            resolved = _normalize_precision_lineage(str(quant))
            if resolved != "unknown":
                return resolved
        dtype = section.get("dtype")
        if dtype:
            resolved = _normalize_precision_lineage(str(dtype))
            if resolved != "unknown":
                return resolved
        training = section.get("training")
        if isinstance(training, Mapping):
            t_dtype = training.get("dtype")
            if t_dtype:
                resolved = _normalize_precision_lineage(str(t_dtype))
                if resolved != "unknown":
                    return resolved
    return _normalize_precision_lineage(receipt.get("precision_lineage"))


def _resolve_precision_lineage(
    cfg: Mapping[str, Any],
    composition: Mapping[str, Any] | None,
    receipt: Mapping[str, Any] | None,
) -> str:
    for candidate in (
        cfg.get("precision_lineage"),
        cfg.get("quantization"),
        cfg.get("dtype"),
        composition.get("precision_lineage") if composition else None,
    ):
        resolved = _normalize_precision_lineage(candidate)
        if resolved != "unknown":
            return resolved
    if receipt is not None:
        resolved = _precision_from_receipt(receipt)
        if resolved != "unknown":
            return resolved
    return "unknown"


def _resolve_acl_scope(
    cfg: Mapping[str, Any],
    composition: Mapping[str, Any] | None,
    receipt: Mapping[str, Any] | None,
) -> str:
    for candidate in (
        cfg.get("acl_scope"),
        composition.get("acl_scope") if composition else None,
        receipt.get("acl_scope") if receipt else None,
    ):
        if isinstance(candidate, str) and candidate.strip():
            return candidate.strip()
    return "org"


def inspect_adapter(adapter_dir: Path | str) -> AdapterMetadata:
    """Read PEFT ``adapter_config.json`` and sibling metadata with pure stdlib JSON."""
    root = Path(adapter_dir).expanduser()
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise AdapterCompositionError(
            f"Adapter directory {root} is missing adapter_config.json."
        )
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterCompositionError(
            f"Could not read {cfg_path}: {exc}"
        ) from exc
    if not isinstance(cfg, dict):
        raise AdapterCompositionError(
            f"Expected JSON object in {cfg_path}, got {type(cfg).__name__}."
        )

    composition = _read_json_dict(root / "adapter_composition.json")
    receipt = _read_json_dict(root / "receipt.json") or _read_json_dict(root.parent / "receipt.json")

    raw_r = cfg.get("r", 0)
    try:
        rank = int(raw_r)
    except (TypeError, ValueError) as exc:
        raise AdapterCompositionError(
            f"{cfg_path}: invalid LoRA rank r={raw_r!r}."
        ) from exc

    raw_alpha = cfg.get("lora_alpha", rank)
    try:
        lora_alpha = float(raw_alpha)
    except (TypeError, ValueError) as exc:
        raise AdapterCompositionError(
            f"{cfg_path}: invalid lora_alpha={raw_alpha!r}."
        ) from exc

    return AdapterMetadata(
        path=root,
        base_model=str(cfg.get("base_model_name_or_path") or "").strip(),
        r=rank,
        lora_alpha=lora_alpha,
        target_modules=_normalize_str_tuple(cfg.get("target_modules")),
        use_rslora=bool(cfg.get("use_rslora", False)),
        use_dora=bool(cfg.get("use_dora", False)),
        modules_to_save=_normalize_str_tuple(cfg.get("modules_to_save")),
        precision_lineage=_resolve_precision_lineage(cfg, composition, receipt),
        acl_scope=_resolve_acl_scope(cfg, composition, receipt),
    )


def validate_adapter_compatibility(
    metas: Sequence[AdapterMetadata],
    *,
    mode: Literal["lora_soup", "super_adapter"],
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    method: Literal["cat", "svd"] | None = None,
    svd_rank: int | None = None,
    allow_rslora_rescale: bool = False,
) -> tuple[list[str], list[str]]:
    """Validate adapter compatibility prior to composition.

    Returns ``(errors, warnings)``. Any non-empty ``errors`` list means
    composition must be refused.
    """
    errors: list[str] = []
    warnings: list[str] = []

    if mode not in ("lora_soup", "super_adapter"):
        errors.append(f"Unsupported composition mode {mode!r}; expected 'lora_soup' or 'super_adapter'.")
        return errors, warnings

    effective_method = "cat" if mode == "super_adapter" else (method or "cat")
    if effective_method == "linear":
        errors.append(
            "PEFT linear LoRA combination is refused because averaging A and B separately "
            "introduces B_i @ A_j cross-terms; use method='cat' or method='svd'."
        )
    elif effective_method not in ("cat", "svd"):
        errors.append(f"Unsupported combination method {effective_method!r}; expected 'cat' or 'svd'.")

    if len(metas) < 2:
        errors.append(f"Adapter composition requires at least 2 adapters, got {len(metas)}.")
        return errors, warnings

    # Base model identity and valid positive ranks.
    missing_base = [str(m.path) for m in metas if not m.base_model]
    if missing_base:
        errors.append(
            f"Missing base_model_name_or_path in adapter_config.json for: {', '.join(missing_base)}."
        )
    base_models = sorted({m.base_model for m in metas if m.base_model})
    if len(base_models) > 1:
        errors.append(
            f"Adapters were trained on different base models ({', '.join(base_models)}); "
            "all composed adapters must share an identical base_model."
        )

    for meta in metas:
        if meta.r <= 0:
            errors.append(f"Adapter {meta.path} has non-positive rank r={meta.r}.")
        if not math.isfinite(meta.lora_alpha) or meta.lora_alpha <= 0.0:
            errors.append(f"Adapter {meta.path} has invalid lora_alpha={meta.lora_alpha!r}.")

    # ACL scope intersection & target bound.
    valid_scopes: list[str] = []
    for meta in metas:
        try:
            valid_scopes.append(validate_acl_scope(meta.acl_scope))
        except ValueError as exc:
            errors.append(f"Adapter {meta.path}: {exc}")

    if len(valid_scopes) == len(metas):
        shared_scope = intersect_acl_scopes(valid_scopes)
        if shared_scope is None:
            errors.append(
                f"Incompatible acl_scope values ({', '.join(valid_scopes)}): disjoint tenant or "
                "group scopes cannot be composed into one adapter."
            )
        elif target_acl_scope is not None:
            try:
                clean_target = validate_acl_scope(target_acl_scope)
            except ValueError as exc:
                errors.append(f"Invalid target_acl_scope: {exc}")
            else:
                if intersect_acl_scopes([shared_scope, clean_target]) != clean_target:
                    errors.append(
                        f"Composed ACL scope {shared_scope!r} is more restricted than "
                        f"target_acl_scope {clean_target!r}; refusing cross-scope widening."
                    )

    # DoRA and rsLoRA guards (PEFT cat/svd overwrites lora_alpha=new_rank and ignores DoRA magnitudes).
    dora_adapters = [str(m.path) for m in metas if m.use_dora]
    if dora_adapters:
        errors.append(
            f"DoRA adapters cannot be composed without base weights ({', '.join(dora_adapters)})."
        )

    rslora_adapters = [str(m.path) for m in metas if m.use_rslora]
    if rslora_adapters:
        if allow_rslora_rescale:
            warnings.append(
                f"Rescaling rsLoRA adapters ({', '.join(rslora_adapters)}) using alpha/sqrt(r) "
                "and writing a standard LoRA adapter (use_rslora=false, lora_alpha=new_rank)."
            )
        else:
            errors.append(
                f"Adapters using use_rslora=true ({', '.join(rslora_adapters)}) are refused by "
                "default because rank-concatenated outputs set lora_alpha=r (alpha/r scaling); "
                "pass allow_rslora_rescale=True to fold alpha/sqrt(r) explicitly."
            )

    # modules_to_save conflict check.
    mts_counts = Counter(mod for meta in metas for mod in meta.modules_to_save)
    conflicting_mts = sorted(mod for mod, count in mts_counts.items() if count > 1)
    if conflicting_mts:
        errors.append(
            f"Conflicting modules_to_save targeted by multiple adapters: {', '.join(conflicting_mts)}."
        )
    elif mts_counts:
        warnings.append(
            f"Non-LoRA modules_to_save ({', '.join(sorted(mts_counts))}) will be copied from "
            "their single owning adapter without merging."
        )

    # Precision lineage compatibility (no mixing 4-bit QLoRA / affine4 with 16-bit LoRA).
    lineages = {m.precision_lineage for m in metas}
    known_lineages = lineages - {"unknown"}
    quantized_present = known_lineages & _QUANTIZED_LINEAGES
    full_present = known_lineages & _FULL_PRECISION_LINEAGES
    if quantized_present and full_present:
        errors.append(
            f"Mixed precision lineage ({', '.join(sorted(known_lineages))}): cannot compose "
            "4-bit quantized adapters (nf4/affine4) with 16-bit full-precision adapters (bf16/fp16)."
        )
    elif len(quantized_present) > 1:
        errors.append(
            f"Mixed quantized precision lineages ({', '.join(sorted(quantized_present))}): "
            "nf4 and affine4 adapters cannot be composed."
        )
    elif len(full_present) > 1:
        warnings.append(
            f"Mixed 16-bit lineages ({', '.join(sorted(full_present))}): math runs in float32 "
            "and outputs in the first adapter's dtype."
        )
    if "unknown" in lineages and known_lineages:
        warnings.append(
            "One or more adapters have precision_lineage='unknown'; verify all inputs share "
            "the same quantization regime."
        )

    # Rank budget enforcement.
    if max_lora_rank is not None:
        if max_lora_rank <= 0:
            errors.append(f"max_lora_rank must be positive, got {max_lora_rank}.")
        elif effective_method == "cat":
            total_rank = sum(max(0, m.r) for m in metas)
            if total_rank > max_lora_rank:
                errors.append(
                    f"Concatenated rank sum(r)={total_rank} exceeds max_lora_rank={max_lora_rank}; "
                    f"use method='svd' with svd_rank<={max_lora_rank} or increase max_lora_rank."
                )
        elif effective_method == "svd":
            target_rank = svd_rank if svd_rank is not None else max((m.r for m in metas), default=0)
            if target_rank <= 0:
                errors.append(f"svd_rank must be positive, got {target_rank}.")
            elif target_rank > max_lora_rank:
                errors.append(
                    f"Requested svd_rank={target_rank} exceeds max_lora_rank={max_lora_rank}."
                )

    if mode == "super_adapter" and len(metas) != 3:
        warnings.append(
            f"super_adapter received {len(metas)} adapters; the default weight=0.5 heuristic "
            "was calibrated for 3 near-orthogonal adapters — tune weights on dev."
        )

    return errors, warnings


def _require_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:
        command = install_command("trl")
        raise AdapterCompositionError(
            f"Adapter tensor composition needs PyTorch ({exc.name} is missing): run {command}.",
            code="engine_missing",
            facts={"part": "torch"},
            remedies=({"command": command},),
        ) from exc
    return torch


def _sha256_file(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(65536), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _load_adapter_weights(adapter_dir: Path) -> tuple[dict[str, Any], Path]:
    torch = _require_torch()
    sf_path = adapter_dir / "adapter_model.safetensors"
    if sf_path.is_file():
        try:
            from safetensors.torch import load_file
        except ModuleNotFoundError as exc:
            command = install_command("trl")
            raise AdapterCompositionError(
                f"Reading {sf_path.name} needs safetensors ({exc.name} is missing): run {command}.",
                code="engine_missing",
                facts={"part": "safetensors"},
                remedies=({"command": command},),
            ) from exc
        return dict(load_file(str(sf_path), device="cpu")), sf_path

    bin_path = adapter_dir / "adapter_model.bin"
    if bin_path.is_file():
        loaded = torch.load(str(bin_path), map_location="cpu", weights_only=True)
        if not isinstance(loaded, dict):
            raise AdapterCompositionError(
                f"Expected state dict in {bin_path}, got {type(loaded).__name__}."
            )
        return dict(loaded), bin_path

    raise AdapterCompositionError(
        f"Adapter directory {adapter_dir} contains neither adapter_model.safetensors nor adapter_model.bin."
    )


def _extract_lora_pairs(
    tensors: Mapping[str, Any], adapter_dir: Path
) -> tuple[dict[str, tuple[str, Any, Any]], dict[str, Any]]:
    """Split an adapter state dict into ``{prefix: (kind, A, B)}`` and non-LoRA tensors."""
    a_map: dict[str, tuple[str, Any]] = {}
    b_map: dict[str, tuple[str, Any]] = {}
    other: dict[str, Any] = {}

    for key, tensor in tensors.items():
        if (m := _LORA_A_RE.match(key)) is not None:
            prefix = m.group("prefix")
            if prefix in a_map:
                raise AdapterCompositionError(
                    f"Multiple lora_A tensors for {prefix!r} in {adapter_dir}; "
                    "save a single active adapter per directory before composing."
                )
            a_map[prefix] = ("linear", tensor)
        elif (m := _LORA_B_RE.match(key)) is not None:
            prefix = m.group("prefix")
            if prefix in b_map:
                raise AdapterCompositionError(
                    f"Multiple lora_B tensors for {prefix!r} in {adapter_dir}; "
                    "save a single active adapter per directory before composing."
                )
            b_map[prefix] = ("linear", tensor)
        elif (m := _LORA_EMB_A_RE.match(key)) is not None:
            prefix = m.group("prefix")
            if prefix in a_map:
                raise AdapterCompositionError(
                    f"Multiple lora_embedding_A tensors for {prefix!r} in {adapter_dir}."
                )
            a_map[prefix] = ("embedding", tensor)
        elif (m := _LORA_EMB_B_RE.match(key)) is not None:
            prefix = m.group("prefix")
            if prefix in b_map:
                raise AdapterCompositionError(
                    f"Multiple lora_embedding_B tensors for {prefix!r} in {adapter_dir}."
                )
            b_map[prefix] = ("embedding", tensor)
        else:
            other[key] = tensor

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise AdapterCompositionError(
            f"Unpaired LoRA weights in {adapter_dir}: missing B for {missing_b[:5]}, "
            f"missing A for {missing_a[:5]}."
        )

    pairs: dict[str, tuple[str, Any, Any]] = {}
    for prefix in sorted(a_map):
        kind_a, mat_a = a_map[prefix]
        kind_b, mat_b = b_map[prefix]
        if kind_a != kind_b:
            raise AdapterCompositionError(
                f"Mismatched LoRA tensor kind for {prefix} in {adapter_dir}: {kind_a} vs {kind_b}."
            )
        if mat_a.ndim != 2 or mat_b.ndim != 2:
            raise AdapterCompositionError(
                f"Unsupported non-2D LoRA tensor for {prefix} in {adapter_dir}: "
                f"A={tuple(mat_a.shape)}, B={tuple(mat_b.shape)}."
            )
        if mat_a.shape[0] != mat_b.shape[1]:
            raise AdapterCompositionError(
                f"Rank mismatch for {prefix} in {adapter_dir}: "
                f"A={tuple(mat_a.shape)}, B={tuple(mat_b.shape)}."
            )
        pairs[prefix] = (kind_a, mat_a, mat_b)
    return pairs, other


def _match_pattern(prefix: str, pattern_map: Mapping[str, Any] | None) -> Any | None:
    if not isinstance(pattern_map, Mapping) or not pattern_map:
        return None
    if prefix in pattern_map:
        return pattern_map[prefix]
    for pat, value in pattern_map.items():
        pat_str = str(pat)
        if prefix.endswith(pat_str) or re.search(rf"(?:^|\.){re.escape(pat_str)}$", prefix):
            return value
    return None


def _module_scaling(prefix: str, r_actual: int, raw_cfg: Mapping[str, Any]) -> float:
    alpha_override = _match_pattern(prefix, raw_cfg.get("alpha_pattern"))
    alpha = float(alpha_override) if alpha_override is not None else float(raw_cfg.get("lora_alpha", r_actual))
    if bool(raw_cfg.get("use_rslora", False)):
        return alpha / math.sqrt(float(r_actual))
    return alpha / float(r_actual)


def _adapter_labels(adapter_dirs: Sequence[Path]) -> list[str]:
    names = [Path(d).expanduser().name or str(d) for d in adapter_dirs]
    if len(set(names)) == len(names):
        return names
    return [f"{idx}:{name}" for idx, name in enumerate(names)]


def compute_pairwise_lora_cosine(adapter_dirs: Sequence[Path | str]) -> dict[str, float]:
    """Compute exact flattened ``Delta W`` Frobenius cosine similarity between adapter pairs.

    Uses the cyclic trace identity
    ``<B_i A_i, B_j A_j>_F = sum((B_i^T B_j) * (A_i A_j^T))`` so full
    ``(out, in)`` dense updates are never materialized in memory and differing
    adapter ranks are handled identically.
    """
    torch = _require_torch()
    dirs = [Path(d).expanduser() for d in adapter_dirs]
    if len(dirs) < 2:
        return {}

    labels = _adapter_labels(dirs)
    loaded_pairs: list[dict[str, tuple[str, Any, Any]]] = []
    loaded_cfgs: list[dict[str, Any]] = []
    for path in dirs:
        cfg_path = path / "adapter_config.json"
        cfg = _read_json_dict(cfg_path)
        if cfg is None:
            raise AdapterCompositionError(f"Missing or unreadable {cfg_path}.")
        tensors, _ = _load_adapter_weights(path)
        pairs, _ = _extract_lora_pairs(tensors, path)
        loaded_pairs.append(pairs)
        loaded_cfgs.append(cfg)

    # Precompute per-adapter Frobenius norms squared in float64.
    norms_sq: list[float] = []
    for pairs, cfg in zip(loaded_pairs, loaded_cfgs, strict=True):
        total_sq = 0.0
        for prefix, (_kind, mat_a, mat_b) in pairs.items():
            scale = _module_scaling(prefix, int(mat_a.shape[0]), cfg)
            a64 = mat_a.detach().to(dtype=torch.float64, device="cpu")
            b64 = mat_b.detach().to(dtype=torch.float64, device="cpu")
            gram_b = b64.T @ b64
            gram_a = a64 @ a64.T
            total_sq += (scale * scale) * float((gram_b * gram_a).sum().item())
        norms_sq.append(max(0.0, total_sq))

    result: dict[str, float] = {}
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            key = f"{labels[i]}::{labels[j]}"
            denom = math.sqrt(norms_sq[i]) * math.sqrt(norms_sq[j])
            if denom <= 0.0:
                result[key] = 0.0
                continue
            shared_prefixes = sorted(set(loaded_pairs[i]) & set(loaded_pairs[j]))
            dot = 0.0
            for prefix in shared_prefixes:
                _, a_i, b_i = loaded_pairs[i][prefix]
                _, a_j, b_j = loaded_pairs[j][prefix]
                if a_i.shape[1] != a_j.shape[1] or b_i.shape[0] != b_j.shape[0]:
                    raise AdapterCompositionError(
                        f"Tensor shape mismatch for {prefix} between {dirs[i]} and {dirs[j]}: "
                        f"A={tuple(a_i.shape)} vs {tuple(a_j.shape)}, "
                        f"B={tuple(b_i.shape)} vs {tuple(b_j.shape)}."
                    )
                s_i = _module_scaling(prefix, int(a_i.shape[0]), loaded_cfgs[i])
                s_j = _module_scaling(prefix, int(a_j.shape[0]), loaded_cfgs[j])
                a_i64 = a_i.detach().to(dtype=torch.float64, device="cpu")
                b_i64 = b_i.detach().to(dtype=torch.float64, device="cpu")
                a_j64 = a_j.detach().to(dtype=torch.float64, device="cpu")
                b_j64 = b_j.detach().to(dtype=torch.float64, device="cpu")
                gram_b = b_i64.T @ b_j64
                gram_a = a_i64 @ a_j64.T
                dot += (s_i * s_j) * float((gram_b * gram_a).sum().item())
            cos = max(-1.0, min(1.0, dot / denom))
            result[key] = cos
    return result


def _qr_reduced_svd(mat_b: Any, mat_a: Any, target_rank: int) -> tuple[Any, Any]:
    """Compute exact rank-``target_rank`` truncated SVD of ``mat_b @ mat_a`` via QR reduction.

    ``mat_b`` has shape ``(out_dim, r_sum)`` and ``mat_a`` has shape
    ``(r_sum, in_dim)`` in float32. Returns ``(new_a, new_b)`` with shapes
    ``(target_rank, in_dim)`` and ``(out_dim, target_rank)`` matching PEFT's
    factorization ``B_new = U @ diag(S)``, ``A_new = Vh``.
    """
    torch = _require_torch()
    out_dim = mat_b.shape[0]
    in_dim = mat_a.shape[1]

    if float(mat_a.abs().max().item()) == 0.0 or float(mat_b.abs().max().item()) == 0.0:
        return (
            torch.zeros((target_rank, in_dim), dtype=torch.float32),
            torch.zeros((out_dim, target_rank), dtype=torch.float32),
        )

    q_b, r_b = torch.linalg.qr(mat_b, mode="reduced")
    q_a, r_a = torch.linalg.qr(mat_a.T, mode="reduced")
    core = r_b @ r_a.T
    u_m, singular_vals, vh_m = torch.linalg.svd(core, full_matrices=False)

    keep = min(target_rank, int(singular_vals.shape[0]))
    u_full = (q_b @ u_m[:, :keep]) * singular_vals[:keep].unsqueeze(0)
    vh_full = vh_m[:keep, :] @ q_a.T

    if keep < target_rank:
        new_b = torch.zeros((out_dim, target_rank), dtype=torch.float32)
        new_a = torch.zeros((target_rank, in_dim), dtype=torch.float32)
        new_b[:, :keep] = u_full
        new_a[:keep, :] = vh_full
        return new_a, new_b
    return vh_full, u_full


def _merge_target_modules(raw_cfgs: Sequence[Mapping[str, Any]]) -> Any:
    raw_targets = [cfg.get("target_modules") for cfg in raw_cfgs]
    if all(isinstance(t, str) for t in raw_targets):
        unique = list(dict.fromkeys(str(t) for t in raw_targets))
        if len(unique) == 1:
            return unique[0]
        return "|".join(f"({t})" for t in unique)
    merged: list[str] = []
    for t in raw_targets:
        if isinstance(t, str):
            merged.append(t)
        elif isinstance(t, (list, tuple, set)):
            merged.extend(str(item) for item in t)
    return sorted(dict.fromkeys(m for m in merged if m))


def _compose_adapters_impl(
    adapter_dirs: Sequence[Path | str],
    *,
    weights: Sequence[float],
    out_dir: Path | str,
    mode: Literal["lora_soup", "super_adapter"],
    method: Literal["cat", "svd"],
    svd_rank: int | None = None,
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    allow_rslora_rescale: bool = False,
    extra_warnings: Sequence[str] = (),
) -> dict[str, Any]:
    if method == "linear":
        raise AdapterCompositionError(
            "PEFT linear LoRA combination is refused because averaging A and B separately "
            "introduces B_i @ A_j cross-terms; use method='cat' or method='svd'."
        )
    if method not in ("cat", "svd"):
        raise AdapterCompositionError(
            f"Unsupported combination method {method!r}; expected 'cat' or 'svd'."
        )

    dirs = [Path(d).expanduser() for d in adapter_dirs]
    weight_list = [float(w) for w in weights]
    if len(weight_list) != len(dirs):
        raise AdapterCompositionError(
            f"weights length ({len(weight_list)}) must match adapter_dirs length ({len(dirs)})."
        )
    if any(not math.isfinite(w) for w in weight_list):
        raise AdapterCompositionError("All adapter weights must be finite numbers.")

    metas = [inspect_adapter(path) for path in dirs]
    errors, warnings = validate_adapter_compatibility(
        metas,
        mode=mode,
        target_acl_scope=target_acl_scope,
        max_lora_rank=max_lora_rank,
        method=method,
        svd_rank=svd_rank,
        allow_rslora_rescale=allow_rslora_rescale,
    )
    if errors:
        raise AdapterCompositionError(
            "Cannot compose adapters:\n- " + "\n- ".join(errors)
        )
    warnings = list(warnings) + [w for w in extra_warnings if w not in warnings]

    torch = _require_torch()
    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError as exc:
        command = install_command("trl")
        raise AdapterCompositionError(
            f"Saving adapter_model.safetensors needs safetensors ({exc.name} is missing): run {command}.",
            code="engine_missing",
            facts={"part": "safetensors"},
            remedies=({"command": command},),
        ) from exc

    pairwise_cosine = compute_pairwise_lora_cosine(dirs)
    max_abs_cos = max((abs(v) for v in pairwise_cosine.values()), default=0.0)
    if mode == "super_adapter" and max_abs_cos > _SUPER_ADAPTER_COSINE_WARN:
        w_label = (
            "default weight=0.5"
            if all(math.isclose(w, 0.5) for w in weight_list)
            else f"uniform weight={weight_list[0]:g}"
        )
        warnings.append(
            f"Pairwise adapter |cosine| reached {max_abs_cos:.4f} (> {_SUPER_ADAPTER_COSINE_WARN}); "
            f"adapters are not near-orthogonal and {w_label} may cause interference — tune weights on dev."
        )

    raw_cfgs: list[dict[str, Any]] = []
    loaded_pairs: list[dict[str, tuple[str, Any, Any]]] = []
    non_lora_tensors: dict[str, Any] = {}
    input_records: list[dict[str, Any]] = []

    for meta, path in zip(metas, dirs, strict=True):
        cfg = _read_json_dict(path / "adapter_config.json")
        if cfg is None:
            raise AdapterCompositionError(f"Missing or unreadable {path / 'adapter_config.json'}.")
        tensors, weight_file = _load_adapter_weights(path)
        pairs, other = _extract_lora_pairs(tensors, path)
        raw_cfgs.append(cfg)
        loaded_pairs.append(pairs)
        for key, tensor in other.items():
            if key in non_lora_tensors:
                raise AdapterCompositionError(
                    f"Conflicting non-LoRA tensor key {key!r} present in multiple adapters."
                )
            non_lora_tensors[key] = tensor
        input_records.append(
            {
                "path": str(path),
                "weights_file": weight_file.name,
                "weights_sha256": _sha256_file(weight_file),
                "config_sha256": _sha256_file(path / "adapter_config.json"),
                "r": meta.r,
                "lora_alpha": meta.lora_alpha,
                "acl_scope": meta.acl_scope,
                "precision_lineage": meta.precision_lineage,
            }
        )

    all_prefixes = sorted({prefix for pairs in loaded_pairs for prefix in pairs})
    if not all_prefixes:
        raise AdapterCompositionError("No LoRA A/B weight pairs found in the input adapters.")

    # Infer output dtype from the first adapter's first LoRA tensor.
    first_prefix = next(iter(loaded_pairs[0])) if loaded_pairs[0] else all_prefixes[0]
    out_dtype = (
        loaded_pairs[0][first_prefix][1].dtype
        if first_prefix in loaded_pairs[0]
        else next(pairs[first_prefix][1].dtype for pairs in loaded_pairs if first_prefix in pairs)
    )

    if method == "cat":
        layer_rank_sums = [
            sum(int(pairs[prefix][1].shape[0]) for pairs in loaded_pairs if prefix in pairs)
            for prefix in all_prefixes
        ]
        effective_rank = max(sum(m.r for m in metas), max(layer_rank_sums))
        if max_lora_rank is not None and effective_rank > max_lora_rank:
            raise AdapterCompositionError(
                f"Effective concatenated rank {effective_rank} exceeds max_lora_rank={max_lora_rank}."
            )
    else:
        effective_rank = int(svd_rank) if svd_rank is not None else max(m.r for m in metas)
        if effective_rank <= 0:
            raise AdapterCompositionError(f"svd_rank must be positive, got {effective_rank}.")
        if max_lora_rank is not None and effective_rank > max_lora_rank:
            raise AdapterCompositionError(
                f"Requested svd_rank={effective_rank} exceeds max_lora_rank={max_lora_rank}."
            )

    out_tensors: dict[str, Any] = {}
    for prefix in all_prefixes:
        present: list[tuple[str, Any, Any, float]] = []
        kind_ref: str | None = None
        in_dim_ref: int | None = None
        out_dim_ref: int | None = None

        for idx, (pairs, cfg, weight) in enumerate(
            zip(loaded_pairs, raw_cfgs, weight_list, strict=True)
        ):
            if prefix not in pairs:
                continue
            kind, mat_a, mat_b = pairs[prefix]
            if kind_ref is None:
                kind_ref = kind
                in_dim_ref = int(mat_a.shape[1])
                out_dim_ref = int(mat_b.shape[0])
            else:
                if kind != kind_ref:
                    raise AdapterCompositionError(
                        f"Adapter {dirs[idx]} has conflicting LoRA kind for {prefix}: {kind} vs {kind_ref}."
                    )
                if int(mat_a.shape[1]) != in_dim_ref or int(mat_b.shape[0]) != out_dim_ref:
                    raise AdapterCompositionError(
                        f"Shape mismatch for {prefix} in {dirs[idx]}: "
                        f"expected ({out_dim_ref}, {in_dim_ref}), got ({mat_b.shape[0]}, {mat_a.shape[1]})."
                    )
            scale = _module_scaling(prefix, int(mat_a.shape[0]), cfg)
            present.append((kind, mat_a, mat_b, weight * scale))

        assert kind_ref is not None and in_dim_ref is not None and out_dim_ref is not None
        scaled_as = [
            mat_a.detach().to(dtype=torch.float32, device="cpu") * factor
            for _, mat_a, _, factor in present
        ]
        bs = [mat_b.detach().to(dtype=torch.float32, device="cpu") for _, _, mat_b, _ in present]
        cat_a = torch.cat(scaled_as, dim=0)
        cat_b = torch.cat(bs, dim=1)

        if method == "cat":
            if cat_a.shape[0] < effective_rank:
                padded_a = torch.zeros((effective_rank, in_dim_ref), dtype=torch.float32)
                padded_b = torch.zeros((out_dim_ref, effective_rank), dtype=torch.float32)
                padded_a[: cat_a.shape[0], :] = cat_a
                padded_b[:, : cat_b.shape[1]] = cat_b
                new_a, new_b = padded_a, padded_b
            else:
                new_a, new_b = cat_a, cat_b
        else:
            new_a, new_b = _qr_reduced_svd(cat_b, cat_a, effective_rank)

        key_a = f"{prefix}.lora_embedding_A" if kind_ref == "embedding" else f"{prefix}.lora_A.weight"
        key_b = f"{prefix}.lora_embedding_B" if kind_ref == "embedding" else f"{prefix}.lora_B.weight"
        out_tensors[key_a] = new_a.to(dtype=out_dtype).contiguous()
        out_tensors[key_b] = new_b.to(dtype=out_dtype).contiguous()

    for key, tensor in non_lora_tensors.items():
        out_tensors[key] = tensor.detach().to(device="cpu").contiguous()

    # Resolve ACL scope & precision lineage for the composed output.
    shared_scope = intersect_acl_scopes([m.acl_scope for m in metas])
    assert shared_scope is not None
    effective_acl_scope = validate_acl_scope(target_acl_scope) if target_acl_scope else shared_scope

    known_lineages = sorted({m.precision_lineage for m in metas if m.precision_lineage != "unknown"})
    if len(known_lineages) == 1:
        effective_lineage = known_lineages[0]
    elif known_lineages:
        effective_lineage = metas[0].precision_lineage if metas[0].precision_lineage != "unknown" else known_lineages[0]
    else:
        effective_lineage = "unknown"

    merged_mts = sorted({mod for meta in metas for mod in meta.modules_to_save})
    out_config = dict(raw_cfgs[0])
    out_config.update(
        {
            "base_model_name_or_path": metas[0].base_model,
            "peft_type": str(out_config.get("peft_type") or "LORA"),
            "r": effective_rank,
            "lora_alpha": effective_rank,
            "use_rslora": False,
            "use_dora": False,
            "alpha_pattern": {},
            "rank_pattern": {},
            "target_modules": _merge_target_modules(raw_cfgs),
            "modules_to_save": merged_mts if merged_mts else None,
            "acl_scope": effective_acl_scope,
            "precision_lineage": effective_lineage,
        }
    )

    dest = Path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    weights_out = dest / "adapter_model.safetensors"
    config_out = dest / "adapter_config.json"
    manifest_out = dest / "adapter_composition.json"

    save_file(out_tensors, str(weights_out), metadata={"format": "pt"})
    config_out.write_text(json.dumps(out_config, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    manifest: dict[str, Any] = {
        "schema": "actuator.adapter_composition/v1",
        "mode": mode,
        "method": method,
        "out_dir": str(dest),
        "base_model": metas[0].base_model,
        "acl_scope": effective_acl_scope,
        "precision_lineage": effective_lineage,
        "effective_rank": effective_rank,
        "lora_alpha": effective_rank,
        "weights": weight_list,
        "inputs": input_records,
        "output_weights_sha256": _sha256_file(weights_out),
        "output_config_sha256": _sha256_file(config_out),
        "pairwise_cosine": pairwise_cosine,
        "max_abs_cosine": round(max_abs_cos, 6),
        "n_layers": len(all_prefixes),
        "warnings": warnings,
    }
    manifest_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def compose_lora_soup(
    adapter_dirs: Sequence[Path | str],
    *,
    weights: Sequence[float],
    out_dir: Path | str,
    method: Literal["cat", "svd"] = "cat",
    svd_rank: int | None = None,
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    allow_rslora_rescale: bool = False,
) -> dict[str, Any]:
    """Compose two or more LoRA adapters via exact ``cat`` or truncated ``svd``.

    Never uses PEFT ``linear`` averaging. Writes ``adapter_config.json``,
    ``adapter_model.safetensors``, and ``adapter_composition.json`` directly on
    CPU without loading base-model weights.
    """
    return _compose_adapters_impl(
        adapter_dirs,
        weights=weights,
        out_dir=out_dir,
        mode="lora_soup",
        method=method,
        svd_rank=svd_rank,
        target_acl_scope=target_acl_scope,
        max_lora_rank=max_lora_rank,
        allow_rslora_rescale=allow_rslora_rescale,
    )


def compose_super_adapter(
    adapter_dirs: Sequence[Path | str],
    *,
    weight: float = 0.5,
    out_dir: Path | str,
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    allow_rslora_rescale: bool = False,
) -> dict[str, Any]:
    """Compose multi-harness adapters via orthogonal rank concatenation (``cat``).

    Applies uniform ``weight`` across all input adapters, records exact
    pairwise ``Delta W`` cosine similarity, and warns when ``len(adapter_dirs) != 3``
    or ``max(|cos|) > 0.1``.
    """
    dirs = [Path(d).expanduser() for d in adapter_dirs]
    return _compose_adapters_impl(
        dirs,
        weights=[float(weight)] * len(dirs),
        out_dir=out_dir,
        mode="super_adapter",
        method="cat",
        svd_rank=None,
        target_acl_scope=target_acl_scope,
        max_lora_rank=max_lora_rank,
        allow_rslora_rescale=allow_rslora_rescale,
    )
