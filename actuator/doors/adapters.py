"""LoRA adapter inspection, compatibility checks, and weight-free composition.

Zero ``torch``, ``peft``, or ``safetensors`` imports occur at module load time.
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
    if isinstance(raw, str):
        return (raw.strip(),) if raw.strip() else ()
    if isinstance(raw, (list, tuple, set)):
        return tuple(sorted(dict.fromkeys(str(item).strip() for item in raw if str(item).strip())))
    return ()


def _normalize_precision_lineage(raw: Any) -> str:
    if not isinstance(raw, str):
        return "unknown"
    token = raw.strip().lower()
    aliases = {
        "bf16": "bf16",
        "bfloat16": "bf16",
        "fp16": "fp16",
        "float16": "fp16",
        "half": "fp16",
        "nf4": "nf4",
        "4bit": "nf4",
        "4-bit": "nf4",
        "qlora": "nf4",
        "bnb_4bit": "nf4",
        "affine4": "affine4",
        "mlx_4bit": "affine4",
        "mlx4": "affine4",
    }
    return aliases.get(token, token if token in _VALID_LINEAGES else "unknown")


def _precision_from_receipt(receipt: Mapping[str, Any]) -> str:
    for section_key in ("run", "recipe"):
        sec = receipt.get(section_key)
        if not isinstance(sec, Mapping):
            continue
        training = sec.get("training") if isinstance(sec.get("training"), Mapping) else {}
        for val in (sec.get("quantization"), sec.get("dtype"), training.get("dtype")):
            if val:
                res = _normalize_precision_lineage(str(val))
                if res != "unknown":
                    return res
    return _normalize_precision_lineage(receipt.get("precision_lineage"))


def _resolve_precision_lineage(
    cfg: Mapping[str, Any], composition: Mapping[str, Any] | None, receipt: Mapping[str, Any] | None
) -> str:
    for cand in (
        cfg.get("precision_lineage"),
        cfg.get("quantization"),
        cfg.get("dtype"),
        composition.get("precision_lineage") if composition else None,
    ):
        res = _normalize_precision_lineage(cand)
        if res != "unknown":
            return res
    return _precision_from_receipt(receipt) if receipt is not None else "unknown"


def _resolve_acl_scope(
    cfg: Mapping[str, Any], composition: Mapping[str, Any] | None, receipt: Mapping[str, Any] | None
) -> str:
    for cand in (
        cfg.get("acl_scope"),
        composition.get("acl_scope") if composition else None,
        receipt.get("acl_scope") if receipt else None,
    ):
        if isinstance(cand, str) and cand.strip():
            return cand.strip()
    return "org"


def inspect_adapter(adapter_dir: Path | str) -> AdapterMetadata:
    """Read PEFT ``adapter_config.json`` and sibling metadata with pure stdlib JSON."""
    root = Path(adapter_dir).expanduser()
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        raise AdapterCompositionError(f"Adapter directory {root} is missing adapter_config.json.")
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, json.JSONDecodeError) as exc:
        raise AdapterCompositionError(f"Could not read {cfg_path}: {exc}") from exc
    if not isinstance(cfg, dict):
        raise AdapterCompositionError(
            f"Expected JSON object in {cfg_path}, got {type(cfg).__name__}."
        )

    composition = _read_json_dict(root / "adapter_composition.json")
    receipt = _read_json_dict(root / "receipt.json") or _read_json_dict(
        root.parent / "receipt.json"
    )
    try:
        rank = int(cfg.get("r", 0))
    except (TypeError, ValueError) as exc:
        raise AdapterCompositionError(f"{cfg_path}: invalid LoRA rank r={cfg.get('r')!r}.") from exc
    try:
        lora_alpha = float(cfg.get("lora_alpha", rank))
    except (TypeError, ValueError) as exc:
        raise AdapterCompositionError(
            f"{cfg_path}: invalid lora_alpha={cfg.get('lora_alpha')!r}."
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
    """Validate adapter compatibility prior to composition. Returns ``(errors, warnings)``."""
    errors: list[str] = []
    warnings: list[str] = []
    if mode not in ("lora_soup", "super_adapter"):
        return [
            f"Unsupported composition mode {mode!r}; expected 'lora_soup' or 'super_adapter'."
        ], warnings

    eff_method = "cat" if mode == "super_adapter" else (method or "cat")
    if eff_method == "linear":
        errors.append(
            (
                "PEFT linear LoRA combination is refused because averaging A and B "
                "separately introduces B_i @ A_j cross-terms; use method='cat' or "
                "method='svd'."
            )
        )
    elif eff_method not in ("cat", "svd"):
        errors.append(f"Unsupported combination method {eff_method!r}; expected 'cat' or 'svd'.")
    if len(metas) < 2:
        errors.append(f"Adapter composition requires at least 2 adapters, got {len(metas)}.")
        return errors, warnings

    missing_base = [str(m.path) for m in metas if not m.base_model]
    if missing_base:
        errors.append(
            (
                "Missing base_model_name_or_path in adapter_config.json for: "
                f"{', '.join(missing_base)}."
            )
        )
    bases = sorted({m.base_model for m in metas if m.base_model})
    if len(bases) > 1:
        errors.append(
            (
                f"Adapters were trained on different base models ({', '.join(bases)}); all "
                "composed adapters must share an identical base_model."
            )
        )

    valid_scopes: list[str] = []
    for meta in metas:
        if meta.r <= 0:
            errors.append(f"Adapter {meta.path} has non-positive rank r={meta.r}.")
        if not math.isfinite(meta.lora_alpha) or meta.lora_alpha <= 0.0:
            errors.append(f"Adapter {meta.path} has invalid lora_alpha={meta.lora_alpha!r}.")
        try:
            valid_scopes.append(validate_acl_scope(meta.acl_scope))
        except ValueError as exc:
            errors.append(f"Adapter {meta.path}: {exc}")

    if len(valid_scopes) == len(metas):
        shared_scope = intersect_acl_scopes(valid_scopes)
        if shared_scope is None:
            errors.append(
                (
                    f"Incompatible acl_scope values ({', '.join(valid_scopes)}): disjoint "
                    "tenant or group scopes cannot be composed into one adapter."
                )
            )
        elif target_acl_scope is not None:
            try:
                clean_target = validate_acl_scope(target_acl_scope)
            except ValueError as exc:
                errors.append(f"Invalid target_acl_scope: {exc}")
            else:
                if intersect_acl_scopes([shared_scope, clean_target]) != clean_target:
                    errors.append(
                        (
                            f"Composed ACL scope {shared_scope!r} is more restricted than "
                            f"target_acl_scope {clean_target!r}; refusing cross-scope "
                            "widening."
                        )
                    )

    dora = [str(m.path) for m in metas if m.use_dora]
    if dora:
        errors.append(f"DoRA adapters cannot be composed without base weights ({', '.join(dora)}).")
    rslora = [str(m.path) for m in metas if m.use_rslora]
    if rslora:
        if allow_rslora_rescale:
            warnings.append(
                (
                    f"Rescaling rsLoRA adapters ({', '.join(rslora)}) using alpha/sqrt(r) and "
                    "writing a standard LoRA adapter (use_rslora=false, lora_alpha=new_rank)."
                )
            )
        else:
            errors.append(
                (
                    f"Adapters using use_rslora=true ({', '.join(rslora)}) are refused by "
                    "default because rank-concatenated outputs set lora_alpha=r (alpha/r "
                    "scaling); pass allow_rslora_rescale=True to fold alpha/sqrt(r) "
                    "explicitly."
                )
            )

    mts_counts = Counter(mod for m in metas for mod in m.modules_to_save)
    conflicts = sorted(mod for mod, cnt in mts_counts.items() if cnt > 1)
    if conflicts:
        errors.append(
            f"Conflicting modules_to_save targeted by multiple adapters: {', '.join(conflicts)}."
        )
    elif mts_counts:
        warnings.append(
            (
                f"Non-LoRA modules_to_save ({', '.join(sorted(mts_counts))}) will be copied "
                "from their single owning adapter without merging."
            )
        )

    lineages = {m.precision_lineage for m in metas}
    known = lineages - {"unknown"}
    q_pres = known & _QUANTIZED_LINEAGES
    f_pres = known & _FULL_PRECISION_LINEAGES
    if q_pres and f_pres:
        errors.append(
            (
                f"Mixed precision lineage ({', '.join(sorted(known))}): cannot compose 4-bit "
                "quantized adapters (nf4/affine4) with 16-bit full-precision adapters "
                "(bf16/fp16)."
            )
        )
    elif len(q_pres) > 1:
        errors.append(
            (
                f"Mixed quantized precision lineages ({', '.join(sorted(q_pres))}): nf4 and "
                "affine4 adapters cannot be composed."
            )
        )
    elif len(f_pres) > 1:
        warnings.append(
            (
                f"Mixed 16-bit lineages ({', '.join(sorted(f_pres))}): math runs in float32 "
                "and outputs in the first adapter's dtype."
            )
        )
    if "unknown" in lineages and known:
        warnings.append(
            (
                "One or more adapters have precision_lineage='unknown'; verify all inputs "
                "share the same quantization regime."
            )
        )

    if max_lora_rank is not None:
        if max_lora_rank <= 0:
            errors.append(f"max_lora_rank must be positive, got {max_lora_rank}.")
        else:
            if eff_method == "cat" and (tot_r := sum(max(0, m.r) for m in metas)) > max_lora_rank:
                errors.append(
                    (
                        f"Concatenated rank sum(r)={tot_r} exceeds max_lora_rank={max_lora_rank}; "
                        f"use method='svd' with svd_rank<={max_lora_rank} or increase "
                        "max_lora_rank."
                    )
                )
            elif eff_method == "svd":
                tr = svd_rank if svd_rank is not None else max((m.r for m in metas), default=0)
                if tr <= 0:
                    errors.append(f"svd_rank must be positive, got {tr}.")
                elif tr > max_lora_rank:
                    errors.append(f"Requested svd_rank={tr} exceeds max_lora_rank={max_lora_rank}.")
    if mode == "super_adapter" and len(metas) != 3:
        warnings.append(
            (
                f"super_adapter received {len(metas)} adapters; the default weight=0.5 "
                "heuristic was calibrated for 3 near-orthogonal adapters — tune weights on "
                "dev."
            )
        )
    return errors, warnings


def _require_torch() -> Any:
    try:
        import torch
    except ModuleNotFoundError as exc:
        cmd = install_command("trl")
        raise AdapterCompositionError(
            f"Adapter tensor composition needs PyTorch ({exc.name} is missing): run {cmd}.",
            code="engine_missing",
            facts={"part": "torch"},
            remedies=({"command": cmd},),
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
            cmd = install_command("trl")
            raise AdapterCompositionError(
                f"Reading {sf_path.name} needs safetensors ({exc.name} is missing): run {cmd}.",
                code="engine_missing",
                facts={"part": "safetensors"},
                remedies=({"command": cmd},),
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
        (
            f"Adapter directory {adapter_dir} contains neither adapter_model.safetensors nor "
            "adapter_model.bin."
        )
    )


def _extract_lora_pairs(
    tensors: Mapping[str, Any], adapter_dir: Path
) -> tuple[dict[str, tuple[str, Any, Any]], dict[str, Any]]:
    a_map: dict[str, tuple[str, Any]] = {}
    b_map: dict[str, tuple[str, Any]] = {}
    other: dict[str, Any] = {}
    for key, tensor in tensors.items():
        matched = False
        for regex, target_map, kind, label in (
            (_LORA_A_RE, a_map, "linear", "lora_A"),
            (_LORA_B_RE, b_map, "linear", "lora_B"),
            (_LORA_EMB_A_RE, a_map, "embedding", "lora_embedding_A"),
            (_LORA_EMB_B_RE, b_map, "embedding", "lora_embedding_B"),
        ):
            m = regex.match(key)
            if m is not None:
                prefix = m.group("prefix")
                if prefix in target_map:
                    raise AdapterCompositionError(
                        (
                            f"Multiple {label} tensors for {prefix!r} in {adapter_dir}; save "
                            "a single active adapter per directory before composing."
                        )
                    )
                target_map[prefix] = (kind, tensor)
                matched = True
                break
        if not matched:
            other[key] = tensor

    missing_b = sorted(set(a_map) - set(b_map))
    missing_a = sorted(set(b_map) - set(a_map))
    if missing_b or missing_a:
        raise AdapterCompositionError(
            (
                f"Unpaired LoRA weights in {adapter_dir}: missing B for {missing_b[:5]}, "
                f"missing A for {missing_a[:5]}."
            )
        )
    pairs: dict[str, tuple[str, Any, Any]] = {}
    for prefix in sorted(a_map):
        (ka, ma), (kb, mb) = a_map[prefix], b_map[prefix]
        if ka != kb:
            raise AdapterCompositionError(
                f"Mismatched LoRA tensor kind for {prefix} in {adapter_dir}: {ka} vs {kb}."
            )
        if ma.ndim != 2 or mb.ndim != 2 or ma.shape[0] != mb.shape[1]:
            raise AdapterCompositionError(
                (
                    f"Invalid LoRA shapes for {prefix} in {adapter_dir}: A={tuple(ma.shape)}, "
                    f"B={tuple(mb.shape)}."
                )
            )
        pairs[prefix] = (ka, ma, mb)
    return pairs, other


def _module_scaling(prefix: str, r_actual: int, raw_cfg: Mapping[str, Any]) -> float:
    pat_map = raw_cfg.get("alpha_pattern")
    override = None
    if isinstance(pat_map, Mapping) and pat_map:
        override = pat_map.get(prefix)
        if override is None:
            override = next(
                (
                    v
                    for p, v in pat_map.items()
                    if prefix.endswith(str(p))
                    or re.search(rf"(?:^|\.){re.escape(str(p))}$", prefix)
                ),
                None,
            )
    alpha = float(override) if override is not None else float(raw_cfg.get("lora_alpha", r_actual))
    return alpha / (
        math.sqrt(float(r_actual)) if bool(raw_cfg.get("use_rslora", False)) else float(r_actual)
    )


def _adapter_labels(adapter_dirs: Sequence[Path]) -> list[str]:
    names = [Path(d).expanduser().name or str(d) for d in adapter_dirs]
    return (
        names
        if len(set(names)) == len(names)
        else [f"{idx}:{name}" for idx, name in enumerate(names)]
    )


def compute_pairwise_lora_cosine(adapter_dirs: Sequence[Path | str]) -> dict[str, float]:
    """Compute exact flattened ``Delta W`` Frobenius cosine similarity between adapter pairs."""
    torch = _require_torch()
    dirs = [Path(d).expanduser() for d in adapter_dirs]
    if len(dirs) < 2:
        return {}
    labels = _adapter_labels(dirs)
    loaded_pairs = []
    loaded_cfgs = []
    for path in dirs:
        cfg = _read_json_dict(path / "adapter_config.json")
        if cfg is None:
            raise AdapterCompositionError(f"Missing or unreadable {path / 'adapter_config.json'}.")
        tensors, _ = _load_adapter_weights(path)
        loaded_pairs.append(_extract_lora_pairs(tensors, path)[0])
        loaded_cfgs.append(cfg)

    norms_sq: list[float] = []
    for pairs, cfg in zip(loaded_pairs, loaded_cfgs, strict=True):
        tot = 0.0
        for prefix, (_, ma, mb) in pairs.items():
            s = _module_scaling(prefix, int(ma.shape[0]), cfg)
            a64 = ma.detach().to(dtype=torch.float64, device="cpu")
            b64 = mb.detach().to(dtype=torch.float64, device="cpu")
            tot += (s * s) * float(((b64.T @ b64) * (a64 @ a64.T)).sum().item())
        norms_sq.append(max(0.0, tot))

    result: dict[str, float] = {}
    for i in range(len(dirs)):
        for j in range(i + 1, len(dirs)):
            key = f"{labels[i]}::{labels[j]}"
            denom = math.sqrt(norms_sq[i]) * math.sqrt(norms_sq[j])
            if denom <= 0.0:
                result[key] = 0.0
                continue
            dot = 0.0
            for prefix in sorted(set(loaded_pairs[i]) & set(loaded_pairs[j])):
                (_, ai, bi), (_, aj, bj) = loaded_pairs[i][prefix], loaded_pairs[j][prefix]
                if ai.shape[1] != aj.shape[1] or bi.shape[0] != bj.shape[0]:
                    raise AdapterCompositionError(
                        f"Tensor shape mismatch for {prefix} between {dirs[i]} and {dirs[j]}."
                    )
                si = _module_scaling(prefix, int(ai.shape[0]), loaded_cfgs[i])
                sj = _module_scaling(prefix, int(aj.shape[0]), loaded_cfgs[j])
                ai64 = ai.detach().to(dtype=torch.float64, device="cpu")
                bi64 = bi.detach().to(dtype=torch.float64, device="cpu")
                aj64 = aj.detach().to(dtype=torch.float64, device="cpu")
                bj64 = bj.detach().to(dtype=torch.float64, device="cpu")
                dot += (si * sj) * float(((bi64.T @ bj64) * (ai64 @ aj64.T)).sum().item())
            result[key] = max(-1.0, min(1.0, dot / denom))
    return result


def _qr_reduced_svd(mat_b: Any, mat_a: Any, target_rank: int) -> tuple[Any, Any]:
    torch = _require_torch()
    out_dim = mat_b.shape[0]
    in_dim = mat_a.shape[1]
    if float(mat_a.abs().max().item()) == 0.0 or float(mat_b.abs().max().item()) == 0.0:
        return torch.zeros((target_rank, in_dim), dtype=torch.float32), torch.zeros(
            (out_dim, target_rank), dtype=torch.float32
        )
    q_b, r_b = torch.linalg.qr(mat_b, mode="reduced")
    q_a, r_a = torch.linalg.qr(mat_a.T, mode="reduced")
    u_m, s_vals, vh_m = torch.linalg.svd(r_b @ r_a.T, full_matrices=False)
    keep = min(target_rank, int(s_vals.shape[0]))
    u_full = (q_b @ u_m[:, :keep]) * s_vals[:keep].unsqueeze(0)
    vh_full = vh_m[:keep, :] @ q_a.T
    if keep < target_rank:
        new_b = torch.zeros((out_dim, target_rank), dtype=torch.float32)
        new_a = torch.zeros((target_rank, in_dim), dtype=torch.float32)
        new_b[:, :keep], new_a[:keep, :] = u_full, vh_full
        return new_a, new_b
    return vh_full, u_full


def _merge_target_modules(raw_cfgs: Sequence[Mapping[str, Any]]) -> Any:
    raw_targets = [cfg.get("target_modules") for cfg in raw_cfgs]
    if all(isinstance(t, str) for t in raw_targets):
        unique = list(dict.fromkeys(str(t) for t in raw_targets))
        return unique[0] if len(unique) == 1 else "|".join(f"({t})" for t in unique)
    merged = [
        str(x)
        for t in raw_targets
        for x in ([t] if isinstance(t, str) else (t if isinstance(t, (list, tuple, set)) else ()))
    ]
    return sorted(dict.fromkeys(m for m in merged if m))


def _load_composition_inputs(
    metas: Sequence[AdapterMetadata], dirs: Sequence[Path]
) -> tuple[
    list[dict[str, Any]],
    list[dict[str, tuple[str, Any, Any]]],
    dict[str, Any],
    list[dict[str, Any]],
]:
    raw_cfgs = []
    loaded_pairs = []
    input_records = []
    non_lora: dict[str, Any] = {}
    for meta, path in zip(metas, dirs, strict=True):
        cfg = _read_json_dict(path / "adapter_config.json")
        if cfg is None:
            raise AdapterCompositionError(f"Missing or unreadable {path / 'adapter_config.json'}.")
        tensors, weight_file = _load_adapter_weights(path)
        pairs, other = _extract_lora_pairs(tensors, path)
        raw_cfgs.append(cfg)
        loaded_pairs.append(pairs)
        for key, tensor in other.items():
            if key in non_lora:
                raise AdapterCompositionError(
                    f"Conflicting non-LoRA tensor key {key!r} present in multiple adapters."
                )
            non_lora[key] = tensor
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
    return raw_cfgs, loaded_pairs, non_lora, input_records


def _combine_adapter_tensors(
    dirs: Sequence[Path],
    loaded_pairs: Sequence[Mapping[str, tuple[str, Any, Any]]],
    raw_cfgs: Sequence[Mapping[str, Any]],
    weight_list: Sequence[float],
    *,
    all_prefixes: Sequence[str],
    method: Literal["cat", "svd"],
    effective_rank: int,
    out_dtype: Any,
    non_lora: Mapping[str, Any],
) -> dict[str, Any]:
    torch = _require_torch()
    out_tensors: dict[str, Any] = {}
    for prefix in all_prefixes:
        present: list[tuple[Any, Any, float]] = []
        kind_ref = in_ref = out_ref = None
        for idx, (pairs, cfg, weight) in enumerate(
            zip(loaded_pairs, raw_cfgs, weight_list, strict=True)
        ):
            if prefix not in pairs:
                continue
            kind, ma, mb = pairs[prefix]
            if kind_ref is None:
                kind_ref = kind
                in_ref = int(ma.shape[1])
                out_ref = int(mb.shape[0])
            elif kind != kind_ref:
                raise AdapterCompositionError(
                    (
                        f"Adapter {dirs[idx]} has conflicting LoRA kind for {prefix}: {kind} "
                        f"vs {kind_ref}."
                    )
                )
            elif int(ma.shape[1]) != in_ref or int(mb.shape[0]) != out_ref:
                raise AdapterCompositionError(
                    (
                        f"Shape mismatch for {prefix} in {dirs[idx]}: expected ({out_ref}, "
                        f"{in_ref}), got ({mb.shape[0]}, {ma.shape[1]})."
                    )
                )
            present.append((ma, mb, weight * _module_scaling(prefix, int(ma.shape[0]), cfg)))

        assert kind_ref is not None and in_ref is not None and out_ref is not None
        cat_a = torch.cat(
            [ma.detach().to(dtype=torch.float32, device="cpu") * fac for ma, _, fac in present],
            dim=0,
        )
        cat_b = torch.cat(
            [mb.detach().to(dtype=torch.float32, device="cpu") for _, mb, _ in present], dim=1
        )
        if method == "cat":
            if cat_a.shape[0] < effective_rank:
                new_a = torch.zeros((effective_rank, in_ref), dtype=torch.float32)
                new_b = torch.zeros((out_ref, effective_rank), dtype=torch.float32)
                new_a[: cat_a.shape[0], :], new_b[:, : cat_b.shape[1]] = cat_a, cat_b
            else:
                new_a = cat_a
                new_b = cat_b
        else:
            new_a, new_b = _qr_reduced_svd(cat_b, cat_a, effective_rank)
        ka = f"{prefix}.lora_embedding_A" if kind_ref == "embedding" else f"{prefix}.lora_A.weight"
        kb = f"{prefix}.lora_embedding_B" if kind_ref == "embedding" else f"{prefix}.lora_B.weight"
        out_tensors[ka], out_tensors[kb] = (
            new_a.to(dtype=out_dtype).contiguous(),
            new_b.to(dtype=out_dtype).contiguous(),
        )
    for key, tensor in non_lora.items():
        out_tensors[key] = tensor.detach().to(device="cpu").contiguous()
    return out_tensors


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
            (
                "PEFT linear LoRA combination is refused because averaging A and B "
                "separately introduces B_i @ A_j cross-terms; use method='cat' or "
                "method='svd'."
            )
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
        raise AdapterCompositionError("Cannot compose adapters:\n- " + "\n- ".join(errors))
    warnings = list(warnings) + [w for w in extra_warnings if w not in warnings]

    _require_torch()
    try:
        from safetensors.torch import save_file
    except ModuleNotFoundError as exc:
        cmd = install_command("trl")
        raise AdapterCompositionError(
            (
                f"Saving adapter_model.safetensors needs safetensors ({exc.name} is missing): "
                f"run {cmd}."
            ),
            code="engine_missing",
            facts={"part": "safetensors"},
            remedies=({"command": cmd},),
        ) from exc

    pairwise_cosine = compute_pairwise_lora_cosine(dirs)
    max_abs_cos = max((abs(v) for v in pairwise_cosine.values()), default=0.0)
    if mode == "super_adapter" and max_abs_cos > _SUPER_ADAPTER_COSINE_WARN:
        w_lbl = (
            "default weight=0.5"
            if all(math.isclose(w, 0.5) for w in weight_list)
            else f"uniform weight={weight_list[0]:g}"
        )
        warnings.append(
            (
                f"Pairwise adapter |cosine| reached {max_abs_cos:.4f} (> "
                f"{_SUPER_ADAPTER_COSINE_WARN}); adapters are not near-orthogonal and {w_lbl} "
                "may cause interference — tune weights on dev."
            )
        )

    raw_cfgs, loaded_pairs, non_lora, input_records = _load_composition_inputs(metas, dirs)
    all_prefixes = sorted({p for pairs in loaded_pairs for p in pairs})
    if not all_prefixes:
        raise AdapterCompositionError("No LoRA A/B weight pairs found in the input adapters.")

    first_p = next(iter(loaded_pairs[0])) if loaded_pairs[0] else all_prefixes[0]
    out_dtype = (
        loaded_pairs[0][first_p][1].dtype
        if first_p in loaded_pairs[0]
        else next(pairs[first_p][1].dtype for pairs in loaded_pairs if first_p in pairs)
    )
    if method == "cat":
        eff_rank = max(
            sum(m.r for m in metas),
            max(
                sum(int(p[pr][1].shape[0]) for p in loaded_pairs if pr in p) for pr in all_prefixes
            ),
        )
    else:
        eff_rank = int(svd_rank) if svd_rank is not None else max(m.r for m in metas)
        if eff_rank <= 0:
            raise AdapterCompositionError(f"svd_rank must be positive, got {eff_rank}.")
    if max_lora_rank is not None and eff_rank > max_lora_rank:
        raise AdapterCompositionError(
            f"Effective rank {eff_rank} exceeds max_lora_rank={max_lora_rank}."
        )

    out_tensors = _combine_adapter_tensors(
        dirs,
        loaded_pairs,
        raw_cfgs,
        weight_list,
        all_prefixes=all_prefixes,
        method=method,
        effective_rank=eff_rank,
        out_dtype=out_dtype,
        non_lora=non_lora,
    )
    shared_scope = intersect_acl_scopes([m.acl_scope for m in metas])
    assert shared_scope is not None
    eff_acl = validate_acl_scope(target_acl_scope) if target_acl_scope else shared_scope
    known_lin = sorted({m.precision_lineage for m in metas if m.precision_lineage != "unknown"})
    eff_lin = (
        known_lin[0]
        if len(known_lin) == 1
        else (
            (
                metas[0].precision_lineage
                if metas[0].precision_lineage != "unknown"
                else known_lin[0]
            )
            if known_lin
            else "unknown"
        )
    )
    merged_mts = sorted({mod for m in metas for mod in m.modules_to_save})
    out_cfg = {
        **raw_cfgs[0],
        "base_model_name_or_path": metas[0].base_model,
        "peft_type": str(raw_cfgs[0].get("peft_type") or "LORA"),
        "r": eff_rank,
        "lora_alpha": eff_rank,
        "use_rslora": False,
        "use_dora": False,
        "alpha_pattern": {},
        "rank_pattern": {},
        "target_modules": _merge_target_modules(raw_cfgs),
        "modules_to_save": merged_mts or None,
        "acl_scope": eff_acl,
        "precision_lineage": eff_lin,
    }

    dest = Path(out_dir).expanduser()
    dest.mkdir(parents=True, exist_ok=True)
    w_out = dest / "adapter_model.safetensors"
    c_out = dest / "adapter_config.json"
    m_out = dest / "adapter_composition.json"
    save_file(out_tensors, str(w_out), metadata={"format": "pt"})
    c_out.write_text(json.dumps(out_cfg, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    manifest: dict[str, Any] = {
        "schema": "actuator.adapter_composition/v1",
        "mode": mode,
        "method": method,
        "out_dir": str(dest),
        "base_model": metas[0].base_model,
        "acl_scope": eff_acl,
        "precision_lineage": eff_lin,
        "effective_rank": eff_rank,
        "lora_alpha": eff_rank,
        "weights": weight_list,
        "inputs": input_records,
        "output_weights_sha256": _sha256_file(w_out),
        "output_config_sha256": _sha256_file(c_out),
        "pairwise_cosine": pairwise_cosine,
        "max_abs_cosine": round(max_abs_cos, 6),
        "n_layers": len(all_prefixes),
        "warnings": warnings,
    }
    m_out.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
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
    """Compose two or more LoRA adapters via exact ``cat`` or truncated ``svd``."""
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
    """Compose multi-harness adapters via orthogonal rank concatenation (``cat``)."""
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
