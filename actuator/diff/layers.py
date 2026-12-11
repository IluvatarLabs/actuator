"""Layer-wise residual activation drift and pure-tensor LoRA spectral / intruder-dimension profiler.

Two complementary mechanistic views:
1. :func:`compute_layer_drift` hooks every decoder layer discovered generically via
   :func:`actuator.adapters.trl.fastpath.compile._find_layer_lists` and computes
   per-layer mean cosine similarity and relative L2 shift
   ``||h_trained - h_base||_2 / (||h_base||_2 + eps)``.
2. :func:`analyze_lora_spectrum` inspects ``adapter_model.safetensors`` and
   ``adapter_config.json`` directly (zero GPU forward pass needed), computing the
   exact rank-``r`` SVD of ``DeltaW = scale * (B @ A)`` via thin QR decomposition
   in ``O(d * r^2)``, spectral-entropy effective rank, Frobenius norm ratio, and
   intruder-dimension counts (Shuttleworth et al., 2024) whenever base weights are
   available.

All ML and tensor dependencies are imported lazily inside functions.
"""

from __future__ import annotations

import contextlib
import json
import logging
import math
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from actuator.diff.tokens import adapter_disabled
from actuator.errors import ActuatorRefusal

__all__ = [
    "DEFAULT_INTRUDER_THRESHOLD",
    "DEFAULT_TOP_K",
    "LayerReferenceState",
    "analyze_lora_spectrum",
    "assess_forgetting_risk",
    "capture_layer_reference",
    "compute_layer_drift",
    "effective_rank",
    "summarize_layer_drift",
]

DEFAULT_TOP_K = 16
DEFAULT_INTRUDER_THRESHOLD = 0.5
_EPS = 1e-8
_SVD_EXACT_MAX_DIM = 512
_DEFAULT_MAX_SEQ_POSITIONS = 32
_LOGGER = logging.getLogger(__name__)

_LORA_SUFFIX_RE = re.compile(
    r"^(?P<module>.+?)\.(?P<kind>lora_(?:embedding_)?[AB])(?:\.[^.]+)?(?:\.weight)?$"
)


def effective_rank(singular_values: Sequence[float], *, eps: float = 1e-12) -> float:
    """Spectral-entropy effective rank ``exp(-sum(p_i * log(p_i)))`` (Roy & Vetterli, 2007).

    Returns ``0.0`` when all singular values are ``<= eps`` (zero perturbation).
    """
    positives = [float(s) for s in singular_values if isinstance(s, (int, float)) and math.isfinite(s) and float(s) > eps]
    if not positives:
        return 0.0
    total = math.fsum(positives)
    if total <= eps:
        return 0.0
    entropy = -math.fsum((s / total) * math.log(s / total) for s in positives)
    val = math.exp(max(0.0, entropy))
    return min(float(len(positives)), max(1.0, val))


def assess_forgetting_risk(
    modules: Sequence[Mapping[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    mean_threshold: float = 2.0,
    module_threshold: int | None = None,
) -> dict[str, Any]:
    """Aggregate intruder-dimension counts across adapted modules and flag forgetting risk.

    When ``intruder_dimensions`` is ``None`` on every module (e.g., base weights were not
    supplied), reports ``None`` fields honestly instead of fabricating zero counts.
    """
    scored = [
        (str(m.get("module", "")), int(m["intruder_dimensions"]))
        for m in modules
        if isinstance(m.get("intruder_dimensions"), int)
    ]
    if not scored:
        return {
            "total_intruder_dimensions": None,
            "mean_intruder_dimensions": None,
            "max_intruder_module": None,
            "high_forgetting_risk": None,
            "forgetting_risk_reason": None,
        }

    total = sum(count for _, count in scored)
    mean_val = total / len(scored)
    worst_name, worst_count = max(scored, key=lambda pair: pair[1])
    mod_limit = module_threshold if module_threshold is not None else max(4, top_k // 4)
    high_risk = bool(mean_val >= mean_threshold or worst_count >= mod_limit)
    reason: str | None = None
    if high_risk:
        reason = (
            f"detected {total} intruder dimension(s) across {len(scored)} adapted modules "
            f"(mean {mean_val:.2f}/module, worst {worst_name} with {worst_count}/{top_k}), "
            f"indicating high catastrophic-forgetting risk"
        )
    return {
        "total_intruder_dimensions": total,
        "mean_intruder_dimensions": round(mean_val, 4),
        "max_intruder_module": {"module": worst_name, "intruder_dimensions": worst_count},
        "high_forgetting_risk": high_risk,
        "forgetting_risk_reason": reason,
    }


def summarize_layer_drift(
    layers: Sequence[Mapping[str, Any]],
    *,
    top_n: int = 5,
) -> dict[str, Any]:
    """Aggregate per-layer residual activation drift records into the ``layers`` block."""
    if not layers:
        return {
            "available": False,
            "reason": "no decoder layers produced activations to compare",
        }
    rel_l2 = [float(item["relative_l2_shift"]) for item in layers]
    cos_vals = [float(item["mean_cosine_similarity"]) for item in layers]
    ranked = sorted(layers, key=lambda item: float(item["relative_l2_shift"]), reverse=True)
    return {
        "available": True,
        "n_layers": len(layers),
        "mean_relative_l2_shift": round(math.fsum(rel_l2) / len(rel_l2), 6),
        "max_relative_l2_shift": round(max(rel_l2), 6),
        "mean_cosine_similarity": round(math.fsum(cos_vals) / len(cos_vals), 6),
        "min_cosine_similarity": round(min(cos_vals), 6),
        "most_drifted_layers": [
            {
                "layer_index": int(item["layer_index"]),
                "layer_name": str(item.get("layer_name", f"layer_{item['layer_index']}")),
                "relative_l2_shift": round(float(item["relative_l2_shift"]), 6),
                "mean_cosine_similarity": round(float(item["mean_cosine_similarity"]), 6),
            }
            for item in ranked[: max(1, int(top_n))]
        ],
        "layers": [dict(item) for item in layers],
    }


def _match_pattern(module_name: str, pattern_map: Mapping[str, Any] | None) -> Any | None:
    if not isinstance(pattern_map, Mapping) or not pattern_map:
        return None
    cleaned = module_name
    for prefix in ("base_model.model.", "base_model."):
        if cleaned.startswith(prefix):
            cleaned = cleaned.removeprefix(prefix)
            break
    if cleaned in pattern_map:
        return pattern_map[cleaned]
    if module_name in pattern_map:
        return pattern_map[module_name]
    for pat, val in pattern_map.items():
        if cleaned.endswith("." + pat) or cleaned == pat:
            return val
        try:
            if re.fullmatch(pat, cleaned) or re.search(pat, cleaned):
                return val
        except re.error:
            continue
    return None


def _resolve_lora_scale(
    module_name: str, cfg: Mapping[str, Any], actual_rank: int
) -> tuple[int, float, float]:
    """Resolve ``(rank, alpha, scale)`` honoring ``rank_pattern``, ``alpha_pattern``, ``use_rslora``."""
    rank_override = _match_pattern(module_name, cfg.get("rank_pattern"))
    r = int(rank_override) if rank_override is not None else int(actual_rank or cfg.get("r") or 1)
    if r <= 0:
        r = max(1, int(actual_rank))
    alpha_override = _match_pattern(module_name, cfg.get("alpha_pattern"))
    alpha = (
        float(alpha_override)
        if alpha_override is not None
        else float(cfg.get("lora_alpha", r))
    )
    use_rslora = bool(cfg.get("use_rslora", False))
    scale = alpha / math.sqrt(r) if use_rslora else alpha / float(r)
    return r, alpha, scale


def _group_lora_keys(tensor_names: Sequence[str]) -> list[tuple[str, str, str, bool]]:
    """Pair ``lora_A`` / ``lora_B`` (and ``lora_embedding_A`` / ``B``) safetensors keys."""
    grouped: dict[tuple[str, bool], dict[str, str]] = {}
    for name in sorted(tensor_names):
        match = _LORA_SUFFIX_RE.match(name)
        if match is None:
            continue
        mod = match.group("module")
        kind = match.group("kind")
        is_emb = "embedding" in kind
        side = "A" if kind.endswith("A") else "B"
        grouped.setdefault((mod, is_emb), {})[side] = name

    pairs: list[tuple[str, str, str, bool]] = []
    for (mod, is_emb), sides in sorted(grouped.items()):
        if "A" in sides and "B" in sides:
            pairs.append((mod, sides["A"], sides["B"], is_emb))
    return pairs


def _candidate_base_weight_keys(module_name: str) -> list[str]:
    """Generate candidate base-checkpoint safetensors weight names for an adapter module."""
    stripped = module_name
    for prefix in ("base_model.model.", "base_model."):
        if stripped.startswith(prefix):
            stripped = stripped.removeprefix(prefix)
            break
    candidates = [f"{stripped}.weight"]
    if stripped.startswith("model."):
        candidates.append(f"{stripped.removeprefix('model.')}.weight")
    else:
        candidates.append(f"model.{stripped}.weight")
    # Preserve order while deduplicating.
    return list(dict.fromkeys(candidates))


def _index_safetensors_dir(weights_dir: Path) -> dict[str, Path]:
    """Map tensor key -> safetensors shard path without reading tensor data."""
    index_file = weights_dir / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            index = {}
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if isinstance(weight_map, Mapping):
            out: dict[str, Path] = {}
            for key, filename in weight_map.items():
                shard = weights_dir / str(filename)
                if shard.is_file():
                    out[str(key)] = shard
            if out:
                return out

    from safetensors import safe_open

    single = weights_dir / "model.safetensors"
    files = [single] if single.is_file() else sorted(weights_dir.glob("*.safetensors"))
    key_to_file: dict[str, Path] = {}
    for shard in files:
        try:
            with safe_open(str(shard), framework="pt", device="cpu") as handle:
                for key in list(handle.keys()):
                    key_to_file[key] = shard
        except Exception as exc:  # noqa: BLE001 - skip unreadable/non-weight safetensors file
            _LOGGER.debug("Skipping unreadable safetensors file %s: %s", shard, exc)
    return key_to_file


def _top_k_singular_subspace(matrix: Any, k: int, *, device: str | None = None) -> tuple[Any, Any]:
    """Compute orthonormal top-``k`` left and right singular subspaces ``(U_k, V_k)``,
    deterministically.

    ``device``: a CUDA device the two randomized SVDs of a full weight matrix run on (a few
    milliseconds each there; each is about ten QR factorizations of a 4096 by 14336 matrix,
    close to half a second apiece on a CPU, 997 s of a 1,279 s ``actuator diff`` on a loaded
    host). ``None``: keep ``matrix`` on its current device (CPU by default).
    """
    import torch

    target_dev = torch.device(device) if device is not None else matrix.device
    if target_dev != matrix.device:
        matrix = matrix.to(target_dev)
    if target_dev.type == "cuda":
        index = torch.cuda.current_device() if target_dev.index is None else target_dev.index
        rng_devices = [index]
    else:
        rng_devices = []
    m, n = int(matrix.shape[0]), int(matrix.shape[1])
    eff_k = min(k, m, n)
    if min(m, n) <= _SVD_EXACT_MAX_DIM:
        u_full, _s, vh_full = torch.linalg.svd(matrix, full_matrices=False)
        return u_full[:, :eff_k], vh_full[:eff_k, :].T

    q = min(min(m, n), max(eff_k + 16, 2 * eff_k))
    with torch.random.fork_rng(devices=rng_devices):
        torch.manual_seed(0)
        u_low, _s, v_low = torch.svd_lowrank(matrix, q=q, niter=4)
    return u_low[:, :eff_k], v_low[:, :eff_k]


def _count_intruder_dimensions(
    base_weight_f32: Any,
    tuned_weight_f32: Any,
    *,
    top_k: int,
    threshold: float,
    device: str | None = None,
) -> tuple[int, float]:
    """Count top-``k`` singular vectors of ``W + DeltaW`` whose max cosine similarity to
    base ``W``'s top-``k`` singular subspace falls below ``threshold`` (Shuttleworth et al., 2024).
    ``device``: where the randomized SVDs run (:func:`_top_k_singular_subspace`); the count
    is the same quantity either way, to the accuracy a randomized SVD has on either device.
    """
    import torch

    m, n = int(base_weight_f32.shape[0]), int(base_weight_f32.shape[1])
    eff_k = min(top_k, m, n)
    if eff_k <= 0 or (eff_k >= m and eff_k >= n):
        return 0, 1.0

    u_base, v_base = _top_k_singular_subspace(base_weight_f32, eff_k, device=device)
    u_tuned, v_tuned = _top_k_singular_subspace(tuned_weight_f32, eff_k, device=device)

    cos_parts = []
    if eff_k < m:
        cos_u = torch.linalg.norm(u_base.T @ u_tuned, dim=0).clamp(0.0, 1.0)
        cos_parts.append(cos_u)
    if eff_k < n:
        cos_v = torch.linalg.norm(v_base.T @ v_tuned, dim=0).clamp(0.0, 1.0)
        cos_parts.append(cos_v)

    subspace_cos = cos_parts[0] if len(cos_parts) == 1 else torch.minimum(cos_parts[0], cos_parts[1])
    intruders = int((subspace_cos < threshold).sum().item())
    min_cos = float(subspace_cos.min().item()) if subspace_cos.numel() > 0 else 1.0
    del u_base, v_base, u_tuned, v_tuned, cos_parts, subspace_cos
    return intruders, min_cos


def _score_base_vs_tuned_module(
    base_w: Any,
    b_mat: Any,
    a_mat: Any,
    *,
    scale: float,
    delta_frob: float,
    top_k: int,
    intruder_threshold: float,
    svd_device: str | None,
) -> tuple[float | None, int, float]:
    """Compute ``(frobenius_ratio, intruder_count, min_subspace_cos)`` for one adapted weight."""
    import torch

    def _run_on(dev: str | None) -> tuple[float | None, int, float]:
        w_f32 = base_w.to(dev).float() if dev is not None else base_w.float()
        b_dev = b_mat.to(w_f32.device) if w_f32.device != b_mat.device else b_mat
        a_dev = a_mat.to(w_f32.device) if w_f32.device != a_mat.device else a_mat
        try:
            w_frob = float(torch.linalg.norm(w_f32, ord="fro").item())
            ratio = round(delta_frob / w_frob, 6) if w_frob > _EPS and math.isfinite(w_frob) else None
            w_plus = torch.addmm(w_f32, b_dev, a_dev, alpha=scale)
            try:
                intruder_count, min_cos = _count_intruder_dimensions(
                    w_f32,
                    w_plus,
                    top_k=top_k,
                    threshold=intruder_threshold,
                    device=dev,
                )
            finally:
                del w_plus
            return ratio, intruder_count, round(min_cos, 6)
        finally:
            del w_f32, b_dev, a_dev

    if svd_device is not None:
        try:
            return _run_on(svd_device)
        except torch.OutOfMemoryError:
            _LOGGER.debug(
                "CUDA OOM during LoRA intruder-dimension SVD on %s; retrying module on CPU.",
                svd_device,
            )
            torch.cuda.empty_cache()
    return _run_on(None)


def analyze_lora_spectrum(
    adapter_dir: str | Path,
    *,
    base_weights_dir: str | Path | None = None,
    top_k: int = DEFAULT_TOP_K,
    intruder_threshold: float = DEFAULT_INTRUDER_THRESHOLD,
    device: str | None = None,
) -> dict[str, Any]:
    """Pure-tensor LoRA spectral & intruder-dimension profiler (zero GPU forward pass).

    Reads ``adapter_model.safetensors`` and ``adapter_config.json`` directly from
    ``adapter_dir``. Computes exact rank-``r`` SVD of ``DeltaW = scale * B @ A`` via thin QR
    decomposition (``O(d * r^2)``), spectral-entropy effective rank, and Frobenius norm.
    When ``base_weights_dir`` is provided, lazily reads each matching base weight matrix from
    safetensors to compute ``frobenius_ratio`` and intruder-dimension counts (Shuttleworth
    et al., 2024). When ``base_weights_dir`` is omitted, marks ``frobenius_ratio`` and
    ``intruder_dimensions`` as ``None`` honestly.

    ``device``: a CUDA device (``"cuda"``) for the two randomized SVDs behind each intruder
    count, which on a CPU take seconds per module (``_top_k_singular_subspace``); anything
    else, or ``None``, keeps them on the CPU. The result says which (``svd_device``).
    """
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not 0.0 < intruder_threshold <= 1.0:
        raise ValueError(f"intruder_threshold must be in (0, 1], got {intruder_threshold}")

    adapter_path = Path(adapter_dir).expanduser()
    cfg_path = adapter_path / "adapter_config.json"
    if not cfg_path.is_file():
        raise ActuatorRefusal(
            f"{adapter_path} does not contain adapter_config.json; cannot analyze LoRA spectrum."
        )
    try:
        cfg = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ActuatorRefusal(f"Could not read {cfg_path}: {exc}") from exc
    if not isinstance(cfg, Mapping):
        raise ActuatorRefusal(f"{cfg_path} must contain a JSON object.")

    st_path = adapter_path / "adapter_model.safetensors"
    if not st_path.is_file():
        raise ActuatorRefusal(
            f"{adapter_path} does not contain adapter_model.safetensors; "
            f"pure-tensor LoRA spectral analysis requires safetensors adapter weights."
        )

    import torch
    from safetensors import safe_open

    svd_device = (
        str(device)
        if device is not None and str(device).startswith("cuda") and torch.cuda.is_available()
        else None
    )

    base_map: dict[str, Path] = {}
    base_dir_path: Path | None = None
    if base_weights_dir is not None:
        candidate_base = Path(base_weights_dir).expanduser()
        if candidate_base.is_dir():
            base_dir_path = candidate_base
            base_map = _index_safetensors_dir(candidate_base)

    base_handles: dict[Path, Any] = {}
    module_records: list[dict[str, Any]] = []

    try:
        with contextlib.ExitStack() as stack, torch.inference_mode():
            adapter_handle = stack.enter_context(safe_open(str(st_path), framework="pt", device="cpu"))
            pairs = _group_lora_keys(list(adapter_handle.keys()))
            for module_name, key_a, key_b, is_embedding in pairs:
                raw_a = adapter_handle.get_tensor(key_a).float()
                raw_b = adapter_handle.get_tensor(key_b).float()
                if is_embedding:
                    # lora_embedding_A: (r, vocab), lora_embedding_B: (hidden, r) -> DeltaW: (vocab, hidden)
                    b_mat = raw_a.T
                    a_mat = raw_b.T
                else:
                    # lora_A: (r, in_features), lora_B: (out_features, r) -> DeltaW: (out_features, in_features)
                    a_mat = raw_a
                    b_mat = raw_b

                actual_rank = int(a_mat.shape[0])
                r_cfg, alpha, scale = _resolve_lora_scale(module_name, cfg, actual_rank)

                # Thin QR factorization: B @ A = Q_B @ (R_B @ R_A^T) @ Q_A^T in O(d * r^2).
                _q_b, r_b = torch.linalg.qr(b_mat, mode="reduced")
                _q_a, r_a = torch.linalg.qr(a_mat.T, mode="reduced")
                core = scale * (r_b @ r_a.T)
                s_vals = torch.linalg.svdvals(core).tolist()
                s_vals = [float(s) for s in s_vals if math.isfinite(s)]
                eff_r = effective_rank(s_vals)
                delta_frob = math.sqrt(math.fsum(s * s for s in s_vals))

                frobenius_ratio: float | None = None
                intruder_count: int | None = None
                min_subspace_cos: float | None = None
                base_skipped_reason: str | None = None

                if base_map:
                    matched_key = next(
                        (cand for cand in _candidate_base_weight_keys(module_name) if cand in base_map),
                        None,
                    )
                    if matched_key is None:
                        base_skipped_reason = "matching base tensor key not found in safetensors"
                    else:
                        shard = base_map[matched_key]
                        if shard not in base_handles:
                            base_handles[shard] = stack.enter_context(
                                safe_open(str(shard), framework="pt", device="cpu")
                            )
                        base_w = base_handles[shard].get_tensor(matched_key)
                        expected_shape = (int(b_mat.shape[0]), int(a_mat.shape[1]))
                        if not base_w.is_floating_point() or tuple(base_w.shape) != expected_shape:
                            base_skipped_reason = (
                                f"base weight dtype/shape {base_w.dtype}/{tuple(base_w.shape)} "
                                f"incompatible with delta shape {expected_shape}"
                            )
                        else:
                            frobenius_ratio, intruder_count, min_subspace_cos = (
                                _score_base_vs_tuned_module(
                                    base_w,
                                    b_mat,
                                    a_mat,
                                    scale=scale,
                                    delta_frob=delta_frob,
                                    top_k=top_k,
                                    intruder_threshold=intruder_threshold,
                                    svd_device=svd_device,
                                )
                            )
                        del base_w

                rec: dict[str, Any] = {
                    "module": module_name,
                    "shape": [int(b_mat.shape[0]), int(a_mat.shape[1])],
                    "rank": r_cfg,
                    "alpha": round(alpha, 6),
                    "scale": round(scale, 6),
                    "effective_rank": round(eff_r, 4),
                    "delta_frobenius": round(delta_frob, 6),
                    "frobenius_ratio": frobenius_ratio,
                    "top_singular_values": [round(s, 6) for s in s_vals[: min(top_k, len(s_vals))]],
                    "intruder_dimensions": intruder_count,
                    "min_subspace_cosine": min_subspace_cos,
                }
                if base_skipped_reason is not None:
                    rec["base_weight_note"] = base_skipped_reason
                module_records.append(rec)
                del raw_a, raw_b, a_mat, b_mat, _q_b, r_b, _q_a, r_a, core
    finally:
        if svd_device is not None:
            torch.cuda.empty_cache()

    if not module_records:
        return {
            "available": False,
            "reason": f"no lora_A / lora_B tensor pairs found in {st_path.name}",
            "adapter_dir": str(adapter_path),
            "base_weights_available": bool(base_map),
        }

    eff_ranks = [m["effective_rank"] for m in module_records]
    frobs = [m["delta_frobenius"] for m in module_records]
    ratios = [m["frobenius_ratio"] for m in module_records if m["frobenius_ratio"] is not None]
    risk = assess_forgetting_risk(module_records, top_k=top_k)

    return {
        "available": True,
        "adapter_dir": str(adapter_path),
        "base_weights_dir": str(base_dir_path) if base_dir_path is not None else None,
        "base_weights_available": bool(ratios or risk["total_intruder_dimensions"] is not None),
        "svd_device": svd_device or "cpu",
        "top_k": int(top_k),
        "intruder_threshold": float(intruder_threshold),
        "n_modules": len(module_records),
        "nominal_rank": int(cfg.get("r", 0)) if cfg.get("r") is not None else None,
        "nominal_alpha": float(cfg["lora_alpha"]) if cfg.get("lora_alpha") is not None else None,
        "use_rslora": bool(cfg.get("use_rslora", False)),
        "mean_effective_rank": round(math.fsum(eff_ranks) / len(eff_ranks), 4),
        "min_effective_rank": round(min(eff_ranks), 4),
        "max_effective_rank": round(max(eff_ranks), 4),
        "mean_delta_frobenius": round(math.fsum(frobs) / len(frobs), 6),
        "total_delta_frobenius": round(math.sqrt(math.fsum(f * f for f in frobs)), 6),
        "mean_frobenius_ratio": (
            round(math.fsum(ratios) / len(ratios), 6) if ratios else None
        ),
        **risk,
        "modules": module_records,
    }


@dataclass
class LayerReferenceState:
    """Bounded CPU-side per-layer reference activations for sequential 2-model drift."""

    prompt_token_ids: list[list[int]]
    sampled_positions: list[list[int]]
    layer_names: list[str]
    activations_by_layer: dict[int, list[Any]]
    hidden_dim: int


def _discover_decoder_layers(model: Any) -> list[tuple[int, str, Any]]:
    """Return deduplicated ``[(layer_index, module_name, module), ...]`` via ``_find_layer_lists``."""
    from actuator.adapters.trl.fastpath.compile import _find_layer_lists

    id_to_name = {id(mod): name for name, mod in model.named_modules()}
    layer_lists = _find_layer_lists(model)
    seen: set[int] = set()
    ordered: list[tuple[int, str, Any]] = []
    for layer_list in layer_lists:
        for layer in layer_list:
            lid = id(layer)
            if lid not in seen:
                seen.add(lid)
                idx = len(ordered)
                ordered.append((idx, id_to_name.get(lid, f"layer_{idx}"), layer))
    return ordered


def _prepare_layer_prompts(
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_examples: int,
    max_length: int,
) -> list[list[int]]:
    from actuator.eval.heldout import prompt_text

    has_template = getattr(tokenizer, "chat_template", None) is not None
    encoded: list[list[int]] = []
    for row in rows[:max_examples]:
        if isinstance(row, str):
            text = row
            messages = None
        elif "messages" in row and isinstance(row["messages"], list):
            messages = list(row["messages"])
            text = None
        elif isinstance(row.get("prompt"), list):
            messages = list(row["prompt"])
            text = None
        else:
            messages = None
            text = prompt_text(row)

        tpl_kwargs = dict(row.get("chat_template_kwargs") or {}) if isinstance(row, Mapping) else {}
        if messages is not None and has_template:
            ids = list(
                tokenizer.apply_chat_template(
                    messages,
                    add_generation_prompt=False,
                    tokenize=True,
                    return_dict=True,
                    **tpl_kwargs,
                )["input_ids"]
            )
        elif text is not None and has_template and "text" not in (row if isinstance(row, Mapping) else {}):
            ids = list(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": text}],
                    add_generation_prompt=True,
                    tokenize=True,
                    return_dict=True,
                    **tpl_kwargs,
                )["input_ids"]
            )
        else:
            raw = text if text is not None else str(row)
            ids = list(tokenizer(raw)["input_ids"])

        ids = ids[:max_length]
        if ids:
            encoded.append(ids)
    return encoded


def _sample_positions(seq_len: int, max_positions: int) -> list[int]:
    """Select up to ``max_positions`` deterministic positions (always including the last token)."""
    if seq_len <= max_positions:
        return list(range(seq_len))
    if max_positions <= 1:
        return [seq_len - 1]
    step = (seq_len - 1) / float(max_positions - 1)
    picks = sorted({min(seq_len - 1, round(i * step)) for i in range(max_positions)})
    if picks[-1] != seq_len - 1:
        picks[-1] = seq_len - 1
    return picks


def _extract_hidden_tensor(output: Any) -> Any | None:
    import torch

    tensor = output[0] if isinstance(output, tuple) else output
    if not isinstance(tensor, torch.Tensor):
        return None
    if tensor.dim() == 2:
        return tensor
    if tensor.dim() >= 3:
        return tensor[0]
    return None


def _input_device(model: Any, requested: str | None) -> Any:
    import torch

    if requested is not None:
        return torch.device(requested)
    dev = getattr(model, "device", None)
    if dev is not None and str(dev) != "meta":
        return dev
    for param in model.parameters():
        if param.device.type != "meta":
            return param.device
    return torch.device("cpu")


def _no_cache_kwargs(module: Any) -> dict[str, Any]:
    import inspect

    try:
        sig = inspect.signature(module.forward)
    except (TypeError, ValueError, AttributeError):
        return {}
    if "use_cache" in sig.parameters or any(
        p.kind == inspect.Parameter.VAR_KEYWORD for p in sig.parameters.values()
    ):
        return {"use_cache": False}
    return {}


def capture_layer_reference(
    base_model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    max_examples: int = 16,
    max_length: int = 512,
    max_positions_per_prompt: int = _DEFAULT_MAX_SEQ_POSITIONS,
    device: str | None = None,
) -> LayerReferenceState:
    """Capture bounded per-layer residual activations from ``base_model`` onto CPU."""
    import torch

    layers = _discover_decoder_layers(base_model)
    if not layers:
        raise ActuatorRefusal(
            "Could not discover text decoder layers for layer-wise activation drift."
        )
    token_ids = _prepare_layer_prompts(
        tokenizer, rows, max_examples=max_examples, max_length=max_length
    )
    sampled_pos = [_sample_positions(len(ids), max_positions_per_prompt) for ids in token_ids]
    dev = _input_device(base_model, device)
    no_cache = _no_cache_kwargs(base_model)

    activations_by_layer: dict[int, list[Any]] = {idx: [] for idx, _, _ in layers}
    hidden_dim = 0
    current_pos_idx: list[Any] = [None]
    handles = []

    def make_hook(layer_idx: int):
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            nonlocal hidden_dim
            h = _extract_hidden_tensor(output)
            if h is None:
                return
            sel = current_pos_idx[0]
            picked = h.index_select(0, sel.to(h.device)) if sel is not None else h
            hidden_dim = int(picked.shape[-1])
            activations_by_layer[layer_idx].append(picked.detach().to(device="cpu", dtype=torch.float16))

        return _hook

    was_training = bool(getattr(base_model, "training", False))
    base_model.eval()
    try:
        for idx, _name, mod in layers:
            handles.append(mod.register_forward_hook(make_hook(idx)))
        with torch.inference_mode():
            for ids, pos in zip(token_ids, sampled_pos, strict=True):
                current_pos_idx[0] = torch.tensor(pos, dtype=torch.long)
                inp = torch.tensor([ids], dtype=torch.long, device=dev)
                base_model(input_ids=inp, **no_cache)
    finally:
        for handle in handles:
            handle.remove()
        if was_training:
            base_model.train(True)

    return LayerReferenceState(
        prompt_token_ids=token_ids,
        sampled_positions=sampled_pos,
        layer_names=[name for _, name, _ in layers],
        activations_by_layer=activations_by_layer,
        hidden_dim=hidden_dim,
    )


def _pair_layer_metrics(base_h: Any, trained_h: Any) -> tuple[float, float, int]:
    """Compute ``(sum_cosine, sum_rel_l2, n_tokens)`` in float32 for matching ``(T, D)`` tensors."""
    import torch

    b = base_h.float()
    t = trained_h.to(device=b.device, dtype=torch.float32)
    diff_norm = torch.linalg.norm(t - b, dim=-1)
    base_norm = torch.linalg.norm(b, dim=-1)
    trained_norm = torch.linalg.norm(t, dim=-1)

    rel_l2 = diff_norm / (base_norm + _EPS)
    cos = ((b * t).sum(dim=-1) / (base_norm * trained_norm + _EPS)).clamp(-1.0, 1.0)
    return float(cos.sum().item()), float(rel_l2.sum().item()), int(b.shape[0])


def compute_layer_drift(
    model: Any,
    tokenizer: Any,
    rows: Sequence[Mapping[str, Any]],
    *,
    base_model: Any | None = None,
    base_reference: LayerReferenceState | None = None,
    max_examples: int = 16,
    max_length: int = 512,
    device: str | None = None,
) -> dict[str, Any]:
    """Compute per-layer residual cosine similarity and relative L2 shift across decoder layers.

    - Adapter-toggle mode (``base_model is None`` and ``base_reference is None``): runs one
      prompt at a time with :func:`adapter_disabled` vs active adapter over ALL prompt tokens.
    - Sequential mode (``base_reference`` provided): compares against CPU reference captures.
    - Direct 2-model mode (``base_model`` provided): compares ``base_model`` vs ``model``.
    """
    import torch

    trained_layers = _discover_decoder_layers(model)
    if not trained_layers:
        return {
            "available": False,
            "reason": "no text decoder layer stack discovered via _find_layer_lists",
        }

    if base_reference is not None:
        if len(base_reference.layer_names) != len(trained_layers):
            return {
                "available": False,
                "reason": (
                    f"decoder layer count differs (base={len(base_reference.layer_names)}, "
                    f"trained={len(trained_layers)})"
                ),
            }
        token_ids = base_reference.prompt_token_ids
        sampled_pos: list[list[int] | None] = list(base_reference.sampled_positions)
    else:
        if base_model is not None:
            base_layers = _discover_decoder_layers(base_model)
            if len(base_layers) != len(trained_layers):
                return {
                    "available": False,
                    "reason": (
                        f"decoder layer count differs (base={len(base_layers)}, "
                        f"trained={len(trained_layers)})"
                    ),
                }
        else:
            base_layers = []
        token_ids = _prepare_layer_prompts(
            tokenizer, rows, max_examples=max_examples, max_length=max_length
        )
        sampled_pos = [None] * len(token_ids)

    if not token_ids:
        return {
            "available": False,
            "reason": "no prompt sequences available for layer activation drift",
        }

    t_dev = _input_device(model, device)
    b_dev = _input_device(base_model, device) if base_model is not None else t_dev
    t_no_cache = _no_cache_kwargs(model)
    b_no_cache = _no_cache_kwargs(base_model) if base_model is not None else t_no_cache

    n_layers = len(trained_layers)
    cos_sums = [0.0] * n_layers
    l2_sums = [0.0] * n_layers
    l2_max = [0.0] * n_layers
    tok_counts = [0] * n_layers

    was_training = bool(getattr(model, "training", False))
    base_was_training = bool(getattr(base_model, "training", False)) if base_model is not None else False
    model.eval()
    if base_model is not None:
        base_model.eval()

    current_capture: dict[int, Any] = {}
    current_pos: list[Any] = [None]
    trained_handles: list[Any] = []
    base_handles: list[Any] = []

    def make_capture_hook(layer_idx: int, target_dict: dict[int, Any]):
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            h = _extract_hidden_tensor(output)
            if h is None:
                return
            sel = current_pos[0]
            picked = h.index_select(0, sel.to(h.device)) if sel is not None else h
            target_dict[layer_idx] = picked.detach().cpu()

        return _hook

    try:
        for idx, _name, mod in trained_layers:
            trained_handles.append(mod.register_forward_hook(make_capture_hook(idx, current_capture)))
        base_capture: dict[int, Any] = {}
        if base_model is not None:
            for idx, _name, mod in base_layers:
                base_handles.append(mod.register_forward_hook(make_capture_hook(idx, base_capture)))

        with torch.inference_mode():
            for ex_i, (ids, pos) in enumerate(zip(token_ids, sampled_pos, strict=True)):
                current_pos[0] = torch.tensor(pos, dtype=torch.long) if pos is not None else None

                # Base activations for this prompt
                if base_reference is not None:
                    base_acts = {
                        idx: base_reference.activations_by_layer[idx][ex_i]
                        for idx in range(n_layers)
                    }
                elif base_model is not None:
                    base_capture.clear()
                    b_inp = torch.tensor([ids], dtype=torch.long, device=b_dev)
                    base_model(input_ids=b_inp, **b_no_cache)
                    base_acts = dict(base_capture)
                    base_capture.clear()
                else:
                    current_capture.clear()
                    t_inp = torch.tensor([ids], dtype=torch.long, device=t_dev)
                    with adapter_disabled(model):
                        model(input_ids=t_inp, **t_no_cache)
                    base_acts = dict(current_capture)
                    current_capture.clear()

                # Trained activations for this prompt
                current_capture.clear()
                t_inp = torch.tensor([ids], dtype=torch.long, device=t_dev)
                model(input_ids=t_inp, **t_no_cache)
                trained_acts = dict(current_capture)
                current_capture.clear()

                for idx in range(n_layers):
                    bh = base_acts.get(idx)
                    th = trained_acts.get(idx)
                    if bh is None or th is None:
                        continue
                    if bh.shape != th.shape:
                        return {
                            "available": False,
                            "reason": (
                                f"activation shape mismatch at layer {idx} "
                                f"(base={tuple(bh.shape)}, trained={tuple(th.shape)})"
                            ),
                        }
                    c_sum, l_sum, n_tok = _pair_layer_metrics(bh, th)
                    if n_tok > 0:
                        cos_sums[idx] += c_sum
                        l2_sums[idx] += l_sum
                        tok_counts[idx] += n_tok
                        l2_max[idx] = max(l2_max[idx], l_sum / n_tok)

                del base_acts, trained_acts
    finally:
        for handle in trained_handles:
            handle.remove()
        for handle in base_handles:
            handle.remove()
        if was_training:
            model.train(True)
        if base_model is not None and base_was_training:
            base_model.train(True)

    layer_records: list[dict[str, Any]] = []
    for idx, name, _mod in trained_layers:
        count = tok_counts[idx]
        if count <= 0:
            continue
        layer_records.append(
            {
                "layer_index": idx,
                "layer_name": name,
                "n_tokens": count,
                "mean_cosine_similarity": round(cos_sums[idx] / count, 6),
                "relative_l2_shift": round(l2_sums[idx] / count, 6),
                "max_prompt_relative_l2_shift": round(l2_max[idx], 6),
            }
        )

    return summarize_layer_drift(layer_records)
