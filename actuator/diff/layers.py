"""Layer-wise residual activation drift and pure-tensor LoRA spectral / intruder-dimension profiler.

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

from actuator.diff.tokens import _model_input_device as _input_device
from actuator.diff.tokens import _no_cache_kwargs, adapter_disabled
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
    """Spectral-entropy effective rank ``exp(-sum(p_i * log(p_i)))`` (Roy & Vetterli, 2007)."""
    positives = [
        float(s)
        for s in singular_values
        if isinstance(s, (int, float)) and math.isfinite(s) and float(s) > eps
    ]
    if not positives:
        return 0.0
    total = math.fsum(positives)
    if total <= eps:
        return 0.0
    entropy = -math.fsum((s / total) * math.log(s / total) for s in positives)
    return min(float(len(positives)), max(1.0, math.exp(max(0.0, entropy))))


def assess_forgetting_risk(
    modules: Sequence[Mapping[str, Any]],
    *,
    top_k: int = DEFAULT_TOP_K,
    mean_threshold: float = 2.0,
    module_threshold: int | None = None,
) -> dict[str, Any]:
    """Aggregate intruder-dimension counts across adapted modules and flag forgetting risk."""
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
    reason = (
        f"detected {total} intruder dimension(s) across {len(scored)} adapted modules "
        f"(mean {mean_val:.2f}/module, worst {worst_name} with {worst_count}/{top_k}), "
        "indicating high catastrophic-forgetting risk"
        if high_risk
        else None
    )
    return {
        "total_intruder_dimensions": total,
        "mean_intruder_dimensions": round(mean_val, 4),
        "max_intruder_module": {"module": worst_name, "intruder_dimensions": worst_count},
        "high_forgetting_risk": high_risk,
        "forgetting_risk_reason": reason,
    }


def summarize_layer_drift(layers: Sequence[Mapping[str, Any]], *, top_n: int = 5) -> dict[str, Any]:
    """Aggregate per-layer residual activation drift records into the ``layers`` block."""
    if not layers:
        return {"available": False, "reason": "no decoder layers produced activations to compare"}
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


def _strip_base_prefix(module_name: str) -> str:
    for prefix in ("base_model.model.", "base_model."):
        if module_name.startswith(prefix):
            return module_name.removeprefix(prefix)
    return module_name


def _match_pattern(module_name: str, pattern_map: Mapping[str, Any] | None) -> Any | None:
    if not isinstance(pattern_map, Mapping) or not pattern_map:
        return None
    cleaned = _strip_base_prefix(module_name)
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
    rank_override = _match_pattern(module_name, cfg.get("rank_pattern"))
    r = int(rank_override) if rank_override is not None else int(actual_rank or cfg.get("r") or 1)
    r = r if r > 0 else max(1, int(actual_rank))
    alpha_override = _match_pattern(module_name, cfg.get("alpha_pattern"))
    alpha = float(alpha_override) if alpha_override is not None else float(cfg.get("lora_alpha", r))
    scale = alpha / math.sqrt(r) if bool(cfg.get("use_rslora", False)) else alpha / float(r)
    return r, alpha, scale


def _group_lora_keys(tensor_names: Sequence[str]) -> list[tuple[str, str, str, bool]]:
    grouped: dict[tuple[str, bool], dict[str, str]] = {}
    for name in sorted(tensor_names):
        match = _LORA_SUFFIX_RE.match(name)
        if match is None:
            continue
        kind = match.group("kind")
        grouped.setdefault((match.group("module"), "embedding" in kind), {})[
            "A" if kind.endswith("A") else "B"
        ] = name
    return [
        (mod, sides["A"], sides["B"], is_emb)
        for (mod, is_emb), sides in sorted(grouped.items())
        if "A" in sides and "B" in sides
    ]


def _candidate_base_weight_keys(module_name: str) -> list[str]:
    stripped = _strip_base_prefix(module_name)
    alt = (
        f"{stripped.removeprefix('model.')}.weight"
        if stripped.startswith("model.")
        else f"model.{stripped}.weight"
    )
    return list(dict.fromkeys([f"{stripped}.weight", alt]))


def _index_safetensors_dir(weights_dir: Path) -> dict[str, Path]:
    index_file = weights_dir / "model.safetensors.index.json"
    if index_file.is_file():
        try:
            index = json.loads(index_file.read_text(encoding="utf-8"))
        except (OSError, ValueError):
            index = {}
        weight_map = index.get("weight_map") if isinstance(index, Mapping) else None
        if isinstance(weight_map, Mapping):
            out = {
                str(k): weights_dir / str(f)
                for k, f in weight_map.items()
                if (weights_dir / str(f)).is_file()
            }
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
        except Exception as exc:
            _LOGGER.debug("Skipping unreadable safetensors file %s: %s", shard, exc)
    return key_to_file


def _top_k_singular_subspace(matrix: Any, k: int, *, device: str | None = None) -> tuple[Any, Any]:
    import torch

    target_dev = torch.device(device) if device is not None else matrix.device
    if target_dev != matrix.device:
        matrix = matrix.to(target_dev)
    rng_devices = (
        [torch.cuda.current_device() if target_dev.index is None else target_dev.index]
        if target_dev.type == "cuda"
        else []
    )
    m = int(matrix.shape[0])
    n = int(matrix.shape[1])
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
    import torch

    m = int(base_weight_f32.shape[0])
    n = int(base_weight_f32.shape[1])
    eff_k = min(top_k, m, n)
    if eff_k <= 0 or (eff_k >= m and eff_k >= n):
        return 0, 1.0
    u_base, v_base = _top_k_singular_subspace(base_weight_f32, eff_k, device=device)
    u_tuned, v_tuned = _top_k_singular_subspace(tuned_weight_f32, eff_k, device=device)

    cos_parts = []
    if eff_k < m:
        cos_parts.append(torch.linalg.norm(u_base.T @ u_tuned, dim=0).clamp(0.0, 1.0))
    if eff_k < n:
        cos_parts.append(torch.linalg.norm(v_base.T @ v_tuned, dim=0).clamp(0.0, 1.0))
    subspace_cos = (
        cos_parts[0] if len(cos_parts) == 1 else torch.minimum(cos_parts[0], cos_parts[1])
    )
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
    import torch

    def _run_on(dev: str | None) -> tuple[float | None, int, float]:
        w_f32 = base_w.to(dev).float() if dev is not None else base_w.float()
        b_dev = b_mat.to(w_f32.device) if w_f32.device != b_mat.device else b_mat
        a_dev = a_mat.to(w_f32.device) if w_f32.device != a_mat.device else a_mat
        try:
            w_frob = float(torch.linalg.norm(w_f32, ord="fro").item())
            ratio = (
                round(delta_frob / w_frob, 6) if w_frob > _EPS and math.isfinite(w_frob) else None
            )
            w_plus = torch.addmm(w_f32, b_dev, a_dev, alpha=scale)
            try:
                intruder_count, min_cos = _count_intruder_dimensions(
                    w_f32, w_plus, top_k=top_k, threshold=intruder_threshold, device=dev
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
                "CUDA OOM during LoRA intruder-dimension SVD on %s; retrying on CPU.", svd_device
            )
            torch.cuda.empty_cache()
    return _run_on(None)


def _analyze_one_lora_module(
    module_name: str,
    raw_a: Any,
    raw_b: Any,
    *,
    is_embedding: bool,
    cfg: Mapping[str, Any],
    base_ctx: Mapping[str, Any],
) -> dict[str, Any]:
    import torch
    from safetensors import safe_open

    b_mat, a_mat = (raw_a.T, raw_b.T) if is_embedding else (raw_b, raw_a)
    r_cfg, alpha, scale = _resolve_lora_scale(module_name, cfg, int(a_mat.shape[0]))
    _q_b, r_b = torch.linalg.qr(b_mat, mode="reduced")
    _q_a, r_a = torch.linalg.qr(a_mat.T, mode="reduced")
    s_vals = [
        float(s) for s in torch.linalg.svdvals(scale * (r_b @ r_a.T)).tolist() if math.isfinite(s)
    ]
    eff_r = effective_rank(s_vals)
    delta_frob = math.sqrt(math.fsum(s * s for s in s_vals))

    frob_ratio = intruder_count = min_cos = note = None
    base_map: Mapping[str, Path] = base_ctx["base_map"]
    if base_map:
        matched_key = next(
            (c for c in _candidate_base_weight_keys(module_name) if c in base_map), None
        )
        if matched_key is None:
            note = "matching base tensor key not found in safetensors"
        else:
            shard = base_map[matched_key]
            handles: dict[Path, Any] = base_ctx["base_handles"]
            if shard not in handles:
                handles[shard] = base_ctx["stack"].enter_context(
                    safe_open(str(shard), framework="pt", device="cpu")
                )
            base_w = handles[shard].get_tensor(matched_key)
            expected_shape = (int(b_mat.shape[0]), int(a_mat.shape[1]))
            if not base_w.is_floating_point() or tuple(base_w.shape) != expected_shape:
                note = (
                    f"base weight dtype/shape {base_w.dtype}/{tuple(base_w.shape)} "
                    f"incompatible with delta shape {expected_shape}"
                )
            else:
                frob_ratio, intruder_count, min_cos = _score_base_vs_tuned_module(
                    base_w,
                    b_mat,
                    a_mat,
                    scale=scale,
                    delta_frob=delta_frob,
                    top_k=base_ctx["top_k"],
                    intruder_threshold=base_ctx["intruder_threshold"],
                    svd_device=base_ctx["svd_device"],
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
        "frobenius_ratio": frob_ratio,
        "top_singular_values": [round(s, 6) for s in s_vals[: min(base_ctx["top_k"], len(s_vals))]],
        "intruder_dimensions": intruder_count,
        "min_subspace_cosine": min_cos,
    }
    if note is not None:
        rec["base_weight_note"] = note
    return rec


def analyze_lora_spectrum(
    adapter_dir: str | Path,
    *,
    base_weights_dir: str | Path | None = None,
    top_k: int = DEFAULT_TOP_K,
    intruder_threshold: float = DEFAULT_INTRUDER_THRESHOLD,
    device: str | None = None,
) -> dict[str, Any]:
    """Pure-tensor LoRA spectral & intruder-dimension profiler (zero GPU forward pass)."""
    if top_k < 1:
        raise ValueError(f"top_k must be >= 1, got {top_k}")
    if not 0.0 < intruder_threshold <= 1.0:
        raise ValueError(f"intruder_threshold must be in (0, 1], got {intruder_threshold}")

    adapter_path = Path(adapter_dir).expanduser()
    cfg_path = adapter_path / "adapter_config.json"
    st_path = adapter_path / "adapter_model.safetensors"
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
    if not st_path.is_file():
        raise ActuatorRefusal(
            f"{adapter_path} does not contain adapter_model.safetensors; "
            "pure-tensor LoRA spectral analysis requires safetensors adapter weights."
        )

    import torch
    from safetensors import safe_open

    svd_device = (
        str(device)
        if device is not None and str(device).startswith("cuda") and torch.cuda.is_available()
        else None
    )
    base_dir_path = Path(base_weights_dir).expanduser() if base_weights_dir is not None else None
    base_map = (
        _index_safetensors_dir(base_dir_path)
        if (base_dir_path is not None and base_dir_path.is_dir())
        else {}
    )
    if base_dir_path is not None and not base_dir_path.is_dir():
        base_dir_path = None

    module_records: list[dict[str, Any]] = []
    try:
        with contextlib.ExitStack() as stack, torch.inference_mode():
            adapter_handle = stack.enter_context(
                safe_open(str(st_path), framework="pt", device="cpu")
            )
            base_ctx = {
                "base_map": base_map,
                "base_handles": {},
                "stack": stack,
                "top_k": top_k,
                "intruder_threshold": intruder_threshold,
                "svd_device": svd_device,
            }
            for module_name, key_a, key_b, is_emb in _group_lora_keys(list(adapter_handle.keys())):
                raw_a = adapter_handle.get_tensor(key_a).float()
                raw_b = adapter_handle.get_tensor(key_b).float()
                module_records.append(
                    _analyze_one_lora_module(
                        module_name, raw_a, raw_b, is_embedding=is_emb, cfg=cfg, base_ctx=base_ctx
                    )
                )
                del raw_a, raw_b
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
        "mean_frobenius_ratio": round(math.fsum(ratios) / len(ratios), 6) if ratios else None,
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
    from actuator.adapters.trl.fastpath.compile import _find_layer_lists

    id_to_name = {id(mod): name for name, mod in model.named_modules()}
    seen: set[int] = set()
    ordered: list[tuple[int, str, Any]] = []
    for layer_list in _find_layer_lists(model):
        for layer in layer_list:
            lid = id(layer)
            if lid not in seen:
                seen.add(lid)
                idx = len(ordered)
                ordered.append((idx, id_to_name.get(lid, f"layer_{idx}"), layer))
    return ordered


def _prepare_layer_prompts(
    tokenizer: Any, rows: Sequence[Mapping[str, Any]], *, max_examples: int, max_length: int
) -> list[list[int]]:
    from actuator.eval.heldout import prompt_text

    has_template = getattr(tokenizer, "chat_template", None) is not None
    encoded: list[list[int]] = []
    for row in rows[:max_examples]:
        messages = text = None
        if isinstance(row, str):
            text = row
        elif isinstance(row.get("messages"), list):
            messages = list(row["messages"])
        elif isinstance(row.get("prompt"), list):
            messages = list(row["prompt"])
        else:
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
        elif (
            text is not None
            and has_template
            and "text" not in (row if isinstance(row, Mapping) else {})
        ):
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
            ids = list(tokenizer(text if text is not None else str(row))["input_ids"])
        ids = ids[:max_length]
        if ids:
            encoded.append(ids)
    return encoded


def _sample_positions(seq_len: int, max_positions: int) -> list[int]:
    if seq_len <= max_positions:
        return list(range(seq_len))
    if max_positions <= 1:
        return [seq_len - 1]
    step = (seq_len - 1) / float(max_positions - 1)
    picks = sorted({min(seq_len - 1, round(i * step)) for i in range(max_positions)})
    picks[-1] = seq_len - 1
    return picks


def _extract_hidden_tensor(output: Any) -> Any | None:
    import torch

    tensor = output[0] if isinstance(output, tuple) else output
    if not isinstance(tensor, torch.Tensor):
        return None
    return tensor if tensor.dim() == 2 else (tensor[0] if tensor.dim() >= 3 else None)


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
            activations_by_layer[layer_idx].append(
                picked.detach().to(device="cpu", dtype=torch.float16)
            )

        return _hook

    was_training = bool(getattr(base_model, "training", False))
    base_model.eval()
    try:
        handles = [mod.register_forward_hook(make_hook(idx)) for idx, _name, mod in layers]
        with torch.inference_mode():
            for ids, pos in zip(token_ids, sampled_pos, strict=True):
                current_pos_idx[0] = torch.tensor(pos, dtype=torch.long)
                base_model(input_ids=torch.tensor([ids], dtype=torch.long, device=dev), **no_cache)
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
    import torch

    b = base_h.float()
    t = trained_h.to(device=b.device, dtype=torch.float32)
    base_norm = torch.linalg.norm(b, dim=-1)
    trained_norm = torch.linalg.norm(t, dim=-1)
    rel_l2 = torch.linalg.norm(t - b, dim=-1) / (base_norm + _EPS)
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
    """Compute per-layer residual cosine similarity and relative L2 shift across decoder layers."""
    import torch

    trained_layers = _discover_decoder_layers(model)
    if not trained_layers:
        return {
            "available": False,
            "reason": "no text decoder layer stack discovered via _find_layer_lists",
        }

    base_layers = (
        _discover_decoder_layers(base_model)
        if (base_reference is None and base_model is not None)
        else []
    )
    expected_n = (
        len(base_reference.layer_names)
        if base_reference is not None
        else (len(base_layers) if base_model is not None else len(trained_layers))
    )
    if expected_n != len(trained_layers):
        return {
            "available": False,
            "reason": (
                f"decoder layer count differs (base={expected_n}, trained={len(trained_layers)})"
            ),
        }

    if base_reference is not None:
        token_ids = base_reference.prompt_token_ids
        sampled_pos: list[list[int] | None] = list(base_reference.sampled_positions)
    else:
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
    base_was_training = (
        bool(getattr(base_model, "training", False)) if base_model is not None else False
    )
    model.eval()
    if base_model is not None:
        base_model.eval()

    current_capture: dict[int, Any] = {}
    base_capture: dict[int, Any] = {}
    current_pos: list[Any] = [None]
    handles: list[Any] = []

    def make_capture_hook(layer_idx: int, target_dict: dict[int, Any]):
        def _hook(_mod: Any, _inp: Any, output: Any) -> None:
            h = _extract_hidden_tensor(output)
            if h is None:
                return
            sel = current_pos[0]
            target_dict[layer_idx] = (
                (h.index_select(0, sel.to(h.device)) if sel is not None else h).detach().cpu()
            )

        return _hook

    try:
        handles.extend(
            mod.register_forward_hook(make_capture_hook(idx, current_capture))
            for idx, _, mod in trained_layers
        )
        handles.extend(
            mod.register_forward_hook(make_capture_hook(idx, base_capture))
            for idx, _, mod in base_layers
        )
        with torch.inference_mode():
            for ex_i, (ids, pos) in enumerate(zip(token_ids, sampled_pos, strict=True)):
                current_pos[0] = torch.tensor(pos, dtype=torch.long) if pos is not None else None
                if base_reference is not None:
                    base_acts = {
                        idx: base_reference.activations_by_layer[idx][ex_i]
                        for idx in range(n_layers)
                    }
                elif base_model is not None:
                    base_capture.clear()
                    base_model(
                        input_ids=torch.tensor([ids], dtype=torch.long, device=b_dev), **b_no_cache
                    )
                    base_acts = dict(base_capture)
                else:
                    current_capture.clear()
                    with adapter_disabled(model):
                        model(
                            input_ids=torch.tensor([ids], dtype=torch.long, device=t_dev),
                            **t_no_cache,
                        )
                    base_acts = dict(current_capture)

                current_capture.clear()
                model(input_ids=torch.tensor([ids], dtype=torch.long, device=t_dev), **t_no_cache)
                trained_acts = dict(current_capture)
                for idx in range(n_layers):
                    bh = base_acts.get(idx)
                    th = trained_acts.get(idx)
                    if bh is None or th is None:
                        continue
                    if bh.shape != th.shape:
                        return {
                            "available": False,
                            "reason": (
                                f"activation shape mismatch at layer {idx} (base="
                                f"{tuple(bh.shape)}, trained={tuple(th.shape)})"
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
        for handle in handles:
            handle.remove()
        if was_training:
            model.train(True)
        if base_model is not None and base_was_training:
            base_model.train(True)

    return summarize_layer_drift(
        [
            {
                "layer_index": idx,
                "layer_name": name,
                "n_tokens": tok_counts[idx],
                "mean_cosine_similarity": round(cos_sums[idx] / tok_counts[idx], 6),
                "relative_l2_shift": round(l2_sums[idx] / tok_counts[idx], 6),
                "max_prompt_relative_l2_shift": round(l2_max[idx], 6),
            }
            for idx, name, _ in trained_layers
            if tok_counts[idx] > 0
        ]
    )
