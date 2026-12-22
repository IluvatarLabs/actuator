"""GPU LoRA config normalization, PEFT tensor extraction, and vLLM LoRA coverage checks."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any

from actuator.errors import ActuatorRefusal
from actuator.runtime.vllm_server import VLLM_SUPPORTED_MAX_LORA_RANKS


def _round_vllm_lora_rank(r: int) -> int:
    if (
        isinstance(r, bool)
        or not isinstance(r, int)
        or r <= 0
        or r > VLLM_SUPPORTED_MAX_LORA_RANKS[-1]
    ):
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM LoRA requires 1 <= lora.r <= {VLLM_SUPPORTED_MAX_LORA_RANKS[-1]}, "
            f"got {r!r}. Lower lora.r or set training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"lora_r": r, "max_vllm_lora_rank": VLLM_SUPPORTED_MAX_LORA_RANKS[-1]},
        )
    for allowed in VLLM_SUPPORTED_MAX_LORA_RANKS:
        if allowed >= r:
            return allowed
    raise ActuatorRefusal(
        f"Unsupported LoRA rank {r!r} for shared-weight colocated vLLM.",
        code="incompatible",
        facts={"lora_r": r},
    )


def _cfg_get(cfg: Any, *names: str, default: Any = None) -> Any:
    for name in names:
        if isinstance(cfg, Mapping):
            if name in cfg:
                return cfg[name]
        else:
            sentinel = object()
            val = getattr(cfg, name, sentinel)
            if val is not sentinel:
                return val
    return default


def _normalize_shared_lora_config(lora_config: Any) -> dict[str, Any] | None:
    if lora_config is None:
        return None
    from actuator.recipes.optimizers import lora_shared_vllm_ineligible_reasons

    reasons = lora_shared_vllm_ineligible_reasons(lora_config)
    if reasons:
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM LoRA cannot use this adapter configuration ({'; '.join(reasons)}). "
            "Remove the unsupported option or set training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={"ineligible_reasons": reasons},
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
    raw_r = _cfg_get(lora_config, "r")
    if isinstance(raw_r, bool) or not isinstance(raw_r, int):
        raise ActuatorRefusal(
            f"Shared-weight colocated vLLM LoRA requires an integer lora.r, got {raw_r!r}.",
            code="incompatible",
            facts={"lora_r": raw_r},
        )
    raw_alpha = _cfg_get(lora_config, "lora_alpha", "alpha", default=raw_r)
    alpha_val = float(raw_r if raw_alpha is None else raw_alpha)
    raw_targets = _cfg_get(lora_config, "target_modules", "targets", default="all-linear")
    targets: str | list[str] = (
        raw_targets
        if isinstance(raw_targets, str)
        else ("all-linear" if raw_targets is None else [str(i) for i in raw_targets])
    )
    return {
        "r": raw_r,
        "max_lora_rank": _round_vllm_lora_rank(raw_r),
        "lora_alpha": int(alpha_val) if alpha_val.is_integer() else alpha_val,
        "target_modules": targets,
        "use_rslora": bool(_cfg_get(lora_config, "use_rslora", default=False)),
        "use_dora": False,
        "bias": "none",
    }


def _resolve_hf_param(policy_params: Mapping[str, Any], hf_name: str) -> Any | None:
    parent, sep, attr = hf_name.rpartition(".")
    cands = [
        hf_name,
        *([f"{parent}.base_layer.{attr}"] if sep else []),
        f"base_model.model.{hf_name}",
        *([f"base_model.model.{parent}.base_layer.{attr}"] if sep else []),
        f"base_model.{hf_name}",
        *([f"base_model.{parent}.base_layer.{attr}"] if sep else []),
    ]
    for key in cands:
        if key in policy_params:
            return policy_params[key]
    cand_set = set(cands)
    return next(
        (
            p
            for n, p in policy_params.items()
            if n.replace("._orig_mod.", ".").removeprefix("_orig_mod.") in cand_set
        ),
        None,
    )


def _resolve_active_adapter_name(peft_model: Any) -> str:
    peft_cfgs = getattr(peft_model, "peft_config", None)
    if not isinstance(peft_cfgs, Mapping) or not peft_cfgs:
        raise RuntimeError(
            (
                "Shared-weight LoRA sync expected a PEFT model with peft_config, got "
                f"{type(peft_model).__name__}."
            )
        )
    active = getattr(peft_model, "active_adapter", None)
    if isinstance(active, (list, tuple)):
        if len(active) != 1:
            raise RuntimeError(
                f"Shared-weight LoRA sync requires exactly 1 active adapter, got {list(active)!r}."
            )
        active = active[0]
    if isinstance(active, str) and active in peft_cfgs:
        return active
    if len(peft_cfgs) == 1:
        return str(next(iter(peft_cfgs)))
    if "default" in peft_cfgs:
        return "default"
    raise RuntimeError(
        (
            f"Could not determine active PEFT adapter from active_adapter={active!r} and keys="
            f"{list(peft_cfgs)!r}."
        )
    )


def _container_get(container: Any, key: str, types: tuple[type, ...], default: Any = None) -> Any:
    return container[key] if (isinstance(container, types) and key in container) else default


def _extract_module_lora_pair(
    mod_path: str,
    mod: Any,
    active_adapter: str,
    container_types: tuple[type, ...],
    *,
    device: Any,
    dtype: Any,
    embedding: bool,
) -> dict[str, Any]:
    import torch

    a_attr, b_attr = ("lora_embedding_A", "lora_embedding_B") if embedding else ("lora_A", "lora_B")
    a_map = getattr(mod, a_attr, None)
    b_map = getattr(mod, b_attr, None)
    has_a = isinstance(a_map, container_types) and active_adapter in a_map
    has_b = isinstance(b_map, container_types) and active_adapter in b_map
    if not has_a and not has_b:
        return {}
    if has_a != has_b:
        raise RuntimeError(
            (
                f"Shared-weight LoRA layer {mod_path!r} has an incomplete adapter pair for "
                f"{active_adapter!r} ({a_attr}={has_a}, {b_attr}={has_b})."
            )
        )
    if getattr(mod, "merged", False):
        raise RuntimeError(
            (
                f"Shared-weight LoRA layer {mod_path!r} is already merged into base weights; "
                "refusing to double-apply adapter in vLLM."
            )
        )
    if _container_get(
        getattr(mod, "lora_variant", None), active_adapter, container_types
    ) is not None or (
        not embedding
        and _container_get(
            getattr(mod, "lora_magnitude_vector", None), active_adapter, container_types
        )
        is not None
    ):
        raise ActuatorRefusal(
            (
                f"Shared-weight LoRA layer {mod_path!r} uses an unsupported LoRA variant "
                "(such as DoRA)."
            ),
            code="incompatible",
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
    if not embedding:
        if _container_get(getattr(mod, "lora_bias", None), active_adapter, container_types, False):
            raise ActuatorRefusal(
                (
                    f"Shared-weight LoRA layer {mod_path!r} has adapter bias enabled, which "
                    "colocated vLLM does not support."
                ),
                code="incompatible",
                remedies=({"set": {"use_vllm": False}},),
            )
        if getattr(mod, "fan_in_fan_out", False):
            raise ActuatorRefusal(
                (
                    f"Shared-weight LoRA layer {mod_path!r} uses fan_in_fan_out=True, "
                    "unsupported by zero-copy vLLM LoRA sync."
                ),
                code="incompatible",
                remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
            )

    a_mod = a_map[active_adapter]
    b_mod = b_map[active_adapter]
    if not embedding and (
        getattr(a_mod, "bias", None) is not None or getattr(b_mod, "bias", None) is not None
    ):
        raise ActuatorRefusal(
            (
                f"Shared-weight LoRA layer {mod_path!r} has non-empty adapter bias "
                "parameters, which vLLM LoRA does not support."
            ),
            code="incompatible",
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
    a_w, b_w = (
        (a_mod, b_mod)
        if embedding
        else (getattr(a_mod, "weight", a_mod), getattr(b_mod, "weight", b_mod))
    )
    if not isinstance(a_w, torch.Tensor) or not isinstance(b_w, torch.Tensor):
        raise RuntimeError(
            (
                f"Shared-weight LoRA layer {mod_path!r} returned non-tensor adapter weights ("
                f"{type(a_w).__name__}, {type(b_w).__name__})."
            )
        )
    clean = ".".join(seg for seg in mod_path.split(".") if seg and seg != "_orig_mod")
    prefix = f"base_model.model.{clean}" if clean else "base_model.model"
    k_a, k_b = (
        (f"{prefix}.lora_embedding_A", f"{prefix}.lora_embedding_B")
        if embedding
        else (f"{prefix}.lora_A.weight", f"{prefix}.lora_B.weight")
    )
    return {
        k_a: a_w.detach().to(device=device, dtype=dtype, copy=True).contiguous(),
        k_b: b_w.detach().to(device=device, dtype=dtype, copy=True).contiguous(),
    }


def _extract_active_lora_tensors(
    peft_model: Any, active_adapter: str, *, device: Any, dtype: Any
) -> dict[str, Any]:
    import torch
    from torch import nn

    ctypes: tuple[type, ...] = (Mapping, nn.ModuleDict, nn.ParameterDict)
    base_model = (
        peft_model.get_base_model()
        if callable(getattr(peft_model, "get_base_model", None))
        else peft_model
    )
    tensors: dict[str, Any] = {}
    with torch.no_grad():
        for mod_path, mod in base_model.named_modules():
            mts_map = getattr(mod, "modules_to_save", None)
            if isinstance(mts_map, ctypes) and active_adapter in mts_map:
                raise ActuatorRefusal(
                    (
                        f"Shared-weight LoRA module {mod_path!r} uses modules_to_save for "
                        f"adapter {active_adapter!r}, which vLLM LoRA does not support."
                    ),
                    code="incompatible",
                    facts={"module": mod_path, "active_adapter": active_adapter},
                    remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
                )
            tensors.update(
                _extract_module_lora_pair(
                    mod_path,
                    mod,
                    active_adapter,
                    ctypes,
                    device=device,
                    dtype=dtype,
                    embedding=False,
                )
            )
            tensors.update(
                _extract_module_lora_pair(
                    mod_path,
                    mod,
                    active_adapter,
                    ctypes,
                    device=device,
                    dtype=dtype,
                    embedding=True,
                )
            )
    if not tensors:
        raise RuntimeError(
            (
                "Shared-weight LoRA sync extracted 0 adapter tensors for active adapter "
                f"{active_adapter!r} from {type(peft_model).__name__}."
            )
        )
    return tensors


def _verify_vllm_lora_coverage(
    adapter_manager: Any,
    vllm_model: Any,
    lora_model: Any,
    all_parsed_names: set[str],
    emb_names: set[str],
    next_id: int,
) -> None:
    vllm_lora_mods = getattr(adapter_manager, "modules", None)
    if vllm_lora_mods is None or not hasattr(vllm_lora_mods, "keys"):
        adapter_manager.remove_adapter(next_id)
        raise RuntimeError(
            (
                "Shared-weight vLLM adapter_manager has no inspectable .modules registry; "
                "cannot verify full LoRA target coverage."
            )
        )
    get_lw = getattr(adapter_manager, "_get_lora_layer_weights", None)
    packed_mods = getattr(adapter_manager, "packed_modules", None)
    packed_map = getattr(adapter_manager, "packed_modules_mapping", None)
    if not isinstance(packed_map, Mapping):
        packed_map = getattr(vllm_model, "packed_modules_mapping", None)

    covered: set[str] = set()
    for mod_name_raw in vllm_lora_mods:
        mod_name = str(mod_name_raw)
        lw = get_lw(lora_model, mod_name) if callable(get_lw) else None
        if mod_name in all_parsed_names and (not callable(get_lw) or lw is not None):
            covered.add(mod_name)
        parent, sep, leaf = mod_name.rpartition(".")
        if isinstance(packed_mods, Mapping) and mod_name in packed_mods:
            sub_names = [
                str(s) if ("." in str(s) or not sep) else f"{parent}.{s}"
                for s in packed_mods[mod_name]
            ]
        elif isinstance(packed_map, Mapping) and leaf in packed_map:
            raw_s = packed_map[leaf]
            sub_names = [
                f"{parent}.{s}" if sep else str(s)
                for s in (raw_s if isinstance(raw_s, (list, tuple)) else (raw_s,))
            ]
        else:
            sub_names = []
        present = [(i, sf) for i, sf in enumerate(sub_names) if sf in all_parsed_names]
        if present and (not callable(get_lw) or lw is not None):
            subloras = getattr(lw, "subloras", None)
            for idx, sf in present:
                if (
                    not (isinstance(subloras, (list, tuple)) and idx < len(subloras))
                    or subloras[idx] is not None
                ):
                    covered.add(sf)

    vllm_emb_mods = getattr(adapter_manager, "embeddings_modules", None)
    if vllm_emb_mods is not None and hasattr(vllm_emb_mods, "keys"):
        for mod_name_raw in vllm_emb_mods:
            mn = str(mod_name_raw)
            if mn in all_parsed_names and (
                not callable(get_lw) or get_lw(lora_model, mn) is not None or mn in emb_names
            ):
                covered.add(mn)

    uncovered = sorted(all_parsed_names - covered)
    if uncovered:
        adapter_manager.remove_adapter(next_id)
        preview = ", ".join(uncovered[:8]) + (
            f" (+{len(uncovered) - 8} more)" if len(uncovered) > 8 else ""
        )
        raise ActuatorRefusal(
            f"Shared-weight vLLM LoRA sync did not cover all trained adapter modules ({len(uncovered)}/{len(all_parsed_names)} uncovered: {preview}). "
            "Restrict lora.targets to modules supported by vLLM LoRA or switch to training.vllm_weight_sharing: sleep.",
            code="incompatible",
            facts={
                "uncovered_modules": uncovered[:16],
                "uncovered_count": len(uncovered),
                "total_lora_modules": len(all_parsed_names),
            },
            remedies=({"set": {"vllm_weight_sharing": "sleep"}},),
        )
