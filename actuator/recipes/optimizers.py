"""Registry of custom optimizer specifications and single-GPU vLLM sharing resolution.

Pure stdlib (zero ``torch`` imports) so schema validation, compatibility checks,
memory estimation, hardware refusals, and CLI pre-flight can all inspect custom
optimizer contracts before any model weights or PyTorch runtime load.
"""

from __future__ import annotations

import json
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal

__all__ = [
    "CUSTOM_OPTIMIZERS",
    "SHARED_VLLM_SUPPORTED_MODEL_ARGS",
    "VLLM_ALLOWED_LORA_RANKS",
    "CustomOptimizerSpec",
    "custom_optimizer_names",
    "get_custom_optimizer",
    "is_actgra_optimizer",
    "is_custom_optimizer",
    "lora_colocated_vllm_ineligible_reasons",
    "lora_shared_vllm_ineligible_reasons",
    "resolve_effective_shared_lora_config",
    "resolve_vllm_weight_sharing_auto",
    "round_vllm_lora_rank",
    "unsupported_shared_vllm_model_args",
]

VLLM_ALLOWED_LORA_RANKS: tuple[int, ...] = (1, 8, 16, 32, 64, 128, 256, 320, 512)
SHARED_VLLM_SUPPORTED_MODEL_ARGS: frozenset[str] = frozenset(
    {"trust_remote_code", "attn_implementation", "dtype", "torch_dtype"}
)


@dataclass(frozen=True)
class CustomOptimizerSpec:
    """Declarative capability and compatibility contract for a custom optimizer."""

    name: str
    requires_bf16_weights: bool
    uses_linear_hooks: bool
    ddp_safe: bool
    fsdp2_safe: bool
    cuda_only: bool
    requires_full_weights: bool
    min_compute_capability: tuple[int, int]
    supported_kinds: tuple[str, ...]
    default_export_mode: str


CUSTOM_OPTIMIZERS: dict[str, CustomOptimizerSpec] = {
    "actgra": CustomOptimizerSpec(
        name="actgra",
        requires_bf16_weights=True,
        uses_linear_hooks=True,
        ddp_safe=True,
        fsdp2_safe=False,
        cuda_only=True,
        requires_full_weights=True,
        min_compute_capability=(8, 0),
        supported_kinds=("sft", "grpo", "orpo", "dpo"),
        default_export_mode="merged",
    ),
}


def get_custom_optimizer(name: str | None) -> CustomOptimizerSpec | None:
    """Return the :class:`CustomOptimizerSpec` for ``name``, or ``None`` for stock optimizers."""
    if not isinstance(name, str):
        return None
    key = name.strip().lower()
    if not key:
        return None
    return CUSTOM_OPTIMIZERS.get(key)


def is_custom_optimizer(name: str | None) -> bool:
    """Return ``True`` when ``name`` matches a registered custom optimizer."""
    return get_custom_optimizer(name) is not None


def is_actgra_optimizer(name: str | None) -> bool:
    """Return ``True`` when ``name`` selects the ActGRA low-memory full-weight optimizer."""
    spec = get_custom_optimizer(name)
    return spec is not None and spec.name == "actgra"


def custom_optimizer_names() -> tuple[str, ...]:
    """Return the registered custom optimizer names in deterministic order."""
    return tuple(CUSTOM_OPTIMIZERS)


# ---------------------------------------------------------------------------
# Zero-torch auto-resolution for single-GPU colocated vLLM weight sharing
# ---------------------------------------------------------------------------

_HYBRID_OR_SSM_MODEL_TYPES: frozenset[str] = frozenset(
    {
        "bamba",
        "falcon_h1",
        "falcon_mamba",
        "granite_hybrid",
        "granitemoehybrid",
        "jamba",
        "lfm2",
        "mamba",
        "mamba2",
        "minimax",
        "nemotron_h",
        "qwen3_5",
        "qwen3_5_text",
        "qwen3_next",
        "recurrent_gemma",
        "rwkv",
        "zamba",
        "zamba2",
    }
)

_NON_DENSE_LAYER_TOKENS: tuple[str, ...] = (
    "linear",
    "mamba",
    "ssm",
    "conv",
    "gdn",
    "delta",
    "recurrent",
    "rwkv",
    "hyena",
    "retnet",
)

_EXPERT_CONFIG_KEYS: tuple[str, ...] = (
    "num_local_experts",
    "n_routed_experts",
    "num_experts",
    "moe_num_experts",
)

_VISION_CONFIG_KEYS: tuple[str, ...] = (
    "vision_config",
    "visual",
    "visual_config",
    "vision_tower",
    "image_token_id",
    "image_token_index",
    "audio_config",
)


def _cfg_get(obj: Any, key: str, default: Any = None) -> Any:
    if obj is None:
        return default
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


def _config_as_dict(config: Any) -> dict[str, Any]:
    if config is None:
        return {}
    if isinstance(config, Mapping):
        return dict(config)
    to_dict = getattr(config, "to_dict", None)
    if callable(to_dict):
        raw = to_dict()
        if isinstance(raw, Mapping):
            return dict(raw)
    return (
        {k: v for k, v in vars(config).items() if not k.startswith("_")}
        if hasattr(config, "__dict__")
        else {}
    )


def _positive_int(value: Any) -> int:
    if isinstance(value, bool) or not isinstance(value, int):
        return 0
    return value if value > 0 else 0


def _config_is_dense_text_causal_lm(config: Any) -> bool:
    """Return ``True`` when ``config`` describes a dense text-only causal LM (not VLM/MoE/hybrid)."""
    if config is None:
        return False
    data = _config_as_dict(config)
    if not data:
        return False

    # Pre-quantized checkpoints cannot alias 16-bit full weights directly.
    if data.get("quantization_config") or data.get("is_quantized") is True:
        return False

    # Vision / multimodal models.
    if (
        data.get("is_vlm")
        or data.get("has_processor")
        or data.get("has_vision_tower")
        or any(data.get(k) is not None for k in _VISION_CONFIG_KEYS)
    ):
        return False
    archs = data.get("architectures")
    if isinstance(archs, Sequence) and not isinstance(archs, (str, bytes)):
        for arch in archs:
            low = str(arch).lower()
            if any(
                tok in low for tok in ("vision", "vlfor", "multimodal", "conditionalgeneration")
            ):
                # Gemma3ForConditionalGeneration / Qwen2VLForConditionalGeneration etc.
                return False

    text = data.get("text_config")
    text_map = _config_as_dict(text) if text is not None else data

    # Mixture-of-Experts models.
    if data.get("is_moe") is True or text_map.get("is_moe") is True:
        return False
    for source in (data, text_map):
        if any(_positive_int(source.get(k)) > 0 for k in _EXPERT_CONFIG_KEYS):
            return False
        if _positive_int(source.get("moe_intermediate_size")) > 0:
            return False

    # Hybrid / linear-attention / state-space models (e.g. GDN, Mamba, Jamba, hybrid Qwen).
    if data.get("is_hybrid") is True or text_map.get("is_hybrid") is True:
        return False
    for source in (data, text_map):
        model_type = str(source.get("model_type") or "").strip().lower()
        if model_type in _HYBRID_OR_SSM_MODEL_TYPES:
            return False
        if (
            _positive_int(source.get("linear_conv_kernel_dim")) > 0
            or _positive_int(source.get("state_size")) > 0
        ):
            return False
        layer_types = source.get("layer_types")
        if isinstance(layer_types, Sequence) and not isinstance(layer_types, (str, bytes)):
            for lt in layer_types:
                low_lt = str(lt).strip().lower()
                if any(tok in low_lt for tok in _NON_DENSE_LAYER_TOKENS):
                    return False

    return True


def _looks_like_gguf(model: Any, gguf_file: Any) -> bool:
    if isinstance(gguf_file, str) and gguf_file.strip():
        return True
    if isinstance(model, str) and model.strip().lower().endswith(".gguf"):
        return True
    return False


def round_vllm_lora_rank(rank: int) -> int:
    """Round LoRA rank *rank* up to the smallest vLLM-supported ``max_lora_rank``."""
    if isinstance(rank, bool) or not isinstance(rank, int) or rank <= 0:
        raise ValueError(f"LoRA rank must be a positive integer, got {rank!r}.")
    for allowed in VLLM_ALLOWED_LORA_RANKS:
        if rank <= allowed:
            return allowed
    raise ValueError(
        f"LoRA rank {rank} exceeds vLLM's maximum supported rank {VLLM_ALLOWED_LORA_RANKS[-1]}."
    )


def _merge_aware_active(raw: Any) -> bool:
    if raw is None or raw is False:
        return False
    if raw is True:
        return True
    low = str(raw).strip().lower()
    return low not in ("", "none", "off", "false")


def unsupported_shared_vllm_model_args(model_args: Any) -> list[str]:
    """Return sorted ``model_args`` keys that zero-copy shared vLLM does not forward identically."""
    if not isinstance(model_args, Mapping) or not model_args:
        return []
    return sorted(str(k) for k in model_args if str(k) not in SHARED_VLLM_SUPPORTED_MODEL_ARGS)


def _extract_lora_mapping(lora: Any, lora_args: Any = None) -> dict[str, Any]:
    """Merge a recipe ``lora`` object/mapping (or PEFT ``LoraConfig``) with ``lora_args``."""
    merged: dict[str, Any] = {}
    if lora is not None:
        if isinstance(lora, Mapping):
            merged.update(lora)
        else:
            for field_name in (
                "r",
                "alpha",
                "lora_alpha",
                "dropout",
                "lora_dropout",
                "targets",
                "target_modules",
                "target_parameters",
                "use_rslora",
                "use_dora",
                "modules_to_save",
                "bias",
                "lora_bias",
                "rank_pattern",
                "alpha_pattern",
                "fan_in_fan_out",
                "peft_type",
                "layer_replication",
                "init_lora_weights",
                "use_alora",
                "use_qalora",
                "use_bdlora",
                "alora_invocation_tokens",
                "arrow_config",
                "bdlora_config",
                "corda_config",
                "eva_config",
                "loftq_config",
                "megatron_config",
                "trainable_token_indices",
                "velora_config",
                "astra_config",
                "lora_ga_config",
                "monteclora_config",
                "kasa_config",
                "lora_variant",
            ):
                sentinel = object()
                val = getattr(lora, field_name, sentinel)
                if val is not sentinel:
                    merged[field_name] = val
    if isinstance(lora_args, Mapping):
        for k, v in lora_args.items():
            merged[str(k)] = v
    if "lora_alpha" not in merged and "alpha" in merged:
        merged["lora_alpha"] = merged["alpha"]
    if "target_modules" not in merged and "targets" in merged:
        merged["target_modules"] = merged["targets"]
    return merged


def _validate_single_lora_dict(cfg: Mapping[str, Any], *, label: str = "lora") -> list[str]:
    """Validate one merged LoRA config mapping against zero-copy shared vLLM rules."""
    reasons: list[str] = []

    raw_peft_type = cfg.get("peft_type")
    if raw_peft_type is not None:
        peft_type_str = str(getattr(raw_peft_type, "value", raw_peft_type)).strip().upper()
        if peft_type_str and peft_type_str != "LORA":
            reasons.append(f"{label}.peft_type ({peft_type_str!r}) is not supported by vLLM LoRA")

    raw_r = cfg.get("r")
    if raw_r is not None:
        if isinstance(raw_r, bool) or not isinstance(raw_r, int):
            reasons.append(f"{label}.r ({raw_r!r}) must be a positive integer")
        elif raw_r <= 0:
            reasons.append(f"{label}.r ({raw_r}) must be positive")
        elif raw_r > VLLM_ALLOWED_LORA_RANKS[-1]:
            reasons.append(
                f"{label}.r ({raw_r}) exceeds vLLM max_lora_rank ({VLLM_ALLOWED_LORA_RANKS[-1]})"
            )

    if bool(cfg.get("use_dora")):
        reasons.append(f"{label}.use_dora is not supported by vLLM LoRA")

    modules_to_save = cfg.get("modules_to_save")
    if modules_to_save:
        reasons.append(f"{label}.modules_to_save is not supported by vLLM LoRA")

    raw_bias = cfg.get("bias")
    if raw_bias is not None and str(raw_bias).strip().lower() not in ("", "none"):
        reasons.append(f"{label}.bias ({raw_bias!r}) is not supported by vLLM LoRA")

    if bool(cfg.get("lora_bias")):
        reasons.append(f"{label}.lora_bias is not supported by vLLM LoRA")

    rank_pattern = cfg.get("rank_pattern")
    if (isinstance(rank_pattern, Mapping) and len(rank_pattern) > 0) or (
        rank_pattern and not isinstance(rank_pattern, Mapping)
    ):
        reasons.append(f"{label}.rank_pattern is not supported by vLLM LoRA")

    alpha_pattern = cfg.get("alpha_pattern")
    if (isinstance(alpha_pattern, Mapping) and len(alpha_pattern) > 0) or (
        alpha_pattern and not isinstance(alpha_pattern, Mapping)
    ):
        reasons.append(f"{label}.alpha_pattern is not supported by vLLM LoRA")

    if bool(cfg.get("fan_in_fan_out")):
        reasons.append(f"{label}.fan_in_fan_out is not supported by vLLM LoRA")

    target_parameters = cfg.get("target_parameters")
    if target_parameters:
        reasons.append(f"{label}.target_parameters is not supported by vLLM LoRA")

    if bool(cfg.get("layer_replication")):
        reasons.append(
            f"{label}.layer_replication mutates HF layer topology and breaks vLLM weight aliasing"
        )

    init_weights = cfg.get("init_lora_weights")
    if init_weights is not None and not isinstance(init_weights, bool):
        init_low = str(init_weights).strip().lower()
        if init_low not in ("gaussian", "kaiming"):
            reasons.append(
                (
                    f"{label}.init_lora_weights ({init_weights!r}) may replace base weights "
                    "and break vLLM weight aliasing"
                )
            )

    for variant_bool_key in (
        "use_alora",
        "use_qalora",
        "use_bdlora",
        "alora_invocation_tokens",
        "trainable_token_indices",
        "loftq_config",
        "lora_variant",
    ):
        val = cfg.get(variant_bool_key)
        if isinstance(val, Mapping):
            if len(val) > 0:
                reasons.append(f"{label}.{variant_bool_key} is not supported by vLLM LoRA")
        elif val:
            reasons.append(f"{label}.{variant_bool_key} is not supported by vLLM LoRA")

    # PEFT *_config fields defaulting to None activate variants whenever non-None (even `{}`).
    for variant_cfg_key in (
        "arrow_config",
        "astra_config",
        "bdlora_config",
        "corda_config",
        "eva_config",
        "kasa_config",
        "lora_ga_config",
        "megatron_config",
        "monteclora_config",
        "velora_config",
    ):
        val = cfg.get(variant_cfg_key)
        if val is not None and val is not False:
            reasons.append(f"{label}.{variant_cfg_key} is not supported by vLLM LoRA")

    return reasons


def _colocated_vllm_lora_blockers_from_cfg(
    cfg: Mapping[str, Any], *, label: str = "lora"
) -> list[str]:
    """Return LoRA options rejected by TRL colocated vLLM in BOTH ``shared`` and ``sleep`` modes."""
    reasons: list[str] = []
    if bool(cfg.get("lora_bias")):
        reasons.append(
            f"{label}.lora_bias is not supported by colocated vLLM (neither shared nor sleep mode)"
        )
    return reasons


def lora_colocated_vllm_ineligible_reasons(
    lora: Any,
    *,
    lora_args: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
) -> list[str]:
    """Return reasons a LoRA configuration cannot use colocated vLLM even in ``sleep`` mode."""
    raw_uni = tuple(uni_mopd_adapters) if uni_mopd_adapters else ()
    has_init = isinstance(init_adapter_path, (str, Path)) and bool(str(init_adapter_path).strip())
    if not raw_uni and not has_init and lora is None:
        return []
    reasons: list[str] = []
    if raw_uni:
        for idx, path in enumerate(raw_uni):
            loaded, _ = _read_local_adapter_config(path)
            if loaded is not None:
                reasons.extend(
                    _colocated_vllm_lora_blockers_from_cfg(
                        loaded, label=f"uni_mopd_init_adapters[{idx}]"
                    )
                )
        return reasons
    if has_init:
        loaded, _ = _read_local_adapter_config(init_adapter_path)
        if loaded is not None:
            reasons.extend(
                _colocated_vllm_lora_blockers_from_cfg(loaded, label="init_adapter_path")
            )
        return reasons
    merged = _extract_lora_mapping(lora, lora_args)
    reasons.extend(_colocated_vllm_lora_blockers_from_cfg(merged, label="lora"))
    return reasons


def _read_local_adapter_config(adapter_path: Any) -> tuple[dict[str, Any] | None, str | None]:
    """Read local ``adapter_config.json`` with pure stdlib JSON, returning ``(cfg, error)``."""
    if adapter_path is None:
        return None, "adapter path is empty"
    text = str(adapter_path).strip()
    if not text:
        return None, "adapter path is empty"
    root = Path(text).expanduser()
    cfg_path = root / "adapter_config.json"
    if not cfg_path.is_file():
        return (
            None,
            (
                f"adapter_config.json could not be inspected locally at {adapter_path!r} "
                "before engine creation"
            ),
        )
    try:
        loaded = json.loads(cfg_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        return None, f"could not parse {cfg_path}: {exc}"
    if not isinstance(loaded, dict):
        return None, f"{cfg_path} must contain a JSON object"
    return loaded, None


def _cat_effective_rank(adapter_cfgs: Sequence[Mapping[str, Any]]) -> int:
    """Compute concatenated LoRA rank matching ``actuator.doors.adapters.compose_adapters``.

    Base ranks sum across all adapters; patterned modules sum each adapter's highest
    suffix-overlapping rank for that module key (so ``q_proj`` and ``self_attn.q_proj``
    combine while unrelated ``q_proj`` and ``v_proj`` do not over-sum).
    """
    base_ranks: list[int] = []
    patterns: list[dict[str, int]] = []
    for cfg in adapter_cfgs:
        raw_r = cfg.get("r")
        if isinstance(raw_r, bool) or not isinstance(raw_r, int) or raw_r <= 0:
            return 0
        base_ranks.append(raw_r)
        rp = cfg.get("rank_pattern")
        parsed_rp: dict[str, int] = {}
        if isinstance(rp, Mapping):
            for pk, pv in rp.items():
                if isinstance(pv, int) and not isinstance(pv, bool) and pv > 0:
                    parsed_rp[str(pk)] = pv
        patterns.append(parsed_rp)

    best = sum(base_ranks)
    all_keys: set[str] = set()
    for rp in patterns:
        all_keys.update(rp)
    for key in sorted(all_keys):
        key_sum = 0
        for base_r, rp in zip(base_ranks, patterns, strict=True):
            # Overrides covering all of `key` (exact or broader suffix) replace `base_r`;
            # narrower overrides only apply to a subset of layers, so remaining layers keep `base_r`.
            covering = [pv for pk, pv in rp.items() if key == pk or key.endswith("." + pk)]
            narrower = [pv for pk, pv in rp.items() if pk.endswith("." + key)]
            effective = max(covering) if covering else base_r
            if narrower:
                effective = max(effective, max(narrower))
            key_sum += effective
        if key_sum > best:
            best = key_sum
    return best


def resolve_effective_shared_lora_config(
    lora: Any,
    *,
    lora_args: Any = None,
    lora_merge_aware: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
    uni_mopd_merge_method: str | None = "svd",
    uni_mopd_target_rank: int | None = None,
) -> tuple[dict[str, Any] | None, list[str]]:
    """Resolve the effective LoRA config for zero-copy shared vLLM and return ``(cfg, reasons)``.

    Evaluates, in order of runtime precedence:
    1. ``uni_mopd_adapters`` (composed student adapter rank and merged metadata from local JSONs).
    2. ``init_adapter_path`` (on-disk ``adapter_config.json`` loaded by ``PeftModel.from_pretrained``).
    3. ``lora`` merged with ``lora_args`` (fresh PEFT adapter attached by the trainer).

    Pure stdlib (zero ``torch`` imports). Returns ``(None, [])`` when no adapter is active.
    """
    reasons: list[str] = []
    raw_uni = tuple(uni_mopd_adapters) if uni_mopd_adapters else ()
    has_init = isinstance(init_adapter_path, (str, Path)) and bool(str(init_adapter_path).strip())

    if not raw_uni and not has_init and lora is None:
        return None, []

    if _merge_aware_active(lora_merge_aware):
        reasons.append(
            (
                f"training.lora_merge_aware ({lora_merge_aware!r}) conflicts with vLLM "
                "adapter injection"
            )
        )

    if raw_uni:
        method = str(uni_mopd_merge_method or "svd").strip().lower()
        if method not in ("cat", "svd"):
            reasons.append(
                f"transform.uni_mopd_merge_method ({method!r}) is unsupported for shared vLLM LoRA"
            )
            return None, reasons
        adapter_cfgs: list[dict[str, Any]] = []
        for idx, path in enumerate(raw_uni):
            loaded, err = _read_local_adapter_config(path)
            if loaded is None:
                reasons.append(f"transform.uni_mopd_init_adapters[{idx}]: {err}")
                continue
            adapter_cfgs.append(loaded)
        if not adapter_cfgs or len(adapter_cfgs) != len(raw_uni):
            return None, reasons

        if method == "cat":
            effective_rank = _cat_effective_rank(adapter_cfgs)
            if effective_rank <= 0:
                reasons.append(
                    "transform.uni_mopd_init_adapters contains an adapter with non-positive rank r"
                )
                return None, reasons
        else:
            if uni_mopd_target_rank is not None:
                effective_rank = int(uni_mopd_target_rank)
            else:
                recipe_r = _cfg_get(lora, "r") if lora is not None else None
                if isinstance(recipe_r, int) and not isinstance(recipe_r, bool) and recipe_r > 0:
                    effective_rank = recipe_r
                else:
                    effective_rank = max(
                        (
                            int(c["r"])
                            for c in adapter_cfgs
                            if isinstance(c.get("r"), int)
                            and not isinstance(c.get("r"), bool)
                            and int(c["r"]) > 0
                        ),
                        default=0,
                    )

        merged_mts: list[str] = []
        for c in adapter_cfgs:
            mts = c.get("modules_to_save")
            if isinstance(mts, str) and mts.strip():
                merged_mts.append(mts.strip())
            elif isinstance(mts, Sequence) and not isinstance(mts, (str, bytes)):
                merged_mts.extend(str(m) for m in mts if str(m).strip())

        composed_cfg: dict[str, Any] = dict(adapter_cfgs[0])
        composed_cfg.update(
            {
                "r": effective_rank,
                "lora_alpha": effective_rank,
                "use_rslora": False,
                "use_dora": False,
                "alpha_pattern": {},
                "rank_pattern": {},
                "modules_to_save": sorted(set(merged_mts)) if merged_mts else None,
            }
        )
        for idx, c in enumerate(adapter_cfgs):
            if bool(c.get("use_dora")):
                reasons.append(
                    (
                        f"transform.uni_mopd_init_adapters[{idx}].use_dora is not supported "
                        "by vLLM LoRA"
                    )
                )
        reasons.extend(_validate_single_lora_dict(composed_cfg, label="uni_mopd composed adapter"))
        return composed_cfg, reasons

    if has_init:
        disk_cfg, err = _read_local_adapter_config(init_adapter_path)
        if disk_cfg is None:
            reasons.append(f"transform.init_adapter_path: {err}")
            return None, reasons
        reasons.extend(
            _validate_single_lora_dict(disk_cfg, label="init_adapter_path adapter_config")
        )
        return disk_cfg, reasons

    merged = _extract_lora_mapping(lora, lora_args)
    reasons.extend(_validate_single_lora_dict(merged, label="lora"))
    return merged, reasons


def lora_shared_vllm_ineligible_reasons(
    lora: Any,
    *,
    lora_args: Any = None,
    lora_merge_aware: Any = None,
    init_adapter_path: Any = None,
    uni_mopd_adapters: Sequence[Any] | None = None,
    uni_mopd_merge_method: str | None = "svd",
    uni_mopd_target_rank: int | None = None,
) -> list[str]:
    """Return reasons a LoRA setup cannot use zero-copy shared-base vLLM, or ``[]`` if eligible."""
    _, reasons = resolve_effective_shared_lora_config(
        lora,
        lora_args=lora_args,
        lora_merge_aware=lora_merge_aware,
        init_adapter_path=init_adapter_path,
        uni_mopd_adapters=uni_mopd_adapters,
        uni_mopd_merge_method=uni_mopd_merge_method,
        uni_mopd_target_rank=uni_mopd_target_rank,
    )
    return reasons


def resolve_vllm_weight_sharing_auto(
    config: Any,
    recipe_or_doc: Any,
    *,
    gpus: int = 1,
) -> Literal["shared", "sleep", "none"]:
    """Resolve ``vllm_weight_sharing: auto`` without importing ``torch``.

    Returns:
    - ``"none"`` when colocated single-GPU vLLM sharing does not apply (non-eligible method,
      ``use_vllm: false``, ``vllm_mode`` in ``server``/``async``, ``engine`` in ``mlx``/``unsloth``,
      external ``transform.harness``, or ``gpus > 1``).
    - ``"shared"`` for eligible 1-GPU full-weight or BF16/FP16 LoRA dense text-only causal LMs
      without quantization or incompatible trainer/LoRA/model_args flags.
    - ``"sleep"`` otherwise (4-bit QLoRA, GGUF, MoE, VLM, hybrid/linear-attention, DoRA,
      ``lora_merge_aware``, ``modules_to_save``, unsupported ``lora_args``/``model_args``/adapter
      patterns, or FP32).
    """
    if gpus > 1:
        return "none"

    training = _cfg_get(recipe_or_doc, "trainer_settings") or _cfg_get(recipe_or_doc, "training")
    transform = _cfg_get(recipe_or_doc, "transform")
    trainer_args = _cfg_get(recipe_or_doc, "trainer_args")
    trainer_args_map = trainer_args if isinstance(trainer_args, Mapping) else {}

    kind_raw = _cfg_get(transform, "kind")
    kind = str(kind_raw).strip().lower() if kind_raw is not None else "grpo"
    distill_on_policy = bool(_cfg_get(training, "distill_on_policy", False))
    has_harness = bool(str(_cfg_get(transform, "harness") or "").strip())

    use_vllm = _cfg_get(training, "use_vllm")
    vllm_mode = _cfg_get(training, "vllm_mode")
    engine = _cfg_get(training, "engine")

    from actuator.adapters.trl.vllm_placement import is_non_colocated_vllm

    if use_vllm is False:
        return "none"
    if is_non_colocated_vllm(vllm_mode, use_vllm=True):
        return "none"
    if engine in ("mlx", "unsloth"):
        return "none"
    if has_harness:
        return "none"
    if kind not in ("grpo", "distill", "sdpo"):
        return "none"
    if kind == "distill" and not distill_on_policy:
        return "none"

    lora = _cfg_get(recipe_or_doc, "lora")
    lora_args = _cfg_get(recipe_or_doc, "lora_args")
    model_args = _cfg_get(recipe_or_doc, "model_args")
    init_adapter_path = _cfg_get(transform, "init_adapter_path")
    uni_mopd_raw = _cfg_get(transform, "uni_mopd_init_adapters")
    uni_mopd_adapters = (
        tuple(uni_mopd_raw)
        if isinstance(uni_mopd_raw, Sequence) and not isinstance(uni_mopd_raw, (str, bytes))
        else ((uni_mopd_raw,) if isinstance(uni_mopd_raw, str) and uni_mopd_raw.strip() else ())
    )
    uni_mopd_merge_method = _cfg_get(transform, "uni_mopd_merge_method", "svd")
    uni_mopd_target_rank = _cfg_get(transform, "uni_mopd_target_rank")

    quantization = _cfg_get(recipe_or_doc, "quantization")
    model = _cfg_get(recipe_or_doc, "model")
    gguf_file = _cfg_get(recipe_or_doc, "gguf_file")
    gguf_packed = _cfg_get(training, "gguf_packed")
    experts_in_4bit = _cfg_get(training, "experts_in_4bit")
    dtype_raw = _cfg_get(training, "dtype")
    dtype = str(dtype_raw).strip().lower() if isinstance(dtype_raw, str) else None
    optim = _cfg_get(training, "optim")
    lora_merge_aware = _cfg_get(training, "lora_merge_aware")

    if unsupported_shared_vllm_model_args(model_args):
        return "none"
    if (
        lora is not None or init_adapter_path or uni_mopd_adapters
    ) and lora_colocated_vllm_ineligible_reasons(
        lora,
        lora_args=lora_args,
        init_adapter_path=init_adapter_path,
        uni_mopd_adapters=uni_mopd_adapters,
    ):
        return "none"
    if quantization is not None:
        return "sleep"
    if gguf_packed is True or (gguf_packed is not False and _looks_like_gguf(model, gguf_file)):
        return "sleep"
    if experts_in_4bit is True:
        return "sleep"
    if (
        lora is not None or init_adapter_path or uni_mopd_adapters
    ) and lora_shared_vllm_ineligible_reasons(
        lora,
        lora_args=lora_args,
        lora_merge_aware=lora_merge_aware,
        init_adapter_path=init_adapter_path,
        uni_mopd_adapters=uni_mopd_adapters,
        uni_mopd_merge_method=uni_mopd_merge_method,
        uni_mopd_target_rank=uni_mopd_target_rank,
    ):
        return "sleep"
    if trainer_args_map.get("cast_lm_head_to_fp32") is True:
        return "sleep"
    if trainer_args_map.get("vllm_enable_sleep_mode") is True:
        return "sleep"

    engram_offload = _cfg_get(training, "engram_offload")
    engram_active = (
        engram_offload is not None
        and engram_offload is not False
        and str(engram_offload).strip().lower() not in ("", "none", "off")
    ) or _cfg_get(training, "ple_cpu_offload") is True
    chat_template = _cfg_get(training, "chat_template")
    chat_template_active = isinstance(chat_template, str) and bool(chat_template.strip())
    qat_scheme = _cfg_get(training, "qat_scheme")
    fp8_training = _cfg_get(training, "fp8_training")
    if engram_active or chat_template_active or bool(qat_scheme) or bool(fp8_training):
        return "sleep"

    # Zero-copy sharing requires 16-bit weights. LoRA defaults to 16-bit when dtype is unset;
    # stock full-weight with unset dtype loads FP32 and falls back to sleep.
    custom_opt = get_custom_optimizer(optim if isinstance(optim, str) else None)
    if dtype == "float32":
        return "sleep"
    if lora is None and dtype is None and custom_opt is None:
        return "sleep"

    if not _config_is_dense_text_causal_lm(config):
        return "sleep"

    return "shared"
