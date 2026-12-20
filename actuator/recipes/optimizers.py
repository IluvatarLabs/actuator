"""Registry of custom optimizer specifications and single-GPU vLLM sharing resolution.

Pure stdlib (zero ``torch`` imports) so schema validation, compatibility checks,
memory estimation, hardware refusals, and CLI pre-flight can all inspect custom
optimizer contracts before any model weights or PyTorch runtime load.
"""

from __future__ import annotations

from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any, Literal

__all__ = [
    "CUSTOM_OPTIMIZERS",
    "CustomOptimizerSpec",
    "custom_optimizer_names",
    "get_custom_optimizer",
    "is_actgra_optimizer",
    "is_custom_optimizer",
    "resolve_vllm_weight_sharing_auto",
]


@dataclass(frozen=True)
class CustomOptimizerSpec:
    """Declarative capability and compatibility contract for a custom optimizer."""

    name: str
    requires_bf16_weights: bool
    uses_linear_hooks: bool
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
    return {k: v for k, v in vars(config).items() if not k.startswith("_")} if hasattr(config, "__dict__") else {}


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
            if any(tok in low for tok in ("vision", "vlfor", "multimodal", "conditionalgeneration")):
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
        if _positive_int(source.get("linear_conv_kernel_dim")) > 0 or _positive_int(source.get("state_size")) > 0:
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
    - ``"shared"`` for eligible 1-GPU full-weight BF16/FP16 dense text-only causal LMs without
      quantization or incompatible trainer flags.
    - ``"sleep"`` otherwise (LoRA, 4-bit, GGUF, MoE, VLM, hybrid/linear-attention, or FP32).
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
    quantization = _cfg_get(recipe_or_doc, "quantization")
    model = _cfg_get(recipe_or_doc, "model")
    gguf_file = _cfg_get(recipe_or_doc, "gguf_file")
    gguf_packed = _cfg_get(training, "gguf_packed")
    experts_in_4bit = _cfg_get(training, "experts_in_4bit")
    dtype_raw = _cfg_get(training, "dtype")
    dtype = str(dtype_raw).strip().lower() if isinstance(dtype_raw, str) else None
    optim = _cfg_get(training, "optim")

    if lora is not None:
        return "sleep"
    if quantization is not None:
        return "sleep"
    if gguf_packed is True or (gguf_packed is not False and _looks_like_gguf(model, gguf_file)):
        return "sleep"
    if experts_in_4bit is True:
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

    # Full-weight zero-copy requires BF16/FP16 weights; stock full-weight with unset dtype loads FP32.
    custom_opt = get_custom_optimizer(optim if isinstance(optim, str) else None)
    if dtype == "float32":
        return "sleep"
    if dtype is None and custom_opt is None:
        return "sleep"

    if not _config_is_dense_text_causal_lm(config):
        return "sleep"

    return "shared"
