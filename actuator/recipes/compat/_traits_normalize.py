"""Coercion, hardware normalization, model-trait normalization, and pure predicate helpers."""

from __future__ import annotations

import math
import platform
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass
from typing import Any

from pydantic import TypeAdapter, ValidationError

from actuator.recipes.contracts import _GGUF_K_QUANT_RE, _HYBRID_MODEL_TYPE_TOKENS
from actuator.recipes.hardware import Machine, detect

_BOOL_ADAPTER: TypeAdapter[bool] = TypeAdapter(bool)
_EXPERT_COUNT_KEYS = ("num_local_experts", "n_routed_experts", "num_experts", "moe_num_experts")
_PROVIDER_PREFIXES = (
    "openai/",
    "anthropic/",
    "google/",
    "openrouter/",
    "together/",
    "fireworks/",
    "vllm/",
    "ollama/",
    "huggingface/",
    "hf/",
)
_PREQUANTIZED_MODEL_MARKERS = (
    "-bnb-4bit",
    "-bnb-8bit",
    "-4bit",
    "-8bit",
    "-nf4",
    "-fp4",
    "-awq",
    "-gptq",
    "-exl2",
    "-mlx-4bit",
    "-mlx-8bit",
)
_NON_ABSORBABLE_NORM_TYPES = frozenset(
    {"layernorm", "layernorm_bias", "post_norm", "non_absorbable"}
)
_SUB3BIT_PREFIXES = ("iq1_", "iq2_", "tq1_", "tq2_", "q1_", "q2_")
_SM_RE = re.compile(r"^(?:sm_?|cc_?)?(\d{1,2})\.?(\d)$", re.IGNORECASE)
_SM_COMPACT_RE = re.compile(r"^(?:sm_?)?(\d{2,3})$", re.IGNORECASE)


def _schema_bool(value: Any) -> bool:
    """Coerce raw recipe/option values with Pydantic ``bool`` semantics."""
    if value is None:
        return False
    try:
        return bool(_BOOL_ADAPTER.validate_python(value))
    except ValidationError:
        return False


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return {}
    for meth in ("model_dump", "to_dict"):
        fn = getattr(value, meth, None)
        if callable(fn):
            dumped = fn()
            if isinstance(dumped, Mapping):
                return dict(dumped)
    return (
        {k: v for k, v in vars(value).items() if not k.startswith("_")}
        if hasattr(value, "__dict__")
        else {}
    )


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    return (
        default
        if obj is None
        else (obj.get(key, default) if isinstance(obj, Mapping) else getattr(obj, key, default))
    )


def _first_present(sources: Sequence[Mapping[str, Any]], keys: Sequence[str]) -> tuple[bool, Any]:
    for src in sources:
        for key in keys:
            if key in src and src[key] is not None:
                return True, src[key]
    return False, None


def _first_present_including_false(
    sources: Sequence[Mapping[str, Any]], keys: Sequence[str]
) -> tuple[bool, Any]:
    for src in sources:
        for key in keys:
            if key in src:
                return True, src[key]
    return False, None


def _as_float(value: Any) -> float | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (int, float)):
        out = float(value)
    elif isinstance(value, str) and value.strip():
        try:
            out = float(value.strip())
        except ValueError:
            return None
    else:
        return None
    return out if math.isfinite(out) else None


def _as_int(value: Any) -> int | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str) and value.strip():
        try:
            return int(value.strip())
        except ValueError:
            return None
    return None


def _decimal(value: float) -> str:
    return f"{value:.10f}".rstrip("0").rstrip(".") or "0"


@dataclass(frozen=True)
class _HardwareInfo:
    kind: str | None = None
    gpu_count: int | None = None
    compute_capability: tuple[int, int] | None = None
    has_fp8: bool | None = None
    has_nvfp4: bool | None = None
    has_mxfp4: bool | None = None

    @property
    def label(self) -> str:
        if self.kind == "cuda":
            parts = ["cuda"]
            if self.gpu_count is not None:
                parts.append(f"{self.gpu_count}gpu")
            if self.compute_capability is not None:
                parts.append(f"cc{self.compute_capability[0]}.{self.compute_capability[1]}")
            return ":".join(parts)
        return self.kind or "unknown"


@dataclass(frozen=True)
class _ModelTraits:
    is_vlm: bool = False
    is_thinking: bool = False
    is_moe: bool | None = None
    rotation_absorbable: bool | None = None
    is_quantized: bool = False
    quant_detail: str = ""
    base_pass_rate: float | None = None
    model_type: str | None = None


def _parse_compute_capability(value: Any) -> tuple[int, int] | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        maj = _as_int(value[0])
        mn = _as_int(value[1])
        return (maj, mn) if maj is not None and mn is not None and maj >= 0 and mn >= 0 else None
    if isinstance(value, int):
        return (value // 10, value % 10) if value >= 10 else (value, 0)
    if isinstance(value, float) and math.isfinite(value):
        maj_s, _, min_s = f"{value:.1f}".partition(".")
        return (int(maj_s), int(min_s))
    if isinstance(value, str):
        text = value.strip()
        m = _SM_RE.fullmatch(text)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        m2 = _SM_COMPACT_RE.fullmatch(text)
        if m2:
            return (int(m2.group(1)) // 10, int(m2.group(1)) % 10)
    return None


def _normalize_hardware(hardware: Any) -> _HardwareInfo | None:
    if hardware is None:
        return None
    raw_kind = _get_attr_or_key(hardware, "kind") or _get_attr_or_key(hardware, "device")
    kind = str(raw_kind).strip().lower() if raw_kind is not None else None
    kind = "cuda" if kind == "gpu" else kind
    if kind is None:
        plat = _get_attr_or_key(hardware, "platform")
        if (isinstance(plat, str)) and (plat.lower().startswith("darwin")):
            kind = "mps"
    gpu_count = next(
        (
            v
            for k in ("gpu_count", "num_gpus", "gpus")
            if (v := _as_int(_get_attr_or_key(hardware, k))) is not None
        ),
        None,
    )
    if gpu_count is None:
        for seq_k in ("gpu_ids", "card_memory_gib", "gpu_memory_gib"):
            seq = _get_attr_or_key(hardware, seq_k)
            if (
                isinstance(seq, Sequence)
                and not isinstance(seq, (str, bytes))
                and seq
                and (seq_k != "gpu_memory_gib" or kind == "cuda")
            ):
                gpu_count = len(seq)
                break
        if gpu_count is None and kind in ("cpu", "mps", "cuda"):
            gpu_count = 0
    cc = next(
        (
            p
            for k in ("compute_capability", "sm", "arch")
            if (p := _parse_compute_capability(_get_attr_or_key(hardware, k))) is not None
        ),
        None,
    )
    if cc is None:
        ccs = _get_attr_or_key(hardware, "compute_capabilities") or _get_attr_or_key(
            hardware, "compute_caps"
        )
        if (
            isinstance(
                (ccs),
                Sequence,
            )
        ) and (not isinstance(ccs, (str, bytes))):
            parsed = [p for item in ccs if (p := _parse_compute_capability(item)) is not None]
            cc = min(parsed) if parsed else None
    return _HardwareInfo(
        kind=kind,
        gpu_count=gpu_count,
        compute_capability=cc,
        has_fp8=v if isinstance((v := _get_attr_or_key(hardware, "has_fp8")), bool) else None,
        has_nvfp4=v if isinstance((v := _get_attr_or_key(hardware, "has_nvfp4")), bool) else None,
        has_mxfp4=v if isinstance((v := _get_attr_or_key(hardware, "has_mxfp4")), bool) else None,
    )


def _model_looks_quantized(model: str | None) -> str:
    if not model:
        return ""
    low = model.strip().lower()
    if low.endswith(".gguf"):
        return "gguf"
    return next((m.lstrip("-") for m in _PREQUANTIZED_MODEL_MARKERS if m in low), "")


def _model_looks_thinking(model: str | None) -> bool:
    return bool(
        model
        and any(
            tok in model.strip().lower()
            for tok in (
                "-thinking",
                "_thinking",
                "thinking-",
                "deepseek-r1",
                "/qwq",
                "-qwq",
                "qwq-",
            )
        )
    )


def _normalize_model_traits(
    model_traits: Any, model_name: str | None, *, enable_thinking: bool | None = None
) -> _ModelTraits:
    data = _as_mapping(model_traits) if model_traits is not None else {}
    modalities = data.get("modalities")
    has_vis_mod = (
        isinstance(modalities, Sequence)
        and not isinstance(modalities, (str, bytes))
        and any(str(m).strip().lower() in ("vision", "image", "multimodal") for m in modalities)
    )
    is_vlm = bool(
        any(
            data.get(k)
            for k in ("is_vlm", "has_vision", "has_vision_tower", "has_processor", "vision_config")
        )
        or has_vis_mod
    )
    explicit_think = next(
        (
            data[k]
            for k in ("is_thinking", "thinking", "reasoning", "is_reasoning", "supports_thinking")
            if isinstance(data.get(k), bool)
        ),
        None,
    )
    is_thinking = (
        explicit_think
        if explicit_think is not None
        else (enable_thinking if enable_thinking is not None else _model_looks_thinking(model_name))
    )
    rot_abs = next(
        (
            data[k]
            for k in (
                "rotation_absorbable",
                "absorbable_rotation",
                "supports_rotation",
                "absorbable_rmsnorm",
            )
            if isinstance(data.get(k), bool)
        ),
        None,
    )
    if rot_abs is None and (
        str(data.get("norm_type") or "").strip().lower() in _NON_ABSORBABLE_NORM_TYPES
        or any(data.get(k) is True for k in ("has_norm_bias", "parallel_residual", "has_post_norm"))
    ):
        rot_abs = False
    is_quant = False
    q_detail = ""
    if data.get("is_quantized") is True or data.get("pre_quantized") is True:
        is_quant = True
        q_detail = str(data.get("quant_method") or data.get("quantization") or "pre-quantized")
    elif data.get("quantization_config"):
        qcfg = _as_mapping(data.get("quantization_config"))
        is_quant = True
        q_detail = str(qcfg.get("quant_method") or qcfg.get("bits") or "quantization_config")
    elif data.get("quant_method"):
        is_quant = True
        q_detail = str(data.get("quant_method"))
    else:
        bits = _as_float(data.get("bits"))
        if bits is not None and bits <= 8.0:
            is_quant = True
            q_detail = f"{bits:g}-bit"
        else:
            inferred = _model_looks_quantized(model_name)
            if inferred:
                is_quant = True
                q_detail = inferred
    is_moe: bool | None = data["is_moe"] if isinstance(data.get("is_moe"), bool) else None
    if is_moe is None:
        for exp_k in _EXPERT_COUNT_KEYS:
            if isinstance(data.get(exp_k), int) and not isinstance(data.get(exp_k), bool):
                is_moe = data[exp_k] > 1
                break
    raw_mt = data.get("model_type") or data.get("arch")
    return _ModelTraits(
        is_vlm=is_vlm,
        is_thinking=is_thinking,
        is_moe=is_moe,
        rotation_absorbable=rot_abs,
        is_quantized=is_quant,
        quant_detail=q_detail,
        base_pass_rate=_as_float(
            data.get("base_pass_rate")
            if data.get("base_pass_rate") is not None
            else data.get("qualify_pass_rate")
        ),
        model_type=str(raw_mt).strip().lower()
        if isinstance(raw_mt, str) and raw_mt.strip()
        else None,
    )


def _model_family(spec: str) -> tuple[str, str]:
    """Return ``(normalized_model_name, model_family)`` for cross-family judge checks."""
    text = spec.strip().lower()
    for prefix in ("judge:group:", "judge:"):
        text = text.removeprefix(prefix)
    text = text.split("?", 1)[0].strip() if "?" in text else text
    text = text.rpartition("@")[0] if "@" in text else text
    for provider in _PROVIDER_PREFIXES:
        if text.startswith(provider):
            text = text[len(provider) :]
            break
    base = text.removeprefix("ollama:").rsplit("/", 1)[-1].strip()
    if not base:
        return text, text
    family_rules = (
        (("gpt-", "gpt4", "gpt5", "chatgpt", "o1", "o3", "o4"), "openai"),
        (("claude",), "claude"),
        (("gemini",), "gemini"),
        (("gemma",), "gemma"),
        (("qwen", "qwq"), "qwen"),
        (("llama",), "llama"),
        (("mistral", "mixtral", "codestral", "devstral", "ministral", "pixtral"), "mistral"),
        (("deepseek",), "deepseek"),
        (("phi-", "phi3", "phi4"), "phi"),
        (("command", "c4ai-command"), "command"),
        (("grok",), "grok"),
        (("nova",), "nova"),
        (("kimi", "moonshot"), "kimi"),
        (("glm", "chatglm"), "glm"),
        (("yi-", "yi1", "yi2"), "yi"),
        (("olmo",), "olmo"),
        (("minimax",), "minimax"),
    )
    for prefixes, family in family_rules:
        if any(base.startswith(p) for p in prefixes):
            return base, family
    stem = re.match(r"^[a-z]+", base)
    return base, (stem.group(0) if stem else base)


def _is_hybrid_traits(traits: Mapping[str, Any]) -> bool:
    if not traits:
        return False
    if traits.get("is_hybrid") is True or traits.get("non_interval_hybrid") is True:
        return True
    mt = str(traits.get("model_type") or "").strip().lower()
    if mt and (
        mt in _HYBRID_MODEL_TYPE_TOKENS or any(tok in mt for tok in _HYBRID_MODEL_TYPE_TOKENS)
    ):
        return True
    lts = traits.get("layer_types")
    if isinstance(lts, Sequence) and not isinstance(lts, (str, bytes)):
        return any(
            any(
                t in str(lt).strip().lower()
                for t in ("linear", "mamba", "ssm", "conv", "gdn", "delta", "recurrent", "rwkv")
            )
            for lt in lts
        )
    return False


def _is_vlm(traits: Mapping[str, Any]) -> bool:
    return bool(
        any(
            traits.get(k)
            for k in (
                "is_vlm",
                "has_vision_processor",
                "has_processor",
                "vision",
                "has_vision_tower",
            )
        )
    )


def _arch_of(traits: Mapping[str, Any]) -> str | None:
    return next(
        (
            val.strip().lower()
            for k in ("arch", "architecture", "gguf_arch", "model_type")
            if isinstance((val := traits.get(k)), str) and val.strip()
        ),
        None,
    )


def _compute_capability(
    model_traits: Mapping[str, Any] | None, context: Mapping[str, Any] | None
) -> tuple[int, int] | None:
    for src in (context, model_traits):
        if isinstance(src, Mapping):
            parsed = _parse_compute_capability(src.get("compute_capability"))
            if parsed is not None:
                return parsed
    return None


def _normalize_host(host_kind: Any) -> str | None:
    if host_kind is None:
        return None
    if hasattr(host_kind, "kind"):
        host_kind = host_kind.kind
    return str(host_kind).strip().lower().replace("-", "_") or None


def _resolve_host(
    machine: Machine | None, host_os: str | None, host_arch: str | None
) -> tuple[Machine, str, str]:
    resolved = machine if machine is not None else detect()
    os_name = (host_os or platform.system()).lower()
    arch_name = (host_arch or platform.machine()).lower()
    if resolved.kind == "mps" and host_os is None and host_arch is None:
        os_name = "darwin"
        arch_name = "arm64"
    return resolved, os_name, arch_name


def _norm_artifact_kind(kind: Any) -> str:
    return str(kind or "").strip().lower().replace("_", "-")


def _normalize_kv(value: Any) -> str | None:
    return (str(value).strip().lower() or None) if value is not None else None


def _normalize_quant_list(raw: Any) -> tuple[str, ...]:
    if raw is None:
        return ()
    if isinstance(raw, str):
        return tuple(p.strip().lower() for p in raw.split(",") if p.strip())
    if isinstance(raw, Sequence) and not isinstance(raw, (bytes, bytearray)):
        return tuple(str(p).strip().lower() for p in raw if str(p).strip())
    return ()


def _is_sub3bit_quant(name: str) -> bool:
    return name.strip().lower().startswith(_SUB3BIT_PREFIXES)


def _is_power_of_two(value: int) -> bool:
    return value > 0 and (value & (value - 1)) == 0


def _gguf_uses_k_quants(quant_spec: Any, target_vram: Any, max_kld: Any) -> bool:
    return (
        True
        if (target_vram is not None or max_kld is not None or quant_spec is None)
        else any(_GGUF_K_QUANT_RE.match(item) for item in _normalize_quant_list(quant_spec))
    )
