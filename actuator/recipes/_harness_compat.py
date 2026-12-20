"""Unified pure-Python block compatibility, canonical ordering, and ACL validator.

Pure checker with zero ``torch`` or heavy ML imports: inspects single-stage
``ApplianceRecipe`` objects, multi-step ``PipelineRecipe`` objects, or raw
parsed recipe mappings without mutating inputs, and emits typed
:class:`~actuator.recipes.stages.CompatFinding` records inside a
:class:`~actuator.recipes.stages.CompatReport`.

Invoked pre-load by ``actuator validate``, ``--dry-run``, adapter composition
(``actuator/doors/adapters.py`` and ``actuator merge``), harness refinement
surface guards, and Studio plan preview. Reads no files unless asked to
(``check_task_sets=True`` reads Harbor ``task.toml`` files, locally or from the Hub).
"""

from __future__ import annotations

import math
import os
import re
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any, Literal

from actuator.recipes.stages import (
    ALLOWED_STEP_CONFIG_KEYS,
    CANONICAL_STAGE_INDEX,
    UNSHIPPED_BLOCK_KINDS,
    CompatFinding,
    CompatLevel,
    CompatReport,
    PipelineRecipe,
    StageArtifactRef,
    canonical_stage_number,
    intersect_acl_scopes,
    is_local_mlx_harness_step,
    validate_acl_scope,
    validate_step_config,
)

__all__ = [
    "CompatFinding",
    "CompatLevel",
    "CompatReport",
    "check_adapter_composition",
    "check_compatibility",
    "check_harness_surface",
]

# ---------------------------------------------------------------------------
# Block classifications
# ---------------------------------------------------------------------------

_OFFLINE_TRANSFORMS: frozenset[str] = frozenset({"sft", "dpo", "kto", "orpo"})
_ON_POLICY_RL_KINDS: frozenset[str] = frozenset({"grpo", "sdpo", "harness_adapter"})
_ON_POLICY_DISTILL_KINDS: frozenset[str] = frozenset({"self_distill", "sdft", "sdpo", "mopd"})
_SURGERY_KINDS: frozenset[str] = frozenset({"abliterate", "steer"})
_COMPOSITION_KINDS: frozenset[str] = frozenset({"lora_soup", "super_adapter"})
_SOFT_PROMPT_COMPOSITION_KINDS: frozenset[str] = frozenset({"soft_prompt_compose"})
_UNSUPPORTED_CARTRIDGE_TARGETS: frozenset[str] = frozenset(
    {"gguf", "lora-gguf", "ollama", "mlx", "vllm", "torchao", "merged", "adapter"}
)
_VERIFICATION_KINDS: frozenset[str] = frozenset(
    {
        "eval_heldout",
        "eval_harness",
        "eval_swarm",
        "eval_safety",
        "eval_epistemic",
        "eval_quantized",
        "diff",
    }
)
_VERIFIER_PREP_KINDS: frozenset[str] = frozenset({"verifier_hygiene", "qualify"})
_HARNESS_OPT_KINDS: frozenset[str] = frozenset(
    {"harness_refine", "coopt", "skillopt_sleep", "joint_evo2", "guard_checklist"}
)
_WARM_START_KINDS: frozenset[str] = frozenset(
    {"sft", "trace_sft", "trace_repair", "distill", "sdft"}
)
_TRAINING_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "grpo",
        "reward",
        "distill",
        "qat",
        "circuit_breaker",
        "harness_adapter",
        "coopt",
        "trace_sft",
        "trace_repair",
        "joint_evo2",
        "sdft",
        "sdpo",
        "mopd",
    }
)
_ALWAYS_WEIGHT_MODIFYING_KINDS: frozenset[str] = frozenset(
    {
        "sft",
        "dpo",
        "kto",
        "orpo",
        "grpo",
        "reward",
        "distill",
        "qat",
        "circuit_breaker",
        "harness_adapter",
        "trace_sft",
        "trace_repair",
        "joint_evo2",
        "sdft",
        "sdpo",
        "mopd",
        "abliterate",
        "steer",
        "heal",
        "lora_soup",
        "super_adapter",
        "merge_base",
        "mergekit",
        "rotate",
        "prune_moe",
        "quantize",
    }
)
_PTQ_EXPORT_FORMATS: frozenset[str] = frozenset({"gguf", "vllm", "torchao", "mlx"})
_MANAGED_VERIFIABLE_PREFIXES: tuple[str, ...] = ("harbor:", "vf:", "env:")
_REWARD_VERIFIABLE_PREFIXES: tuple[str, ...] = (
    "verifier:",
    "trl:",
    "env:",
    "harbor:",
    "vf:",
    "rm:",
    "judge:",
)
_PROVIDER_PREFIXES: tuple[str, ...] = (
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
_PREQUANTIZED_MODEL_MARKERS: tuple[str, ...] = (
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
_NON_ABSORBABLE_NORM_TYPES: frozenset[str] = frozenset(
    {"layernorm", "layernorm_bias", "post_norm", "non_absorbable"}
)
_TWO_WAY_SPLIT_MODES: frozenset[str] = frozenset(
    {"two_way", "2way", "2-way", "train_heldout", "train_val"}
)
_NONDETERMINISTIC_ROUTING_MODES: frozenset[str] = frozenset(
    {"random", "per_rollout", "per_rollout_random", "nondeterministic", "uniform_random"}
)

_SM_RE = re.compile(r"^(?:sm_?|cc_?)?(\d{1,2})\.?(\d)$", re.IGNORECASE)
_SM_COMPACT_RE = re.compile(r"^(?:sm_?)?(\d{2,3})$", re.IGNORECASE)


# ---------------------------------------------------------------------------
# Internal read-only normalized views
# ---------------------------------------------------------------------------


@dataclass(frozen=True)
class _HardwareInfo:
    kind: str | None = None  # "cuda" | "mps" | "cpu"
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
    rotation_absorbable: bool | None = None
    is_quantized: bool = False
    quant_detail: str = ""
    base_pass_rate: float | None = None


@dataclass(frozen=True)
class _StepView:
    step_id: str
    kind: str
    enabled: bool = True
    inputs: dict[str, Any] = field(default_factory=dict)
    config: dict[str, Any] = field(default_factory=dict)
    recipe_body: dict[str, Any] = field(default_factory=dict)
    acl_scope: str | None = None
    allow_degraded: bool = False


@dataclass(frozen=True)
class _PipelineView:
    is_multi_step: bool
    model: str | None
    harness: str | None
    acl_scope: str | None
    steps: tuple[_StepView, ...]
    root_doc: dict[str, Any]


# ---------------------------------------------------------------------------
# Generic parsing helpers (zero mutation)
# ---------------------------------------------------------------------------


def _as_mapping(value: Any) -> dict[str, Any]:
    if isinstance(value, Mapping):
        return dict(value)
    if value is None:
        return {}
    dump = getattr(value, "model_dump", None)
    if callable(dump):
        dumped = dump()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    to_dict = getattr(value, "to_dict", None)
    if callable(to_dict):
        dumped = to_dict()
        if isinstance(dumped, Mapping):
            return dict(dumped)
    if hasattr(value, "__dict__"):
        return {k: v for k, v in vars(value).items() if not k.startswith("_")}
    return {}


def _get_attr_or_key(obj: Any, key: str, default: Any = None) -> Any:
    if isinstance(obj, Mapping):
        return obj.get(key, default)
    return getattr(obj, key, default)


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
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, (int, float)):
        f = float(value)
        return f if math.isfinite(f) else None
    if isinstance(value, str):
        try:
            f = float(value.strip())
            return f if math.isfinite(f) else None
        except ValueError:
            return None
    return None


def _as_int(value: Any) -> int | None:
    if isinstance(value, bool) or value is None:
        return None
    if isinstance(value, int):
        return value
    if isinstance(value, float) and math.isfinite(value) and value.is_integer():
        return int(value)
    if isinstance(value, str):
        text = value.strip()
        if text.isdigit():
            return int(text)
    return None


def _parse_compute_capability(value: Any) -> tuple[int, int] | None:
    if value is None or isinstance(value, bool):
        return None
    if isinstance(value, (tuple, list)) and len(value) == 2:
        major = _as_int(value[0])
        minor = _as_int(value[1])
        if major is not None and minor is not None and major >= 0 and minor >= 0:
            return (major, minor)
        return None
    if isinstance(value, int):
        if value >= 10:
            return (value // 10, value % 10)
        return (value, 0)
    if isinstance(value, float) and math.isfinite(value):
        text = f"{value:.1f}"
        major_s, _, minor_s = text.partition(".")
        return (int(major_s), int(minor_s))
    if isinstance(value, str):
        text = value.strip()
        m = _SM_RE.fullmatch(text)
        if m:
            return (int(m.group(1)), int(m.group(2)))
        m2 = _SM_COMPACT_RE.fullmatch(text)
        if m2:
            num = int(m2.group(1))
            return (num // 10, num % 10)
    return None


def _normalize_hardware(hardware: Any) -> _HardwareInfo | None:
    if hardware is None:
        return None
    raw_kind = _get_attr_or_key(hardware, "kind") or _get_attr_or_key(hardware, "device")
    kind = str(raw_kind).strip().lower() if raw_kind is not None else None
    if kind == "gpu":
        kind = "cuda"
    if kind is None:
        plat = _get_attr_or_key(hardware, "platform")
        if isinstance(plat, str) and plat.lower().startswith("darwin"):
            kind = "mps"

    gpu_count = _as_int(
        _get_attr_or_key(hardware, "gpu_count")
        if _get_attr_or_key(hardware, "gpu_count") is not None
        else _get_attr_or_key(hardware, "num_gpus")
    )
    if gpu_count is None:
        gpu_count = _as_int(_get_attr_or_key(hardware, "gpus"))
    if gpu_count is None:
        gpu_ids = _get_attr_or_key(hardware, "gpu_ids")
        card_mem = _get_attr_or_key(hardware, "card_memory_gib")
        gpu_mem = _get_attr_or_key(hardware, "gpu_memory_gib")
        if isinstance(gpu_ids, Sequence) and not isinstance(gpu_ids, (str, bytes)) and gpu_ids:
            gpu_count = len(gpu_ids)
        elif isinstance(card_mem, Sequence) and not isinstance(card_mem, (str, bytes)) and card_mem:
            gpu_count = len(card_mem)
        elif (
            kind == "cuda"
            and isinstance(gpu_mem, Sequence)
            and not isinstance(gpu_mem, (str, bytes))
            and gpu_mem
        ):
            gpu_count = len(gpu_mem)
        elif kind in ("cpu", "mps", "cuda"):
            gpu_count = 0

    cc = _parse_compute_capability(
        _get_attr_or_key(hardware, "compute_capability")
        if _get_attr_or_key(hardware, "compute_capability") is not None
        else _get_attr_or_key(hardware, "sm")
    )
    if cc is None:
        cc = _parse_compute_capability(_get_attr_or_key(hardware, "arch"))
    if cc is None:
        ccs = _get_attr_or_key(hardware, "compute_capabilities")
        if isinstance(ccs, Sequence) and not isinstance(ccs, (str, bytes)):
            parsed = [p for item in ccs if (p := _parse_compute_capability(item)) is not None]
            if parsed:
                cc = min(parsed)

    has_fp8 = _get_attr_or_key(hardware, "has_fp8")
    has_nvfp4 = _get_attr_or_key(hardware, "has_nvfp4")
    has_mxfp4 = _get_attr_or_key(hardware, "has_mxfp4")
    return _HardwareInfo(
        kind=kind,
        gpu_count=gpu_count,
        compute_capability=cc,
        has_fp8=has_fp8 if isinstance(has_fp8, bool) else None,
        has_nvfp4=has_nvfp4 if isinstance(has_nvfp4, bool) else None,
        has_mxfp4=has_mxfp4 if isinstance(has_mxfp4, bool) else None,
    )


def _model_looks_quantized(model: str | None) -> str:
    if not model:
        return ""
    low = model.strip().lower()
    if low.endswith(".gguf"):
        return "gguf"
    for marker in _PREQUANTIZED_MODEL_MARKERS:
        if marker in low:
            return marker.lstrip("-")
    return ""


def _model_looks_thinking(model: str | None) -> bool:
    if not model:
        return False
    low = model.strip().lower()
    return any(
        tok in low
        for tok in ("-thinking", "_thinking", "thinking-", "deepseek-r1", "/qwq", "-qwq", "qwq-")
    )


def _normalize_model_traits(
    model_traits: Any,
    model_name: str | None,
    *,
    enable_thinking: bool | None = None,
) -> _ModelTraits:
    data = _as_mapping(model_traits) if model_traits is not None else {}

    modalities = data.get("modalities")
    has_vision_modality = (
        isinstance(modalities, Sequence)
        and not isinstance(modalities, (str, bytes))
        and any(str(m).strip().lower() in ("vision", "image", "multimodal") for m in modalities)
    )
    is_vlm = bool(
        data.get("is_vlm")
        or data.get("has_vision")
        or data.get("has_vision_tower")
        or data.get("has_processor")
        or data.get("vision_config")
        or has_vision_modality
    )

    explicit_thinking: bool | None = None
    for key in ("is_thinking", "thinking", "reasoning", "is_reasoning", "supports_thinking"):
        if key in data and isinstance(data[key], bool):
            explicit_thinking = data[key]
            break
    if explicit_thinking is not None:
        is_thinking = explicit_thinking
    elif enable_thinking is True:
        is_thinking = True
    elif enable_thinking is False:
        is_thinking = False
    else:
        is_thinking = _model_looks_thinking(model_name)

    rotation_absorbable: bool | None = None
    for key in (
        "rotation_absorbable",
        "absorbable_rotation",
        "supports_rotation",
        "absorbable_rmsnorm",
    ):
        if key in data and isinstance(data[key], bool):
            rotation_absorbable = data[key]
            break
    if rotation_absorbable is None:
        norm_type = str(data.get("norm_type") or "").strip().lower()
        if (
            norm_type in _NON_ABSORBABLE_NORM_TYPES
            or data.get("has_norm_bias") is True
            or data.get("parallel_residual") is True
            or data.get("has_post_norm") is True
        ):
            rotation_absorbable = False

    quant_detail = ""
    is_quantized = False
    if data.get("is_quantized") is True or data.get("pre_quantized") is True:
        is_quantized = True
        quant_detail = str(data.get("quant_method") or data.get("quantization") or "pre-quantized")
    elif data.get("quantization_config"):
        is_quantized = True
        qcfg = _as_mapping(data.get("quantization_config"))
        quant_detail = str(qcfg.get("quant_method") or qcfg.get("bits") or "quantization_config")
    elif data.get("quant_method"):
        is_quantized = True
        quant_detail = str(data.get("quant_method"))
    else:
        bits = _as_float(data.get("bits"))
        if bits is not None and bits <= 8.0:
            is_quantized = True
            quant_detail = f"{bits:g}-bit"
    if not is_quantized:
        inferred = _model_looks_quantized(model_name)
        if inferred:
            is_quantized = True
            quant_detail = inferred

    base_pass_rate = _as_float(
        data.get("base_pass_rate")
        if data.get("base_pass_rate") is not None
        else data.get("qualify_pass_rate")
    )
    return _ModelTraits(
        is_vlm=is_vlm,
        is_thinking=is_thinking,
        rotation_absorbable=rotation_absorbable,
        is_quantized=is_quantized,
        quant_detail=quant_detail,
        base_pass_rate=base_pass_rate,
    )


def _normalize_recipe(recipe: Any) -> _PipelineView:
    if isinstance(recipe, PipelineRecipe):
        steps = tuple(
            _StepView(
                step_id=s.id,
                kind=str(s.kind),
                enabled=bool(s.enabled),
                inputs=dict(s.inputs),
                config=dict(s.config),
                recipe_body=dict(s.recipe or {}),
                acl_scope=s.acl_scope,
                allow_degraded=bool(s.allow_degraded),
            )
            for s in recipe.steps
        )
        return _PipelineView(
            is_multi_step=True,
            model=recipe.model,
            harness=recipe.harness,
            acl_scope=recipe.acl_scope,
            steps=steps,
            root_doc={},
        )

    if isinstance(recipe, Mapping):
        if "steps" in recipe:
            raw_steps = recipe.get("steps")
            if not isinstance(raw_steps, Sequence) or isinstance(raw_steps, (str, bytes)):
                raise TypeError("recipe['steps'] must be a sequence of step mappings")
            parsed_steps: list[_StepView] = []
            for idx, item in enumerate(raw_steps):
                if isinstance(item, Mapping):
                    step_id = str(item.get("id") or f"step_{idx}")
                    kind = str(item.get("kind") or "")
                    enabled = bool(item.get("enabled", True))
                    raw_inputs = item.get("inputs")
                    inputs = dict(raw_inputs) if isinstance(raw_inputs, Mapping) else {}
                    raw_cfg = item.get("config")
                    cfg = dict(raw_cfg) if isinstance(raw_cfg, Mapping) else {}
                    raw_body = item.get("recipe")
                    body = dict(raw_body) if isinstance(raw_body, Mapping) else {}
                    acl = item.get("acl_scope")
                    parsed_steps.append(
                        _StepView(
                            step_id=step_id,
                            kind=kind,
                            enabled=enabled,
                            inputs=inputs,
                            config=cfg,
                            recipe_body=body,
                            acl_scope=str(acl) if acl is not None else None,
                            allow_degraded=bool(item.get("allow_degraded", False)),
                        )
                    )
                else:
                    raise TypeError(f"step at index {idx} must be a mapping")
            raw_acl = recipe.get("acl_scope")
            return _PipelineView(
                is_multi_step=True,
                model=str(recipe["model"]) if recipe.get("model") else None,
                harness=str(recipe["harness"]) if recipe.get("harness") else None,
                acl_scope=str(raw_acl) if raw_acl is not None else "org",
                steps=tuple(parsed_steps),
                root_doc=dict(recipe),
            )

        # Single-stage recipe mapping
        doc = dict(recipe)
        transform = _as_mapping(doc.get("transform"))
        kind = str(transform.get("kind") or doc.get("kind") or "")
        harness = transform.get("harness") or doc.get("harness")
        raw_acl = doc.get("acl_scope")
        step = _StepView(
            step_id=str(doc.get("id") or kind or "step_0"),
            kind=kind,
            enabled=True,
            inputs={},
            config=_as_mapping(doc.get("config")),
            recipe_body=doc,
            acl_scope=str(raw_acl) if raw_acl is not None else None,
        )
        return _PipelineView(
            is_multi_step=False,
            model=str(doc["model"]) if doc.get("model") else None,
            harness=str(harness) if harness else None,
            acl_scope=str(raw_acl) if raw_acl is not None else None,
            steps=(step,),
            root_doc=doc,
        )

    # ApplianceRecipe or compatible Pydantic / duck-typed single-stage object
    if hasattr(recipe, "transform") and hasattr(recipe, "model"):
        doc = _as_mapping(recipe)
        transform = _as_mapping(doc.get("transform"))
        raw_transform = getattr(recipe, "transform", None)
        fields_set = getattr(raw_transform, "model_fields_set", None)
        if isinstance(fields_set, (set, frozenset)) and "trsd_divergence" not in fields_set:
            transform.pop("trsd_divergence", None)
            doc["transform"] = transform
        kind = str(transform.get("kind") or "")
        harness = transform.get("harness") or doc.get("harness")
        raw_acl = doc.get("acl_scope")
        step = _StepView(
            step_id=kind or "step_0",
            kind=kind,
            enabled=True,
            inputs={},
            config={},
            recipe_body=doc,
            acl_scope=str(raw_acl) if raw_acl is not None else None,
        )
        return _PipelineView(
            is_multi_step=False,
            model=str(doc["model"]) if doc.get("model") else None,
            harness=str(harness) if harness else None,
            acl_scope=str(raw_acl) if raw_acl is not None else None,
            steps=(step,),
            root_doc=doc,
        )

    raise TypeError(
        "recipe must be a PipelineRecipe, ApplianceRecipe, or recipe mapping; "
        f"got {type(recipe).__name__}"
    )


def _step_sources(step: _StepView, pipeline: _PipelineView) -> tuple[dict[str, Any], ...]:
    """Return ordered lookup dicts for a step: config -> transform -> training -> trainer_args -> body -> root."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    training = _as_mapping(body.get("training"))
    trainer_args = _as_mapping(body.get("trainer_args"))
    engine_args = _as_mapping(body.get("engine_args"))
    export_sec = _as_mapping(body.get("export"))
    eval_sec = _as_mapping(body.get("eval"))
    sources = [
        step.config,
        transform,
        training,
        trainer_args,
        engine_args,
        export_sec,
        eval_sec,
        body,
    ]
    if pipeline.root_doc and pipeline.root_doc is not body:
        sources.append(pipeline.root_doc)
    return tuple(s for s in sources if s)


def _step_model(step: _StepView, pipeline: _PipelineView) -> str | None:
    for key in ("model", "base_model"):
        val = step.config.get(key) or step.recipe_body.get(key)
        if isinstance(val, str) and val.strip():
            return val.strip()
    return pipeline.model


def _step_harnesses(step: _StepView, pipeline: _PipelineView) -> list[str]:
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body, pipeline.root_doc):
        if not src:
            continue
        raw = src.get("harnesses")
        if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
            items = [str(x).strip() for x in raw if str(x).strip()]
            if items:
                return items
        single = src.get("harness")
        if isinstance(single, str) and single.strip():
            return [single.strip()]
    if pipeline.harness:
        return [pipeline.harness]
    return []


def _step_explicit_harness(step: _StepView, pipeline: _PipelineView) -> bool:
    """Whether this step directly invokes an external harness (or pipeline-level harness on a single-stage recipe)."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body):
        if not src:
            continue
        if src.get("harness") or src.get("harnesses") or src.get("use_harness") is True:
            return True
    return not pipeline.is_multi_step and bool(pipeline.harness)


def _step_modifies_weights(step: _StepView) -> bool:
    if step.kind == "coopt":
        wt = step.config.get("weight_train")
        return not (
            wt is False
            or (isinstance(wt, str) and wt.strip().lower() in ("off", "false", "none"))
        )
    if step.kind == "export":
        fmt = _export_format_of(step)
        return fmt in _PTQ_EXPORT_FORMATS
    return step.kind in _ALWAYS_WEIGHT_MODIFYING_KINDS


def _all_declared_export_formats(step: _StepView) -> tuple[str, ...]:
    """Return every declared export/serving target across config, nested export, and recipe body."""
    body = step.recipe_body
    export_sec = _as_mapping(body.get("export"))
    cfg_export = _as_mapping(step.config.get("export"))
    found: list[str] = []
    for src in (step.config, cfg_export, export_sec, body):
        for key in ("format", "export_format", "export_mode", "target", "serving_target"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                norm = val.strip().lower()
                if norm not in found:
                    found.append(norm)
    if step.kind == "quantize":
        for src in (step.config, body):
            for key in ("backend", "runtime"):
                val = src.get(key)
                if isinstance(val, str) and val.strip():
                    norm = val.strip().lower()
                    if norm not in found:
                        found.append(norm)
        if not found:
            found.append("gguf")
    return tuple(found)


def _export_format_of(step: _StepView) -> str:
    body = step.recipe_body
    export_sec = _as_mapping(body.get("export"))
    cfg_export = _as_mapping(step.config.get("export"))
    for src in (step.config, cfg_export, export_sec, body):
        fmt = src.get("format") or src.get("export_format") or src.get("export_mode")
        if isinstance(fmt, str) and fmt.strip():
            return fmt.strip().lower()
    if step.kind == "quantize":
        for src in (step.config, body):
            fmt = src.get("target") or src.get("backend") or src.get("runtime")
            if isinstance(fmt, str) and fmt.strip():
                return fmt.strip().lower()
    return ""


def _step_produces_cartridge(step: _StepView) -> bool:
    """Return True iff ``step`` effectively executes as a cartridge/soft-prompt producer.

    Honors inline ``recipe_body.transform.kind`` when declared so a step labeled
    ``kind: cartridge`` whose inline recipe overrides ``transform.kind: sft`` is NOT
    misclassified as producing a ``cartridge_bundle``.
    """
    if step.kind == "soft_prompt_compose":
        return True
    tf_map = _as_mapping(_as_mapping(step.recipe_body).get("transform"))
    tf_kind = str(tf_map.get("kind") or "").strip().lower()
    if tf_kind:
        return tf_kind == "cartridge"
    return step.kind == "cartridge"


def _ref_consumes_cartridge(
    ref: Any,
    sp_step_ids: set[str],
    *,
    known_step_ids: set[str] | None = None,
) -> bool:
    """Return True when a step input ref (typed ``StageArtifactRef``, mapping, ``$step``, or literal path) consumes a cartridge."""
    from actuator.recipes.stages import parse_step_input_ref

    parsed = parse_step_input_ref(ref, known_step_ids=known_step_ids or sp_step_ids)
    if parsed is None:
        return False
    if parsed[0] == "path":
        cand = parsed[1]
        assert isinstance(cand, Path)
        return cand.is_dir() and (
            (cand / "cartridge_config.json").is_file()
            or (cand / "cartridge.safetensors").is_file()
        )
    _, from_step, artifact = parsed
    art_norm = str(artifact or "").strip().lower().replace("-", "_")
    return from_step in sp_step_ids or art_norm == "cartridge_bundle"


def _step_has_ptq_export(step: _StepView) -> bool:
    if step.kind == "quantize":
        return True
    if step.kind == "export":
        return _export_format_of(step) in _PTQ_EXPORT_FORMATS
    export_sec = _as_mapping(step.recipe_body.get("export"))
    fmt = str(export_sec.get("format") or "").strip().lower()
    return fmt in _PTQ_EXPORT_FORMATS


def _step_quant_spec(step: _StepView) -> str:
    body = step.recipe_body
    export_sec = _as_mapping(body.get("export"))
    for src in (step.config, export_sec, body):
        for key in ("quant", "quant_type", "gguf_type", "export_grid", "grid", "scheme", "dtype"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip().lower()
    return ""


def _step_bits(step: _StepView) -> float | None:
    body = step.recipe_body
    export_sec = _as_mapping(body.get("export"))
    training = _as_mapping(body.get("training"))
    for src in (step.config, export_sec, training, body):
        for key in ("bits", "qat_bits", "quant_bits"):
            val = _as_float(src.get(key))
            if val is not None:
                return val
    return None


def _is_restricted_acl(scope: str) -> bool:
    return scope not in ("public", "public:public", "org", "org:public")


def _acl_allows_target(source_scope: str, target_scope: str) -> bool:
    """Return True iff data/adapter at ``source_scope`` may safely enter ``target_scope``.

    Lattice: ``public`` / ``public:public`` < ``org`` / ``org:public`` < restricted scopes
    (any other ``<namespace>:<id>`` such as ``tenant:<id>``, ``group:<id>``, ``team:<id>``,
    ``user:<id>``, ``role:<id>``, ``dept:<id>``).
    Distinct restricted scopes are incomparable and never permitted to cross.
    """
    if source_scope in ("public", "public:public"):
        return True
    if source_scope in ("org", "org:public"):
        return target_scope not in ("public", "public:public")
    return source_scope == target_scope


def _normalize_model_id_and_sha(entry: Mapping[str, Any]) -> tuple[str | None, str | None]:
    raw_model = (
        entry.get("base_model_name_or_path")
        or entry.get("base_model")
        or entry.get("base_model_id")
        or entry.get("model")
    )
    raw_sha = (
        entry.get("base_model_sha")
        or entry.get("base_sha")
        or entry.get("base_revision")
        or entry.get("revision")
    )
    model_id: str | None = None
    sha: str | None = str(raw_sha).strip() if raw_sha is not None and str(raw_sha).strip() else None
    if raw_model is not None and str(raw_model).strip():
        text = str(raw_model).strip()
        if "@" in text and not Path(text).exists():
            left, _, right = text.rpartition("@")
            if left and right:
                model_id = left.strip()
                if sha is None:
                    sha = right.strip()
            else:
                model_id = text
        else:
            model_id = text
    return model_id, sha


def _normalize_precision_lineage(entry: Mapping[str, Any]) -> str | None:
    lora_cfg = _as_mapping(entry.get("lora_config") or entry.get("peft_config"))
    sources = (entry, lora_cfg)
    for src in sources:
        if src.get("load_in_4bit") is True:
            return "nf4"
        if src.get("load_in_8bit") is True:
            return "int8"
    for src in sources:
        for key in ("precision_lineage", "precision", "quantization", "base_quantization", "dtype"):
            if key not in src:
                continue
            val = src[key]
            if val is None:
                if key in ("quantization", "base_quantization"):
                    # Only treat explicit quantization: None as full_precision if no other quantized flag
                    continue
                continue
            low = str(val).strip().lower()
            if not low:
                continue
            if low in ("nf4", "4bit", "4-bit", "bnb_4bit", "qlora", "fp4"):
                return "nf4"
            if low in ("affine4", "mlx-4bit", "mlx_4bit"):
                return "affine4"
            if low in ("int8", "8bit", "8-bit", "bnb_8bit"):
                return "int8"
            if low in ("bf16", "bfloat16", "fp16", "float16", "fp32", "float32", "16bit", "full", "none"):
                return "full_precision"
            return low
    # Explicit quantization: None alongside no other precision field signals non-quantized base
    if "quantization" in entry and entry["quantization"] is None:
        return "full_precision"
    return None


def _normalize_modules_to_save(entry: Mapping[str, Any]) -> tuple[str, ...]:
    lora_cfg = _as_mapping(entry.get("lora_config") or entry.get("peft_config"))
    raw = entry.get("modules_to_save")
    if raw is None:
        raw = lora_cfg.get("modules_to_save")
    if raw is None:
        return ()
    if isinstance(raw, str):
        items = [s.strip() for s in raw.split(",") if s.strip()]
        return tuple(sorted(set(items)))
    if isinstance(raw, Sequence) and not isinstance(raw, (str, bytes)):
        items = [str(s).strip() for s in raw if str(s).strip()]
        return tuple(sorted(set(items)))
    return ()


def _model_family(spec: str) -> tuple[str, str]:
    """Return ``(normalized_model_name, model_family)`` for cross-family judge checks."""
    text = spec.strip().lower()
    for prefix in ("judge:group:", "judge:"):
        text = text.removeprefix(prefix)
    if "?" in text:
        text = text.split("?", 1)[0].strip()
    if "@" in text:
        text = text.rpartition("@")[0]
    for provider in _PROVIDER_PREFIXES:
        if text.startswith(provider):
            text = text[len(provider) :]
            break
    if text.startswith("ollama:"):
        text = text.removeprefix("ollama:")
    base = text.rsplit("/", 1)[-1].strip()
    if not base:
        return text, text

    family_rules: tuple[tuple[tuple[str, ...], str], ...] = (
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


def _paths_overlap(a: Path, b: Path) -> bool:
    return a == b or a.is_relative_to(b) or b.is_relative_to(a)


def _is_same_or_within(path: Path, root: Path) -> bool:
    return path == root or path.is_relative_to(root)


def _dedupe_findings(findings: Sequence[CompatFinding]) -> tuple[CompatFinding, ...]:
    seen: set[tuple[Any, ...]] = set()
    out: list[CompatFinding] = []
    for f in findings:
        key = (f.level, f.code, f.block_a, f.block_b, f.stage_ids, f.message)
        if key not in seen:
            seen.add(key)
            out.append(f)
    return tuple(out)


# ---------------------------------------------------------------------------
# Public API 1: Harness editable surface & Behavioral Semantic Floor guard
# ---------------------------------------------------------------------------


def check_harness_surface(
    editable_root: str | os.PathLike[str],
    allowlisted_paths: Sequence[str | os.PathLike[str]],
    readonly_floor_paths: Sequence[str | os.PathLike[str]],
    *,
    has_control_battery: bool = True,
) -> CompatReport:
    """Verify zero path overlap between editable harness artifacts and read-only floor paths.

    Resolves relative segments and symlinks (including nested symlinks inside
    existing allowlisted directories) and verifies that the 3-control
    Behavioral Semantic Floor battery is enabled.
    """
    findings: list[CompatFinding] = []

    if not has_control_battery:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="missing_semantic_floor_battery",
                block_a="harness_refine",
                block_b="semantic_floor",
                message=(
                    "Harness optimization requires the 3-control Behavioral Semantic Floor "
                    "battery (reference, no-op, and known-wrong controls) on every candidate "
                    "iteration."
                ),
                remedy=(
                    "Enable the 3-control Behavioral Semantic Floor battery "
                    "(has_control_battery: true) before running harness refinement or co-opt."
                ),
            )
        )

    root_raw = Path(editable_root).expanduser()
    root_resolved = root_raw.resolve(strict=False)

    floor_resolved: list[tuple[str, Path]] = []
    for raw_floor in readonly_floor_paths:
        floor_text = os.fspath(raw_floor)
        floor_path = Path(floor_text).expanduser()
        if floor_path.is_absolute():
            floor_resolved.append((floor_text, floor_path.resolve(strict=False)))
        else:
            rel_under_root = (root_raw / floor_path).resolve(strict=False)
            floor_resolved.append((floor_text, rel_under_root))
            cwd_resolved = floor_path.resolve(strict=False)
            if cwd_resolved != rel_under_root and floor_path.exists():
                floor_resolved.append((floor_text, cwd_resolved))

    def _check_resolved_target(
        display_path: str,
        resolved_target: Path,
        *,
        enforce_inside_root: bool,
        via_symlink: bool = False,
    ) -> None:
        overlapped = False
        for floor_text, floor_path in floor_resolved:
            if _paths_overlap(resolved_target, floor_path):
                overlapped = True
                kind_note = " via symlink" if via_symlink else ""
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="harness_surface_overlap",
                        block_a="harness_refine",
                        block_b="readonly_floor",
                        message=(
                            f"Editable harness path {display_path!r} resolves{kind_note} to "
                            f"{str(resolved_target)!r}, which overlaps read-only floor path "
                            f"{floor_text!r} ({str(floor_path)!r})."
                        ),
                        remedy=(
                            "Keep evaluator, verifier test, Ship-Gate, and guard policy files "
                            "in a disjoint read-only directory outside the editable harness "
                            "allowlist, and remove any symlinks pointing into it."
                        ),
                    )
                )
        if enforce_inside_root and not overlapped and not _is_same_or_within(resolved_target, root_resolved):
            kind_note = " via symlink" if via_symlink else ""
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="harness_surface_escape",
                    block_a="harness_refine",
                    block_b="editable_root",
                    message=(
                        f"Allowlisted path {display_path!r} resolves{kind_note} to "
                        f"{str(resolved_target)!r}, escaping editable_root "
                        f"{str(root_resolved)!r}."
                    ),
                    remedy=(
                        "Confine all allowlisted harness paths strictly inside editable_root "
                        "without parent-directory traversal or external symlinks."
                    ),
                )
            )

    if not allowlisted_paths and floor_resolved:
        _check_resolved_target(str(editable_root), root_resolved, enforce_inside_root=False)

    for raw_allow in allowlisted_paths:
        allow_text = os.fspath(raw_allow)
        allow_path = Path(allow_text).expanduser()
        is_relative = not allow_path.is_absolute()
        candidate = (root_raw / allow_path) if is_relative else allow_path
        resolved = candidate.resolve(strict=False)
        is_symlink = candidate.is_symlink()
        _check_resolved_target(
            allow_text,
            resolved,
            enforce_inside_root=is_relative or is_symlink,
            via_symlink=is_symlink,
        )

        # Inspect existing allowlisted directories for nested symlinks pointing at floor paths.
        if resolved.is_dir():
            for dirpath, dirnames, filenames in os.walk(resolved, followlinks=False):
                current_dir = Path(dirpath)
                for entry_name in (*dirnames, *filenames):
                    entry_path = current_dir / entry_name
                    if entry_path.is_symlink():
                        target = entry_path.resolve(strict=False)
                        _check_resolved_target(
                            str(entry_path),
                            target,
                            enforce_inside_root=True,
                            via_symlink=True,
                        )

    if not findings:
        findings.append(
            CompatFinding(
                level="compatible",
                code="harness_surface_clean",
                block_a="harness_refine",
                block_b="semantic_floor",
                message=(
                    "Editable harness surface is disjoint from all read-only floor paths "
                    "with the 3-control Behavioral Semantic Floor enabled."
                ),
            )
        )
    return CompatReport(findings=_dedupe_findings(findings))


# ---------------------------------------------------------------------------
# Public API 2: Adapter composition validator (lora_soup / super_adapter)
# ---------------------------------------------------------------------------


def check_adapter_composition(
    adapters: Sequence[Mapping[str, Any]],
    *,
    mode: Literal["lora_soup", "super_adapter"],
    target_acl_scope: str | None = None,
    max_lora_rank: int | None = None,
    weight: float | None = None,
    pairwise_max_cosine: float | None = None,
    combination_type: str | None = None,
) -> CompatReport:
    """Validate LoRA adapter composition (``lora_soup`` or ``super_adapter``) pre-load.

    Checks base model ID/SHA alignment, ACL scope intersection and target
    bounds, PEFT ``cat`` hazards (``rsLoRA``, ``DoRA``, ``modules_to_save``,
    ``linear`` cross-terms), mixed precision lineage, rank sum bounds, and
    ``super_adapter`` near-orthogonality / default-weight caveats.
    """
    findings: list[CompatFinding] = []
    block_a = str(mode)

    if mode not in ("lora_soup", "super_adapter"):
        findings.append(
            CompatFinding(
                level="incompatible",
                code="invalid_adapter_composition_mode",
                block_a=block_a,
                block_b="adapter_composition",
                message=f"Unsupported adapter composition mode {mode!r}.",
                remedy="Use mode='lora_soup' or mode='super_adapter'.",
            )
        )
        return CompatReport(findings=tuple(findings))

    # Check combination_type both as explicit kwarg and inside adapter entries.
    comb_values: list[str] = []
    if combination_type is not None and str(combination_type).strip():
        comb_values.append(str(combination_type).strip().lower())
    for adapter in adapters:
        for key in ("combination_type", "method"):
            val = adapter.get(key)
            if isinstance(val, str) and val.strip():
                comb_values.append(val.strip().lower())
    if "linear" in comb_values:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_linear_combination_forbidden",
                block_a=block_a,
                block_b="combination_type",
                message=(
                    f"{mode} forbids PEFT combination_type='linear' because linear "
                    "averaging of LoRA A and B factors introduces B_i * A_j cross-terms."
                ),
                remedy=(
                    "Use exact rank concatenation (combination_type='cat') or explicit-rank "
                    "'svd' instead of 'linear'."
                ),
            )
        )

    if len(adapters) < 2:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_composition_too_few",
                block_a=block_a,
                block_b="adapters",
                message=f"{mode} requires at least 2 adapters to compose, got {len(adapters)}.",
                remedy="Provide 2 or more compatible LoRA adapters built on the same base model.",
            )
        )
        return CompatReport(findings=_dedupe_findings(findings))

    # Validate target_acl_scope if specified.
    valid_target_acl: str | None = None
    if target_acl_scope is not None:
        try:
            valid_target_acl = validate_acl_scope(target_acl_scope)
        except ValueError as exc:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_acl_scope",
                    block_a=block_a,
                    block_b="acl_scope",
                    message=str(exc),
                    remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                )
            )

    base_ids: set[str] = set()
    base_shas: list[str | None] = []
    acl_scopes: list[str] = []
    precisions: set[str] = set()
    ranks: list[int] = []
    modules_per_adapter: list[tuple[str, ...]] = []
    module_counts: dict[str, int] = {}

    for idx, adapter in enumerate(adapters):
        label = str(adapter.get("name") or adapter.get("id") or f"adapter[{idx}]")
        lora_cfg = _as_mapping(adapter.get("lora_config") or adapter.get("peft_config"))

        # 1. Base model ID & SHA
        base_id, base_sha = _normalize_model_id_and_sha(adapter)
        if base_id is not None:
            base_ids.add(base_id)
        base_shas.append(base_sha)

        # 2. ACL scope
        raw_scope = adapter.get("acl_scope")
        if raw_scope is None:
            acl_scopes.append("org")
        else:
            try:
                acl_scopes.append(validate_acl_scope(str(raw_scope)))
            except ValueError as exc:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_acl_scope",
                        block_a=block_a,
                        block_b="acl_scope",
                        message=f"{label}: {exc}",
                        remedy="Set a valid acl_scope ('public', 'org', 'tenant:<id>', or 'group:<id>').",
                    )
                )

        # 3. rsLoRA without explicit rescaling
        use_rslora = bool(adapter.get("use_rslora") or lora_cfg.get("use_rslora"))
        rslora_rescaled = bool(adapter.get("rslora_rescaled") or lora_cfg.get("rslora_rescaled"))
        if use_rslora and not rslora_rescaled:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="adapter_rslora_unrescaled",
                    block_a=block_a,
                    block_b="use_rslora",
                    message=(
                        f"{label} uses use_rslora=True without rslora_rescaled=True; PEFT "
                        "adapter concatenation rewrites lora_alpha = sum(r) and breaks "
                        "rank-stabilized scaling."
                    ),
                    remedy=(
                        "Explicitly rescale adapter factors for rank-stabilized LoRA and pass "
                        "rslora_rescaled=True, or compose standard LoRA adapters."
                    ),
                )
            )

        # 4. DoRA unsupported in PEFT cat
        use_dora = bool(adapter.get("use_dora") or lora_cfg.get("use_dora"))
        if use_dora:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="adapter_dora_unsupported",
                    block_a=block_a,
                    block_b="use_dora",
                    message=(
                        f"{label} enables use_dora=True; PEFT adapter composition skips DoRA "
                        "magnitude vectors and corrupts composed weights."
                    ),
                    remedy=(
                        "Compose standard LoRA adapters (use_dora=False), or merge full "
                        "16-bit checkpoints with mergekit instead."
                    ),
                )
            )

        # 5. modules_to_save tracking
        mts = _normalize_modules_to_save(adapter)
        modules_per_adapter.append(mts)
        for mod in mts:
            module_counts[mod] = module_counts.get(mod, 0) + 1

        # 6. Precision lineage tracking
        prec = _normalize_precision_lineage(adapter)
        if prec is not None:
            precisions.add(prec)

        # 7. LoRA rank tracking
        rank = _as_int(
            adapter.get("r")
            if adapter.get("r") is not None
            else (
                adapter.get("lora_r")
                if adapter.get("lora_r") is not None
                else (
                    adapter.get("rank")
                    if adapter.get("rank") is not None
                    else lora_cfg.get("r")
                )
            )
        )
        if rank is not None and rank > 0:
            ranks.append(rank)

    # Evaluate aggregated checks
    if len(base_ids) > 1:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_base_model_mismatch",
                block_a=block_a,
                block_b="base_model",
                message=(
                    f"Cannot compose adapters trained on different base models: "
                    f"{sorted(base_ids)}."
                ),
                remedy="Compose only adapters trained from the exact same base model and revision.",
            )
        )

    non_null_shas = {s for s in base_shas if s is not None}
    if len(non_null_shas) > 1 or (non_null_shas and any(s is None for s in base_shas)):
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_base_sha_mismatch",
                block_a=block_a,
                block_b="base_model_sha",
                message=(
                    "Cannot compose adapters with mismatched or partially unpinned base model "
                    f"revisions/SHAs ({sorted(non_null_shas)})."
                ),
                remedy="Pin every adapter to the exact same base model commit SHA before composing.",
            )
        )

    if len(acl_scopes) == len(adapters):
        shared_scope = intersect_acl_scopes(acl_scopes)
        if shared_scope is None:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="adapter_acl_scope_incompatible",
                    block_a=block_a,
                    block_b="acl_scope",
                    message=(
                        f"Adapters carry disjoint restricted acl_scope tags ({acl_scopes}) "
                        "and cannot be safely merged into one adapter."
                    ),
                    remedy=(
                        "Keep tenant- or group-scoped adapters isolated and route per request "
                        "instead of merging across ACL boundaries."
                    ),
                )
            )
        elif valid_target_acl is not None and not _acl_allows_target(shared_scope, valid_target_acl):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="adapter_acl_scope_exceeds_target",
                    block_a=block_a,
                    block_b="acl_scope",
                    message=(
                        f"Composed adapter scope {shared_scope!r} (from {acl_scopes}) is "
                        f"stricter than or incompatible with target_acl_scope "
                        f"{valid_target_acl!r}."
                    ),
                    remedy=(
                        f"Restrict target_acl_scope to {shared_scope!r}, or exclude adapters "
                        "outside the target ACL boundary."
                    ),
                )
            )

    overlapping_mts = sorted(m for m, count in module_counts.items() if count > 1)
    distinct_mts = set(modules_per_adapter)
    if overlapping_mts:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_modules_to_save_conflict",
                block_a=block_a,
                block_b="modules_to_save",
                message=(
                    f"Multiple adapters target the same modules_to_save ({overlapping_mts}); "
                    "PEFT weighted adapter composition cannot merge duplicate full-weight "
                    "modules_to_save."
                ),
                remedy=(
                    "Remove overlapping modules_to_save from the adapters or merge full "
                    "16-bit checkpoints with mergekit instead."
                ),
            )
        )
    elif len(distinct_mts) > 1:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_modules_to_save_conflict",
                block_a=block_a,
                block_b="modules_to_save",
                message=(
                    "Adapters declare conflicting modules_to_save sets; PEFT composition "
                    "only copies the first adapter's config and would drop mismatched modules."
                ),
                remedy=(
                    "Use adapters with empty modules_to_save for composition, or merge full "
                    "16-bit checkpoints with mergekit."
                ),
            )
        )

    if len(precisions) > 1:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_mixed_precision_lineage",
                block_a=block_a,
                block_b="precision_lineage",
                message=(
                    f"Adapters have mixed precision lineages ({sorted(precisions)}); "
                    "combining 4-bit/quantized QLoRA adapters with 16-bit full-precision "
                    "adapters degrades composed weights."
                ),
                remedy=(
                    "Compose adapters trained on matching base precision lineages (all NF4 "
                    "QLoRA or all BF16/FP16 LoRA)."
                ),
            )
        )

    if max_lora_rank is not None and ranks and sum(ranks) > max_lora_rank:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="adapter_rank_exceeds_limit",
                block_a=block_a,
                block_b="max_lora_rank",
                message=(
                    f"Concatenated LoRA rank sum(r)={sum(ranks)} ({ranks}) exceeds "
                    f"max_lora_rank={max_lora_rank}."
                ),
                remedy=(
                    f"Raise max_lora_rank to at least {sum(ranks)}, reduce per-adapter ranks, "
                    "or use rank-bounded 'svd' compression for lora_soup."
                ),
            )
        )

    # super_adapter caveats (degraded)
    if mode == "super_adapter":
        using_default_weight = weight is None or math.isclose(
            float(weight), 0.5, rel_tol=1e-6, abs_tol=1e-6
        )
        if len(adapters) != 3 and using_default_weight:
            findings.append(
                CompatFinding(
                    level="degraded",
                    code="super_adapter_default_weight_count",
                    block_a="super_adapter",
                    block_b="weight",
                    message=(
                        f"super_adapter with default weight=0.5 was evidenced for 3 nearly "
                        f"orthogonal adapters, but got N={len(adapters)}."
                    ),
                    remedy=(
                        "Tune per-adapter weights on the dev split (or use lora_soup) instead "
                        "of relying on the default w=0.5 heuristic."
                    ),
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )
        if pairwise_max_cosine is not None and abs(float(pairwise_max_cosine)) > 0.1:
            weight_note = (
                " with default w=0.5"
                if using_default_weight
                else f" with weight={float(weight):g}"
            )
            findings.append(
                CompatFinding(
                    level="degraded",
                    code="super_adapter_high_cosine",
                    block_a="super_adapter",
                    block_b="orthogonality",
                    message=(
                        f"super_adapter pairwise |cosine|={abs(float(pairwise_max_cosine)):.3f} "
                        f"exceeds 0.10{weight_note}; adapters are not nearly orthogonal and "
                        "may interfere when concatenated."
                    ),
                    remedy=(
                        "Fit composition weights on the dev split with lora_soup, or route "
                        "adapters separately per harness."
                    ),
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )

    if not findings:
        findings.append(
            CompatFinding(
                level="compatible",
                code="adapter_composition_compatible",
                block_a=block_a,
                block_b="adapters",
                message=f"{len(adapters)} adapters passed all {mode} compatibility checks.",
            )
        )
    return CompatReport(findings=_dedupe_findings(findings))


# ---------------------------------------------------------------------------
# Rule evaluation helpers for check_compatibility
# ---------------------------------------------------------------------------


_TASK_SYNTH_PLACEHOLDER = "$task_synth"
_TASK_SYNTH_COMPILED_PLACEHOLDER = "harbor:__task_synth__"
_ACL_FILTER_PLACEHOLDER = "$acl_filter"
_ACL_FILTER_COMPILED_PLACEHOLDER = "local:__acl_filter__"
_COMPANY_BRAIN_PLACEHOLDER = "$company_brain"
_COMPANY_BRAIN_COMPILED_PLACEHOLDER = "local:__company_brain__"
_COMPANY_BRAIN_SKILLS_PLACEHOLDER = "$company_brain_skills"
_SWARM_ROLLOUT_PLACEHOLDER = "$swarm_rollout"
_SWARM_FILTER_PLACEHOLDER = "$swarm_filter"
_SWARM_FILTER_COMPILED_PLACEHOLDER = "local:__swarm_filter__"
_DYNAMIC_DATASET_PLACEHOLDERS: frozenset[str] = frozenset(
    {
        _TASK_SYNTH_PLACEHOLDER,
        _TASK_SYNTH_COMPILED_PLACEHOLDER,
        _ACL_FILTER_PLACEHOLDER,
        _ACL_FILTER_COMPILED_PLACEHOLDER,
        _COMPANY_BRAIN_PLACEHOLDER,
        _COMPANY_BRAIN_COMPILED_PLACEHOLDER,
        _SWARM_FILTER_PLACEHOLDER,
        _SWARM_FILTER_COMPILED_PLACEHOLDER,
    }
)
_COMPANY_BRAIN_MODES: frozenset[str] = frozenset({"brightendata", "vtr"})
_COMPANY_BRAIN_CLASSIFICATIONS: frozenset[str] = frozenset(
    {"volatile", "restricted", "workflow", "procedure"}
)


def _step_uses_placeholder(step: _StepView, placeholder: str) -> bool:
    """Whether ``step`` references a dynamic Stage-0 dataset placeholder."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body):
        for key in ("environment", "dataset", "source", "tasks"):
            val = src.get(key)
            if isinstance(val, str) and val.strip() == placeholder:
                return True
    return False


def _step_uses_task_synth_placeholder(step: _StepView) -> bool:
    """Whether ``step`` references the dynamic ``$task_synth`` dataset placeholder."""
    return _step_uses_placeholder(step, _TASK_SYNTH_PLACEHOLDER)


def _step_uses_acl_filter_placeholder(step: _StepView) -> bool:
    """Whether ``step`` references the dynamic ``$acl_filter`` dataset placeholder."""
    return _step_uses_placeholder(step, _ACL_FILTER_PLACEHOLDER)


def _step_uses_company_brain_placeholder(step: _StepView) -> bool:
    """Whether ``step`` references the dynamic ``$company_brain`` dataset placeholder."""
    return _step_uses_placeholder(step, _COMPANY_BRAIN_PLACEHOLDER)


def _step_uses_swarm_filter_placeholder(step: _StepView) -> bool:
    """Whether ``step`` references the dynamic ``$swarm_filter`` dataset placeholder."""
    return _step_uses_placeholder(step, _SWARM_FILTER_PLACEHOLDER)


def _step_uses_company_brain_skills_placeholder(step: _StepView) -> bool:
    """Whether ``step`` needs ``skill_cards/`` from an earlier ``company_brain`` step."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body):
        for key in ("skald_skill_cards_dir", "skill_cards_dir"):
            val = src.get(key)
            if isinstance(val, str) and val.strip() == _COMPANY_BRAIN_SKILLS_PLACEHOLDER:
                return True
    skald_enabled = bool(step.config.get("skald_enabled") or transform.get("skald_enabled"))
    explicit_dir = (
        step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or transform.get("skald_skill_cards_dir")
    )
    return skald_enabled and not explicit_dir and _step_uses_company_brain_placeholder(step)


def _normalize_model_identity(spec: str | None) -> str:
    """Normalize a local path or ``owner/repo@rev`` locator to its base identity without torch."""
    if not isinstance(spec, str) or not spec.strip():
        return ""
    text = spec.strip()
    path = Path(text).expanduser()
    if path.exists():
        try:
            return str(path.resolve())
        except OSError:
            return str(path)
    base, at, _rev = text.rpartition("@")
    if at and base and "@" not in base and not text.startswith(("/", "./", "../", "~")):
        return base.strip()
    return text


def _validate_uni_mopd_adapters_preload(
    adapters: Sequence[Any],
    *,
    merge_method: str | None,
    target_rank: int | None,
    student_model: str | None,
    target_acl_scope: str | None,
) -> list[str]:
    """Pure-Python pre-load validation for ``uni_mopd_init_adapters`` (zero torch imports)."""
    errors: list[str] = []
    cleaned = [str(a).strip() for a in adapters if str(a).strip()]
    if len(cleaned) < 2:
        errors.append(
            f"Uni-MOPD warm-start merge requires at least 2 specialist LoRA adapters, got {len(cleaned)}."
        )
    method_norm = str(merge_method or "svd").strip().lower()
    if method_norm not in ("svd", "cat"):
        errors.append(
            f"Uni-MOPD merge method must be 'svd' or 'cat' (never 'linear'), got {merge_method!r}."
        )
    if target_rank is not None and target_rank <= 0:
        errors.append(f"uni_mopd_target_rank must be positive, got {target_rank!r}.")

    existing_paths: list[Path] = []
    missing_paths: list[str] = []
    for raw in cleaned:
        p = Path(raw).expanduser()
        if p.exists():
            existing_paths.append(p)
        else:
            missing_paths.append(raw)

    if missing_paths:
        errors.append(
            "Uni-MOPD local adapter path(s) not found on disk: " + ", ".join(missing_paths) + "."
        )

    if not existing_paths:
        return errors

    from actuator.doors.adapters import (
        AdapterCompositionError,
        AdapterMetadata,
        inspect_adapter,
        validate_adapter_compatibility,
    )

    metas: list[AdapterMetadata] = []
    for p in existing_paths:
        try:
            metas.append(inspect_adapter(p))
        except AdapterCompositionError as exc:
            errors.append(str(exc))

    if len(metas) >= 2 and method_norm in ("svd", "cat"):
        comp_errors, _ = validate_adapter_compatibility(
            metas,
            mode="lora_soup",
            target_acl_scope=target_acl_scope,
            method=method_norm,  # type: ignore[arg-type]
            svd_rank=target_rank,
        )
        errors.extend(comp_errors)

    student_norm = _normalize_model_identity(student_model)
    if student_norm:
        for meta in metas:
            meta_base_norm = _normalize_model_identity(meta.base_model)
            if meta_base_norm and meta_base_norm != student_norm:
                errors.append(
                    f"Adapter {meta.path} was trained on base model {meta.base_model!r}, "
                    f"which does not match student model {student_model!r}."
                )
    return errors


def _check_distillation_blocks(
    step: _StepView,
    pipeline: _PipelineView,
    traits: _ModelTraits,
    findings: list[CompatFinding],
) -> None:
    """Enforce pre-load compatibility rules for distill, sdft, self_distill, sdpo, and mopd."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    training = _as_mapping(body.get("training"))
    trainer_args = _as_mapping(body.get("trainer_args"))
    lora_args = _as_mapping(body.get("lora_args") or step.config.get("lora_args"))
    kind = step.kind
    on_policy_flag = bool(
        training.get("distill_on_policy") or step.config.get("distill_on_policy")
    )
    is_on_policy_distill = kind in _ON_POLICY_DISTILL_KINDS or (
        kind == "distill" and on_policy_flag
    )
    engine = str(training.get("engine") or step.config.get("engine") or "").strip().lower()
    use_vllm = training.get("use_vllm")
    if use_vllm is None:
        use_vllm = step.config.get("use_vllm")
    vllm_mode = str(
        training.get("vllm_mode") or step.config.get("vllm_mode") or ""
    ).strip().lower()

    # MOPD runtime requirements & beta support advisory
    if kind == "mopd":
        use_liger = bool(
            training.get("use_liger_kernel")
            or trainer_args.get("use_liger_kernel")
            or step.config.get("use_liger_kernel")
        )
        raw_staleness = (
            trainer_args["max_staleness"]
            if "max_staleness" in trainer_args
            else step.config.get("max_staleness")
        )
        bad_staleness = raw_staleness is not None and (
            isinstance(raw_staleness, bool)
            or _as_int(raw_staleness) is None
            or (_as_int(raw_staleness) or 0) < 0
        )
        bad_vllm = use_vllm is False or (bool(vllm_mode) and vllm_mode != "async")
        bad_engine = engine in ("mlx", "unsloth")
        quant_mopd = body.get("quantization") or step.config.get("quantization")
        bad_quant = quant_mopd is not None and str(quant_mopd).strip() != ""
        ext_student_url = str(
            trainer_args.get("vllm_server_base_url")
            or step.config.get("vllm_server_base_url")
            or ""
        ).strip()
        has_teacher_urls = bool(
            transform.get("teacher_server_urls") or step.config.get("teacher_server_urls")
        )
        has_managed_teachers = bool(
            transform.get("teacher_models")
            or transform.get("teacher_model")
            or step.config.get("teacher_models")
            or step.config.get("teacher_model")
        )
        bad_ext_teachers = bool(ext_student_url) and has_managed_teachers and not has_teacher_urls
        if use_liger or bad_staleness or bad_vllm or bad_engine or bad_quant or bad_ext_teachers:
            reasons: list[str] = []
            if use_liger:
                reasons.append("use_liger_kernel: true is incompatible with AsyncDistillationTrainer")
            if bad_staleness:
                reasons.append(f"max_staleness must be an integer >= 0 (got {raw_staleness!r})")
            if bad_vllm:
                reasons.append("MOPD requires training.use_vllm: true and training.vllm_mode: async")
            if bad_engine:
                reasons.append(f"training.engine: {engine} does not run MOPD (use actuator or trl)")
            if bad_quant:
                reasons.append(
                    f"quantization: {quant_mopd} is incompatible with MOPD (16-bit vLLM student server mismatch)"
                )
            if bad_ext_teachers:
                reasons.append(
                    "external vllm_server_base_url with teacher_models/teacher_model requires teacher_server_urls"
                )
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="mopd_runtime_requirements",
                    block_a="mopd",
                    block_b="runtime",
                    stage_ids=(step.step_id,),
                    message="MOPD runtime constraint violated: " + "; ".join(reasons) + ".",
                    remedy=(
                        "Set use_liger_kernel: false, max_staleness >= 0, use_vllm: true, "
                        "vllm_mode: async, engine: actuator or trl, drop quantization, and either "
                        "omit vllm_server_base_url for managed servers or supply teacher_server_urls."
                    ),
                )
            )

        raw_beta = (
            training.get("beta")
            if training.get("beta") is not None
            else (
                trainer_args.get("beta")
                if trainer_args.get("beta") is not None
                else step.config.get("beta")
            )
        )
        beta_val = _as_float(raw_beta)
        raw_top_k = (
            trainer_args.get("teacher_top_k")
            if trainer_args.get("teacher_top_k") is not None
            else step.config.get("teacher_top_k")
        )
        top_k = _as_int(raw_top_k)
        effective_top_k = top_k if top_k is not None else 8
        if beta_val is not None and abs(beta_val - 1.0) < 1e-9 and effective_top_k > 1:
            findings.append(
                CompatFinding(
                    level="degraded",
                    code="mopd_beta_support_advisory",
                    block_a="mopd",
                    block_b="beta:1.0",
                    stage_ids=(step.step_id,),
                    message=(
                        f"MOPD with beta=1.0 and teacher_top_k={effective_top_k} narrows "
                        "TRL AsyncDistillationTrainer's support to the single realized token "
                        "(width 1), ignoring teacher_top_k > 1."
                    ),
                    remedy=(
                        "Use beta=0.0 (forward KL over top-k teacher logprobs) to use all "
                        "teacher_top_k tokens, or set teacher_top_k=1 when using beta=1.0."
                    ),
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )

    # SDPO rules: reward/feedback, no external harness, teacher_server constraints
    if kind == "sdpo":
        has_reward = bool(step.config.get("reward") or transform.get("reward"))
        has_env = bool(step.config.get("environment") or transform.get("environment"))
        include_fb = bool(
            step.config.get("include_environment_feedback")
            or trainer_args.get("include_environment_feedback")
        )
        skald_on = bool(step.config.get("skald_enabled") or transform.get("skald_enabled"))
        if not (has_reward or has_env or include_fb or skald_on):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="sdpo_requires_reward_or_feedback",
                    block_a="sdpo",
                    block_b="reward",
                    stage_ids=(step.step_id,),
                    message=(
                        "SDPO requires a reward or environment (reward / environment), "
                        "environment feedback (include_environment_feedback: true), or "
                        "abstract skill cards (skald_enabled: true)."
                    ),
                    remedy=(
                        "Set reward (for example 'env:math-verify'), environment, "
                        "include_environment_feedback: true, or skald_enabled: true."
                    ),
                )
            )
        elif not (has_reward or has_env):
            dw_raw = (
                step.config.get("distillation_weight")
                if step.config.get("distillation_weight") is not None
                else trainer_args.get("distillation_weight")
            )
            dw_val = _as_float(dw_raw)
            dw_eff = 1.0 if dw_val is None else dw_val
            if abs(dw_eff - 1.0) > 1e-9:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="sdpo_feedback_only_requires_pure_distillation",
                        block_a="sdpo",
                        block_b="distillation_weight",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Feedback-only SDPO (without reward or environment) requires "
                            f"distillation_weight: 1.0, got {dw_eff:g} (constant zero rewards "
                            "would produce a degenerate policy-gradient loss)."
                        ),
                        remedy=(
                            "Set distillation_weight: 1.0 for pure feedback self-distillation, "
                            "or add reward / environment."
                        ),
                    )
                )

        if _step_harnesses(step, pipeline):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="sdpo_external_harness_not_supported",
                    block_a="sdpo",
                    block_b="harness",
                    stage_ids=(step.step_id,),
                    message=(
                        "SDPO runs single-turn on-policy self-distillation and does not "
                        "support external agent harnesses (--harness / transform.harness)."
                    ),
                    remedy="Use harness_adapter or grpo for external agent harnesses, or drop harness for sdpo.",
                )
            )

        sdpo_mode_step = str(
            step.config.get("distillation_mode")
            or trainer_args.get("distillation_mode")
            or "sampled_token"
        ).strip().lower()
        sdpo_topk_step = (
            step.config.get("distillation_topk")
            if step.config.get("distillation_topk") is not None
            else trainer_args.get("distillation_topk")
        )
        if sdpo_mode_step == "topk_logits" and (
            sdpo_topk_step is None
            or isinstance(sdpo_topk_step, bool)
            or (_as_int(sdpo_topk_step) or 0) <= 0
        ):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="sdpo_topk_requires_distillation_topk",
                    block_a="sdpo",
                    block_b="distillation_topk",
                    stage_ids=(step.step_id,),
                    message=(
                        "SDPO with distillation_mode='topk_logits' requires a positive integer "
                        "distillation_topk (for example 100 or 16)."
                    ),
                    remedy=(
                        "Set distillation_topk to a positive integer (e.g. 100), or use "
                        "distillation_mode='sampled_token' / 'full_logits'."
                    ),
                )
            )

        use_teacher_server = bool(
            step.config.get("use_teacher_server") or trainer_args.get("use_teacher_server")
        )
        if use_teacher_server:
            dw_raw = (
                step.config.get("distillation_weight")
                if step.config.get("distillation_weight") is not None
                else trainer_args.get("distillation_weight")
            )
            dw_val = _as_float(dw_raw)
            dw_eff = 1.0 if dw_val is None else dw_val
            tmk_eff = str(
                step.config.get("teacher_model_kind")
                or transform.get("teacher_model_kind")
                or trainer_args.get("teacher_model_kind")
                or "ema"
            ).strip().lower()
            dmode_eff = str(
                step.config.get("distillation_mode")
                or trainer_args.get("distillation_mode")
                or "sampled_token"
            ).strip().lower()
            bad_ts: list[str] = []
            if abs(dw_eff - 1.0) > 1e-9:
                bad_ts.append(f"distillation_weight must be 1.0 (got {dw_eff:g})")
            if tmk_eff != "live":
                bad_ts.append(f"teacher_model_kind must be 'live' (got {tmk_eff!r})")
            if dmode_eff not in ("sampled_token", "topk_logits"):
                bad_ts.append(
                    f"distillation_mode must be 'sampled_token' or 'topk_logits' (got {dmode_eff!r})"
                )
            if use_vllm is not True:
                bad_ts.append("training.use_vllm must be true")
            if vllm_mode != "server":
                bad_ts.append(f"training.vllm_mode must be 'server' (got {vllm_mode or 'unset'!r})")
            if bad_ts:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="sdpo_teacher_server_constraints",
                        block_a="sdpo",
                        block_b="use_teacher_server",
                        stage_ids=(step.step_id,),
                        message=(
                            "SDPO with use_teacher_server: true violates TRL SDPOConfig "
                            "requirements: " + "; ".join(bad_ts) + "."
                        ),
                        remedy=(
                            "Set distillation_weight: 1.0, teacher_model_kind: live, "
                            "distillation_mode: sampled_token or topk_logits, use_vllm: true, "
                            "and vllm_mode: server (or disable use_teacher_server)."
                        ),
                    )
                )

    # EMA plain-LoRA guard for sdpo / sdft / self_distill
    if kind in ("sdft", "self_distill", "sdpo"):
        default_tmk = "base" if (kind == "sdft" and pipeline.is_multi_step) else "ema"
        tmk_val = str(
            step.config.get("teacher_model_kind")
            or transform.get("teacher_model_kind")
            or training.get("teacher_model_kind")
            or trainer_args.get("teacher_model_kind")
            or default_tmk
        ).strip().lower()
        lora_disabled = (
            ("lora" in body and body.get("lora") is None)
            or step.config.get("lora") is False
        )
        outside = [
            k
            for k in ("modules_to_save", "trainable_token_indices")
            if lora_args.get(k)
        ]
        if lora_args.get("use_dora") is True:
            outside.append("use_dora")
        if lora_args.get("bias") not in (None, "none"):
            outside.append(f"bias: {lora_args.get('bias')}")
        if tmk_val == "ema" and not lora_disabled and outside:
            code = "sdpo_ema_needs_plain_lora" if kind == "sdpo" else "self_distill_ema_needs_plain_lora"
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code=code,
                    block_a=f"{kind}:ema",
                    block_b="lora_args",
                    stage_ids=(step.step_id,),
                    message=(
                        f"{kind} with teacher_model_kind: ema averages only plain LoRA adapter "
                        f"matrices and cannot combine with lora_args ({', '.join(outside)})."
                    ),
                    remedy="Set teacher_model_kind: base or live, or drop those lora_args.",
                )
            )

    # TRSD trust-region guard (on-policy distill only; hellinger incompatible with sampled_token)
    trsd_on = bool(
        step.config.get("trsd_trust_region")
        or transform.get("trsd_trust_region")
        or trainer_args.get("trsd_trust_region")
    )
    trsd_div = str(
        step.config.get("trsd_divergence")
        or transform.get("trsd_divergence")
        or trainer_args.get("trsd_divergence")
        or "reverse_kl"
    ).strip().lower()
    trsd_div_explicit = (
        "trsd_divergence" in step.config
        or "trsd_divergence" in transform
        or "trsd_divergence" in trainer_args
    )
    if trsd_on:
        if not is_on_policy_distill:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="trsd_requires_on_policy_distill",
                    block_a=kind or "step",
                    block_b="trsd_trust_region",
                    stage_ids=(step.step_id,),
                    message=(
                        f"trsd_trust_region applies only to on-policy distillation "
                        f"(self_distill/sdft, sdpo, mopd, or on-policy distill), not {kind!r}."
                    ),
                    remedy="Disable trsd_trust_region or switch to an on-policy distillation block.",
                )
            )
        elif kind in ("mopd", "distill"):
            default_beta = 0.0 if kind == "mopd" else 1.0
            raw_beta = (
                training.get("beta")
                if training.get("beta") is not None
                else (
                    trainer_args.get("beta")
                    if trainer_args.get("beta") is not None
                    else step.config.get("beta")
                )
            )
            eff_beta = _as_float(raw_beta)
            beta_val = default_beta if eff_beta is None else eff_beta
            div_conflict: str | None = None
            if trsd_div == "hellinger":
                div_conflict = (
                    f"trsd_divergence: hellinger is not supported on chunked {kind} "
                    "(TRSD damps using the trainer's beta-controlled generalized JSD loss without "
                    "materializing full logits)."
                )
            elif trsd_div == "forward_kl" and abs(beta_val - 1.0) < 1e-9:
                div_conflict = (
                    f"trsd_divergence: forward_kl conflicts with beta=1.0 (pure reverse KL) on "
                    f"chunked {kind}."
                )
            elif trsd_div == "reverse_kl" and abs(beta_val - 0.0) < 1e-9 and trsd_div_explicit:
                div_conflict = (
                    f"trsd_divergence: reverse_kl conflicts with beta=0.0 (pure forward KL) on "
                    f"chunked {kind}."
                )
            if div_conflict is not None:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="trsd_divergence_beta_conflict",
                        block_a=f"{kind}:beta={beta_val:g}",
                        block_b=f"trsd_divergence:{trsd_div}",
                        stage_ids=(step.step_id,),
                        message=div_conflict,
                        remedy=(
                            "Match trsd_divergence to training.beta (beta=0.0 for forward_kl, "
                            "beta=1.0 for reverse_kl), or omit trsd_divergence to use jsd(beta)."
                        ),
                    )
                )
        elif trsd_div == "hellinger":
            raw_dmode = (
                step.config.get("distillation_mode")
                or trainer_args.get("distillation_mode")
            )
            eff_dmode = (
                str(raw_dmode).strip().lower()
                if raw_dmode is not None
                else ("sampled_token" if kind == "sdpo" else "topk_logits")
            )
            if eff_dmode == "sampled_token":
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="trsd_requires_on_policy_distill",
                        block_a=f"{kind}:sampled_token",
                        block_b="trsd_divergence:hellinger",
                        stage_ids=(step.step_id,),
                        message=(
                            "trsd_divergence: hellinger requires full or top-k logit support "
                            "and cannot run with distillation_mode: sampled_token."
                        ),
                        remedy=(
                            "Set distillation_mode: topk_logits or full_logits, or switch "
                            "trsd_divergence to reverse_kl or forward_kl."
                        ),
                    )
                )

    # SKALD abstract skill-card teacher view guard
    skald_enabled = bool(step.config.get("skald_enabled") or transform.get("skald_enabled"))
    skald_dir = (
        step.config.get("skald_skill_cards_dir")
        or step.config.get("skill_cards_dir")
        or transform.get("skald_skill_cards_dir")
    )
    skald_tilt = _as_float(
        step.config.get("skald_tilt_init")
        if step.config.get("skald_tilt_init") is not None
        else transform.get("skald_tilt_init")
    )
    skald_adv_gate = bool(
        step.config.get("skald_advantage_gate") or transform.get("skald_advantage_gate")
    )
    skald_requested = skald_enabled or bool(skald_dir) or (skald_tilt is not None and skald_tilt > 0.0) or skald_adv_gate
    if skald_requested and kind not in ("self_distill", "sdft", "sdpo"):
        findings.append(
            CompatFinding(
                level="incompatible",
                code="skald_requires_self_distill_or_sdpo",
                block_a=kind or "step",
                block_b="skald",
                stage_ids=(step.step_id,),
                message=(
                    f"SKALD skill-card teacher views (skald_enabled / skald_skill_cards_dir) "
                    f"apply only to self_distill, sdft, or sdpo, not {kind!r}."
                ),
                remedy="Move SKALD settings onto an sdft, self_distill, or sdpo block, or disable SKALD.",
            )
        )
    elif skald_adv_gate and kind != "sdpo":
        findings.append(
            CompatFinding(
                level="incompatible",
                code="skald_requires_self_distill_or_sdpo",
                block_a=kind or "step",
                block_b="skald_advantage_gate",
                stage_ids=(step.step_id,),
                message=(
                    f"skald_advantage_gate requires group rewards from sdpo, not {kind!r}."
                ),
                remedy="Disable skald_advantage_gate on sdft/self_distill, or switch to sdpo.",
            )
        )
    if (
        skald_tilt is not None
        and skald_tilt > 0.0
        and kind in ("self_distill", "sdft", "sdpo")
    ):
        raw_tilt_dmode = (
            step.config.get("distillation_mode")
            or trainer_args.get("distillation_mode")
        )
        eff_tilt_dmode = (
            str(raw_tilt_dmode).strip().lower()
            if raw_tilt_dmode is not None
            else ("sampled_token" if kind == "sdpo" else "topk_logits")
        )
        if eff_tilt_dmode == "sampled_token":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="skald_tilt_requires_logits",
                    block_a=f"{kind}:sampled_token",
                    block_b="skald_tilt_init",
                    stage_ids=(step.step_id,),
                    message=(
                        "skald_tilt_init > 0.0 requires token-distribution logits and cannot "
                        "run with distillation_mode: sampled_token."
                    ),
                    remedy=(
                        "Set distillation_mode: topk_logits or full_logits, or set "
                        "skald_tilt_init: 0.0."
                    ),
                )
            )

    # Uni-MOPD adapter warm-start guard
    raw_uni_adapters = (
        step.config.get("uni_mopd_init_adapters")
        if step.config.get("uni_mopd_init_adapters") is not None
        else transform.get("uni_mopd_init_adapters")
    )
    uni_adapters = (
        tuple(raw_uni_adapters)
        if isinstance(raw_uni_adapters, (list, tuple))
        else ((raw_uni_adapters,) if isinstance(raw_uni_adapters, str) and raw_uni_adapters.strip() else ())
    )
    if uni_adapters:
        if not (kind == "mopd" or (kind == "distill" and on_policy_flag)):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="uni_mopd_adapter_compat",
                    block_a=kind or "step",
                    block_b="uni_mopd_init_adapters",
                    stage_ids=(step.step_id,),
                    message=(
                        f"uni_mopd_init_adapters applies only to on-policy distill or mopd, "
                        f"not {kind!r}."
                    ),
                    remedy="Enable distill_on_policy: true on distill, switch to mopd, or clear uni_mopd_init_adapters.",
                )
            )
        else:
            merge_method = (
                step.config.get("uni_mopd_merge_method")
                or transform.get("uni_mopd_merge_method")
                or "svd"
            )
            target_rank = _as_int(
                step.config.get("uni_mopd_target_rank")
                if step.config.get("uni_mopd_target_rank") is not None
                else transform.get("uni_mopd_target_rank")
            )
            student_model = str(body.get("model") or step.config.get("model") or pipeline.model or "").strip() or None
            target_acl = _effective_step_acl(step, pipeline)
            uni_errors = _validate_uni_mopd_adapters_preload(
                uni_adapters,
                merge_method=str(merge_method),
                target_rank=target_rank,
                student_model=student_model,
                target_acl_scope=target_acl,
            )
            for err in uni_errors:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="uni_mopd_adapter_compat",
                        block_a=kind,
                        block_b="uni_mopd_init_adapters",
                        stage_ids=(step.step_id,),
                        message=err,
                        remedy=(
                            "Provide at least 2 valid same-base LoRA adapters with compatible "
                            "ACL scopes and method 'svd' or 'cat'."
                        ),
                    )
                )

    # Multi-teacher local on-policy distill constraints (no off-policy, no FSDP, no VLM)
    teacher_models = step.config.get("teacher_models") or transform.get("teacher_models")
    if kind == "distill" and teacher_models:
        mt_reasons: list[str] = []
        if not on_policy_flag:
            mt_reasons.append("off-policy distill takes a single teacher_model, not teacher_models")
        fsdp_on = bool(
            os.environ.get("ACCELERATE_USE_FSDP")
            or os.environ.get("FSDP_SHARDING_STRATEGY")
            or trainer_args.get("fsdp")
            or trainer_args.get("fsdp_config")
            or training.get("fsdp")
        )
        if fsdp_on:
            mt_reasons.append("multi-teacher local on-policy distill does not support FSDP")
        if traits.is_vlm:
            mt_reasons.append("multi-teacher local on-policy distill does not support vision/VLM data")
        if mt_reasons:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="distill_multi_teacher_constraints",
                    block_a="distill:teacher_models",
                    block_b="constraints",
                    stage_ids=(step.step_id,),
                    message="Multi-teacher distillation constraint violated: " + "; ".join(mt_reasons) + ".",
                    remedy=(
                        "Use on-policy text distillation on a single GPU for local teacher_models, "
                        "or switch to mopd for multi-GPU multi-teacher distillation."
                    ),
                )
            )


def _step_company_brain_uri(step: _StepView) -> str | None:
    """Return a ``company_brain:...`` URI referenced by ``step``, if any."""
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body):
        for key in ("environment", "dataset", "source", "tasks"):
            val = src.get(key)
            if isinstance(val, str) and val.strip().lower().startswith("company_brain:"):
                return val.strip()
    return None


def _has_preceding_task_synth(
    step: _StepView, enabled_steps: Sequence[_StepView]
) -> bool:
    """Whether an enabled ``task_synth`` step appears strictly before ``step``."""
    for other in enabled_steps:
        if other is step or other.step_id == step.step_id:
            return False
        if other.kind == "task_synth":
            return True
    return False


def _has_verifiable_reward_in_step(
    step: _StepView,
    pipeline: _PipelineView,
    *,
    enabled_steps: Sequence[_StepView] | None = None,
) -> bool:
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    sources = (step.config, transform, body)

    for src in sources:
        if src.get("has_verifiable_reward") is True:
            return True
        for key in ("verifier", "verifiers", "reward_fn", "reward_callable"):
            if src.get(key):
                return True
        reward = src.get("reward")
        if callable(reward):
            return True
        if isinstance(reward, str) and reward.strip():
            return True
        for key in ("environment", "dataset", "source", "tasks"):
            val = src.get(key)
            if isinstance(val, str):
                cleaned = val.strip()
                if (
                    cleaned.lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                    or cleaned == _TASK_SYNTH_PLACEHOLDER
                ):
                    return True
        task_fmt = str(src.get("task_format") or "").strip().lower()
        if task_fmt in ("harbor", "verifiers", "openenv"):
            return True
        if src.get("task_dir") and (step.kind in ("harness_adapter", "coopt") or _step_harnesses(step, pipeline)):
            return True
    if step.kind in _VERIFIER_PREP_KINDS and not str(step.config.get("dataset") or "").strip():
        steps_seq = (
            enabled_steps
            if enabled_steps is not None
            else tuple(s for s in pipeline.steps if s.enabled)
        )
        if _has_preceding_task_synth(step, steps_seq):
            return True
    return False


def _pipeline_has_deterministic_verifier(
    step: _StepView,
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
) -> bool:
    sources = _step_sources(step, pipeline)
    found_det, det_val = _first_present_including_false(
        sources, ("deterministic_verifier", "has_deterministic_verifier")
    )
    if found_det and isinstance(det_val, bool):
        return det_val
    for s in enabled_steps:
        if s.kind in ("verifier_hygiene", "task_synth"):
            return True
        body = s.recipe_body
        transform = _as_mapping(body.get("transform"))
        for src in (s.config, transform, body):
            for key in ("environment", "dataset", "source", "tasks"):
                val = src.get(key)
                if isinstance(val, str):
                    cleaned = val.strip()
                    if (
                        cleaned.lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                        or cleaned == _TASK_SYNTH_PLACEHOLDER
                    ):
                        return True
            rew = src.get("reward")
            if isinstance(rew, str) and rew.strip().lower().startswith(
                ("verifier:", "env:", "harbor:", "vf:")
            ):
                return True
    return False


def _efficiency_shaper_active(step: _StepView, pipeline: _PipelineView) -> tuple[bool, dict[str, Any]]:
    sources = _step_sources(step, pipeline)
    shaper_cfg: dict[str, Any] = {}
    for src in sources:
        for key in ("efficiency_shaper", "reward_shaper"):
            if isinstance(src.get(key), Mapping):
                shaper_cfg = dict(src[key])
                break
        if shaper_cfg:
            break

    weight = _as_float(shaper_cfg.get("weight") if shaper_cfg else None)
    if weight is None:
        weight = _as_float(shaper_cfg.get("efficiency_weight") if shaper_cfg else None)
    if weight is None:
        _, raw_w = _first_present(sources, ("efficiency_weight",))
        weight = _as_float(raw_w)
    if weight is not None:
        return weight > 0.0, shaper_cfg

    found_flag, flag_val = _first_present_including_false(
        sources, ("efficiency_shaping", "enable_efficiency_shaper")
    )
    if found_flag and flag_val is True:
        return True, shaper_cfg
    if shaper_cfg.get("enabled") is True:
        return True, shaper_cfg
    return False, shaper_cfg


def _find_group_judge_in_reward(reward: Any) -> str | None:
    if not isinstance(reward, str):
        return None
    for part in reward.split(","):
        entry = part.strip()
        if entry.lower().startswith("judge:group:"):
            return entry
    return None


def _extract_group_judge_model(step: _StepView, pipeline: _PipelineView) -> str | None:
    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    for src in (step.config, transform, body):
        found = _find_group_judge_in_reward(src.get("reward"))
        if found is not None:
            return found
        for key in ("judge_group", "group_judge"):
            val = src.get(key)
            if isinstance(val, str) and val.strip():
                return val.strip()
        if step.kind == "judge_group":
            for key in ("judge", "judge_model", "model"):
                val = src.get(key)
                if isinstance(val, str) and val.strip():
                    return val.strip()
    if not pipeline.is_multi_step and pipeline.root_doc:
        found = _find_group_judge_in_reward(pipeline.root_doc.get("reward"))
        if found is not None:
            return found
    return None


def _extract_verdict_judges(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
) -> list[tuple[str, str]]:
    """Return ``[(step_id, judge_spec), ...]`` for Verdict / eval judges."""
    judges: list[tuple[str, str]] = []
    for s in enabled_steps:
        body = s.recipe_body
        eval_sec = _as_mapping(body.get("eval"))
        if s.kind in ("eval_harness", "eval_heldout", "eval_safety", "eval_epistemic"):
            for key in ("judge", "verdict_judge", "eval_judge", "grader"):
                val = s.config.get(key)
                if isinstance(val, str) and val.strip():
                    judges.append((s.step_id, val.strip()))
                    break
        for src in (eval_sec, body):
            if s.kind == "judge_group" and src is body:
                val = src.get("verdict_judge") or src.get("eval_judge")
            else:
                val = src.get("judge") or src.get("verdict_judge") or src.get("eval_judge")
            if isinstance(val, str) and val.strip():
                judges.append((s.step_id, val.strip()))
            mode = src.get("mode")
            if isinstance(mode, str) and mode.strip().lower().startswith("judge:"):
                judges.append((s.step_id, mode.strip()))
    if pipeline.root_doc:
        root_eval = _as_mapping(pipeline.root_doc.get("eval"))
        is_single_judge_group = (
            not pipeline.is_multi_step
            and len(enabled_steps) == 1
            and enabled_steps[0].kind == "judge_group"
        )
        for src in (root_eval, pipeline.root_doc):
            if is_single_judge_group and src is pipeline.root_doc:
                val = src.get("verdict_judge") or src.get("eval_judge")
            else:
                val = src.get("verdict_judge") or src.get("eval_judge") or src.get("judge")
            if isinstance(val, str) and val.strip():
                judges.append(("eval", val.strip()))
            mode = src.get("mode")
            if isinstance(mode, str) and mode.strip().lower().startswith("judge:"):
                judges.append(("eval", mode.strip()))
    # Dedupe preserving order
    seen: set[tuple[str, str]] = set()
    out: list[tuple[str, str]] = []
    for item in judges:
        if item not in seen:
            seen.add(item)
            out.append(item)
    return out


def _effective_step_acl(step: _StepView, pipeline: _PipelineView) -> str | None:
    if step.acl_scope is not None:
        return step.acl_scope
    body_acl = step.recipe_body.get("acl_scope")
    if body_acl is not None:
        return str(body_acl)
    return pipeline.acl_scope


def _check_canonical_ordering(
    enabled_steps: Sequence[_StepView],
    findings: list[CompatFinding],
) -> None:
    """Validate canonical 0..7 stage order and emit ordered/incompatible findings."""
    known_steps: list[tuple[int, _StepView, int]] = []
    for idx, step in enumerate(enabled_steps):
        if step.kind not in CANONICAL_STAGE_INDEX:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="unknown_block_kind",
                    block_a=step.kind or "<empty>",
                    block_b="pipeline",
                    stage_ids=(step.step_id,),
                    message=f"Unknown pipeline block kind {step.kind!r} on step {step.step_id!r}.",
                    remedy="Use a recognized block kind from actuator.recipes.stages.BlockKind.",
                )
            )
            continue
        known_steps.append((idx, step, canonical_stage_number(step.kind)))

    if not known_steps:
        return

    # 1. Check all ordered pairs (earlier -> later) for canonical stage regressions.
    for pos_a in range(len(known_steps)):
        _, step_a, stage_a = known_steps[pos_a]
        for pos_b in range(pos_a + 1, len(known_steps)):
            _, step_b, stage_b = known_steps[pos_b]

            # Specific draft_head rule: must run AFTER every weight-modifying step (including PTQ export).
            if step_a.kind == "draft_head" and _step_modifies_weights(step_b):
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="draft_head_not_last",
                        block_a="draft_head",
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Speculative draft_head ({step_a.step_id!r}) cannot precede "
                            f"weight-modifying step {step_b.kind!r} ({step_b.step_id!r}); "
                            "mutating target weights afterward destroys draft acceptance rate."
                        ),
                        remedy=(
                            "Move draft_head after all training, surgery, merge, rotation, "
                            "and quantization steps, against the final frozen target weights."
                        ),
                        spec_label="Ordered",
                    )
                )
                continue

            if stage_a <= stage_b:
                if step_a.kind == "bundle" and step_b.kind in (_VERIFICATION_KINDS | {"export"}):
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="stage_order_violation",
                            block_a="bundle",
                            block_b=step_b.kind,
                            stage_ids=(step_a.step_id, step_b.step_id),
                            message=(
                                f"Delivery step 'bundle' ({step_a.step_id!r}) cannot precede "
                                f"{step_b.kind!r} ({step_b.step_id!r}); bundle packages final "
                                "verified/exported artifacts."
                            ),
                            remedy=f"Place 'bundle' after {step_b.kind}.",
                            spec_label="Ordered",
                        )
                    )
                elif (
                    step_a.kind == "eval_quantized"
                    and step_b.kind == "export"
                    and _step_has_ptq_export(step_b)
                    and not any(s.kind == "quantize" for _, s, _ in known_steps[:pos_a])
                ):
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="stage_order_violation",
                            block_a="eval_quantized",
                            block_b="export",
                            stage_ids=(step_a.step_id, step_b.step_id),
                            message=(
                                f"Quantized evaluation ({step_a.step_id!r}) appears before "
                                f"PTQ export ({step_b.step_id!r}) produces the quantized artifact."
                            ),
                            remedy="Place eval_quantized after the quantized export step.",
                            spec_label="Ordered",
                        )
                    )
                continue

            # Specific high-signal error codes for key ordering violations
            if step_b.kind in _SURGERY_KINDS and (
                step_a.kind == "quantize" or _step_has_ptq_export(step_a)
            ):
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="surgery_after_quantize",
                        block_a=step_b.kind,
                        block_b=step_a.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Directional surgery ({step_b.kind!r}, step {step_b.step_id!r}) "
                            f"cannot run after {step_a.kind!r} ({step_a.step_id!r}); surgery "
                            "requires 16-bit weights prior to PTQ."
                        ),
                        remedy=(
                            f"Place {step_b.kind} (and optional heal/bake) before "
                            f"{step_a.kind} in canonical stage order."
                        ),
                        spec_label="Ordered",
                    )
                )
            elif step_b.kind == "rotate" and (
                step_a.kind == "quantize" or _step_has_ptq_export(step_a)
            ):
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="rotate_after_quantize",
                        block_a="rotate",
                        block_b=step_a.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Offline weight rotation ({step_b.step_id!r}) cannot run after "
                            f"{step_a.kind!r} ({step_a.step_id!r}); rotation must run on "
                            "16-bit weights before PTQ."
                        ),
                        remedy=f"Place rotate (stage 4) ahead of {step_a.kind}.",
                        spec_label="Ordered + Trait-Checked",
                    )
                )
            elif step_a.kind in (_COMPOSITION_KINDS | _SOFT_PROMPT_COMPOSITION_KINDS) and stage_b < 3:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="stage_order_violation",
                        block_a=step_a.kind,
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Composition ({step_a.kind!r}, stage {stage_a}) cannot "
                            f"precede {step_b.kind!r} (stage {stage_b})."
                        ),
                        remedy=(
                            f"Run {step_b.kind} before {step_a.kind} so input artifacts exist and "
                            "are finalized before composition."
                        ),
                        spec_label="Ordered",
                    )
                )
            elif step_b.kind in (_COMPOSITION_KINDS | _SOFT_PROMPT_COMPOSITION_KINDS) and stage_a > 3:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="stage_order_violation",
                        block_a=step_b.kind,
                        block_b=step_a.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Adapter composition ({step_b.kind!r}, stage {stage_b}) cannot "
                            f"run after {step_a.kind!r} (stage {stage_a})."
                        ),
                        remedy=(
                            f"Compose adapters with {step_b.kind} at stage 3 before "
                            f"quantization or export ({step_a.kind})."
                        ),
                        spec_label="Ordered",
                    )
                )
            elif step_a.kind in (_VERIFICATION_KINDS | {"bundle", "export"}) and stage_b < 7:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="stage_order_violation",
                        block_a=step_a.kind,
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Verification/delivery step {step_a.kind!r} ({step_a.step_id!r}, "
                            f"stage {stage_a}) appears before {step_b.kind!r} "
                            f"({step_b.step_id!r}, stage {stage_b}) produces the target artifact."
                        ),
                        remedy=(
                            f"Place {step_a.kind} at stage 7 after {step_b.kind} completes."
                        ),
                        spec_label="Ordered",
                    )
                )
            else:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="stage_order_violation",
                        block_a=step_a.kind,
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Out-of-order pipeline steps: {step_a.kind!r} ({step_a.step_id!r}, "
                            f"stage {stage_a}) precedes {step_b.kind!r} ({step_b.step_id!r}, "
                            f"stage {stage_b})."
                        ),
                        remedy=(
                            f"Reorder steps to follow canonical stage sequence "
                            f"({step_b.kind} at stage {stage_b} before {step_a.kind} at stage {stage_a})."
                        ),
                        spec_label="Ordered",
                    )
                )

    # 2. Check bundle without any preceding producer artifact or external input.
    for pos, (_, step, _) in enumerate(known_steps):
        if step.kind != "bundle":
            continue
        prior_kinds = {s.kind for _, s, _ in known_steps[:pos]}
        has_prior_producer = bool(
            prior_kinds
            & (
                _TRAINING_KINDS
                | _HARNESS_OPT_KINDS
                | _SURGERY_KINDS
                | _COMPOSITION_KINDS
                | _SOFT_PROMPT_COMPOSITION_KINDS
                | {"cartridge", "merge_base", "mergekit", "quantize", "export", "draft_head"}
            )
        )
        has_external_artifact = bool(step.inputs) or any(
            step.config.get(k) for k in ("adapter", "harness_patch", "artifact", "model_path")
        )
        if not has_prior_producer and not has_external_artifact:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="missing_target_artifact",
                    block_a="bundle",
                    block_b="pipeline",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Delivery step 'bundle' ({step.step_id!r}) has no preceding step "
                        "or input producing an adapter, harness patch, or exported artifact."
                    ),
                    remedy=(
                        "Add a training, harness_refine, coopt, or export step before bundle, "
                        "or pass existing artifact paths in step inputs/config."
                    ),
                    spec_label="Ordered",
                )
            )

    # 3. Emit explicit `ordered` advisories for valid canonical order-sensitive pairings.
    for pos_a in range(len(known_steps)):
        _, step_a, _ = known_steps[pos_a]
        for pos_b in range(pos_a + 1, len(known_steps)):
            _, step_b, _ = known_steps[pos_b]
            if step_a.kind in _SURGERY_KINDS and (
                step_b.kind == "quantize" or _step_has_ptq_export(step_b)
            ):
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code="surgery_before_ptq",
                        block_a=step_a.kind,
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Canonical order verified: {step_a.kind} runs on 16-bit weights "
                            f"before {step_b.kind}."
                        ),
                        spec_label="Ordered",
                    )
                )
            elif step_a.kind == "rotate" and (
                step_b.kind == "quantize" or _step_has_ptq_export(step_b)
            ):
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code="rotate_before_ptq",
                        block_a="rotate",
                        block_b=step_b.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Canonical order verified: offline weight rotation precedes "
                            f"{step_b.kind} on 16-bit weights (subject to RMSNorm/residual "
                            "absorbability trait check)."
                        ),
                        spec_label="Ordered + Trait-Checked",
                    )
                )
            elif _step_modifies_weights(step_a) and step_b.kind == "draft_head":
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code="draft_head_after_weights",
                        block_a="draft_head",
                        block_b=step_a.kind,
                        stage_ids=(step_a.step_id, step_b.step_id),
                        message=(
                            f"Canonical order verified: draft_head runs after weight-modifying "
                            f"step {step_a.kind!r} against frozen target weights."
                        ),
                        spec_label="Ordered",
                    )
                )


def _check_hardware_kernels(
    step: _StepView,
    pipeline: _PipelineView,
    hw: _HardwareInfo | None,
    findings: list[CompatFinding],
) -> None:
    """Validate hardware-specific kernels (NVFP4/MXFP4, FP8, MLX, CUDA-only engines)."""
    body = step.recipe_body
    training = _as_mapping(body.get("training"))
    export_sec = _as_mapping(body.get("export"))
    sources = _step_sources(step, pipeline)

    declared_device_raw = training.get("device") or step.config.get("device")
    declared_device = (
        str(declared_device_raw).strip().lower() if declared_device_raw is not None else None
    )
    effective_kind = hw.kind if hw is not None and hw.kind is not None else declared_device
    host_label = hw.label if hw is not None else (declared_device or "unknown")

    engine_raw = training.get("engine") or step.config.get("engine")
    engine = str(engine_raw).strip().lower() if engine_raw is not None else None
    quantization_raw = body.get("quantization") or step.config.get("quantization")
    quantization = str(quantization_raw).strip().lower() if quantization_raw is not None else ""
    qat_scheme_raw = training.get("qat_scheme") or step.config.get("qat_scheme")
    qat_scheme = str(qat_scheme_raw).strip().lower() if qat_scheme_raw is not None else ""
    export_fmt = _export_format_of(step)
    quant_spec = _step_quant_spec(step)
    kv_quant_raw = (
        step.config.get("kv_quant")
        or export_sec.get("kv_quant")
        or body.get("kv_quant")
        or ""
    )
    kv_quant = str(kv_quant_raw).strip().lower()
    kernel_raw = step.config.get("kernel") or training.get("kernel") or ""
    kernel = str(kernel_raw).strip().lower()
    method_raw = step.config.get("method") or ""
    method = str(method_raw).strip().lower()

    tokens = {quantization, qat_scheme, export_fmt, quant_spec, kv_quant, kernel, method}

    # 1. NVFP4 / MXFP4 requires Blackwell CUDA compute capability >= 12.0
    uses_nvfp4 = any(
        tok and any(m in tok for m in ("nvfp4", "mxfp4")) for tok in tokens
    )
    if uses_nvfp4:
        unsupported = effective_kind in ("cpu", "mps") or (
            hw is not None
            and hw.kind == "cuda"
            and (
                hw.has_nvfp4 is False
                or (
                    hw.compute_capability is not None
                    and hw.compute_capability < (12, 0)
                    and hw.has_nvfp4 is not True
                )
            )
        )
        if unsupported:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="hardware_kernel_unsupported",
                    block_a="nvfp4",
                    block_b=f"hardware:{host_label}",
                    stage_ids=(step.step_id,),
                    message=(
                        f"NVFP4/MXFP4 kernels require a Blackwell NVIDIA GPU (compute "
                        f"capability 12.0+); target host is {host_label}."
                    ),
                    remedy=(
                        "Use portable int4/nf4/GGUF quantization on this device, or run on "
                        "a Blackwell GPU (compute capability 12.0+)."
                    ),
                )
            )

    # 2. FP8 requires Ada Lovelace / Hopper / Blackwell CUDA compute capability >= 8.9
    uses_fp8 = any(
        tok and any(m in tok for m in ("fp8", "float8", "e4m3")) for tok in tokens
    )
    if uses_fp8:
        unsupported = effective_kind in ("cpu", "mps") or (
            hw is not None
            and hw.kind == "cuda"
            and (
                hw.has_fp8 is False
                or (
                    hw.compute_capability is not None
                    and hw.compute_capability < (8, 9)
                    and hw.has_fp8 is not True
                )
            )
        )
        if unsupported:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="hardware_kernel_unsupported",
                    block_a="fp8",
                    block_b=f"hardware:{host_label}",
                    stage_ids=(step.step_id,),
                    message=(
                        f"FP8 kernels require an NVIDIA GPU with compute capability 8.9 or "
                        f"newer; target host is {host_label}."
                    ),
                    remedy=(
                        "Use bfloat16, q8_0, or int4/GGUF on this device, or run on an "
                        "NVIDIA GPU with compute capability 8.9+."
                    ),
                )
            )

    # 3. MLX engine / affine4 / MLX export requires Apple Silicon (mps)
    uses_mlx = engine == "mlx" or quantization == "affine4" or export_fmt == "mlx"
    if uses_mlx and effective_kind is not None and effective_kind != "mps":
        findings.append(
            CompatFinding(
                level="incompatible",
                code="hardware_kernel_unsupported",
                block_a="mlx",
                block_b=f"hardware:{host_label}",
                stage_ids=(step.step_id,),
                message=(
                    f"MLX execution/export requires an Apple Silicon Mac (mps); target host "
                    f"is {host_label}."
                ),
                remedy=(
                    "Run MLX steps on an Apple Silicon Mac, or switch to engine='actuator' "
                    "with nf4/GGUF on NVIDIA CUDA or CPU hosts."
                ),
            )
        )

    # 4. CUDA-only engine/quantization (nf4, unsloth) on non-CUDA host
    if effective_kind in ("cpu", "mps") and (quantization == "nf4" or engine == "unsloth"):
        bad_feature = "unsloth" if engine == "unsloth" else "nf4"
        remedy = (
            "On Apple Silicon, switch to engine='mlx' and quantization='affine4' (or standard LoRA)."
            if effective_kind == "mps"
            else "Disable nf4/unsloth on CPU, or run on an NVIDIA CUDA host."
        )
        findings.append(
            CompatFinding(
                level="incompatible",
                code="hardware_kernel_unsupported",
                block_a=bad_feature,
                block_b=f"hardware:{host_label}",
                stage_ids=(step.step_id,),
                message=(
                    f"CUDA-only setting {bad_feature!r} cannot run on {host_label}."
                ),
                remedy=remedy,
            )
        )

    # 5. CUDA-only harness GRPO / coopt weight step (MLX is allowed strictly for non-container
    # local harness-adapter / GRPO steps without harbor: / Docker / vLLM)
    transform = _as_mapping(body.get("transform"))
    is_harness_weight_rl = (
        step.kind == "harness_adapter"
        or (step.kind == "grpo" and bool(_step_harnesses(step, pipeline)))
        or (step.kind == "coopt" and _step_modifies_weights(step))
    )
    is_local_mlx_harness = is_local_mlx_harness_step(
        {"kind": step.kind, "config": step.config, "recipe": body},
        top_harness=pipeline.harness,
    )
    if is_harness_weight_rl and not is_local_mlx_harness and engine == "mlx":
        findings.append(
            CompatFinding(
                level="incompatible",
                code="mlx_harness_unsupported",
                block_a=step.kind,
                block_b="engine:mlx",
                stage_ids=(step.step_id,),
                message=(
                    f"Harness weight-training step {step.kind!r} cannot run on the MLX engine "
                    "with Harbor containers, co-optimization, or vLLM."
                ),
                remedy=(
                    "Use non-container local MLX harness_adapter on Apple Silicon, frozen-weight "
                    "harness_refine (gepa or skillopt) against a local MLX/Ollama/llama-server "
                    "endpoint, or train container harness RL on an NVIDIA CUDA host with "
                    "engine='actuator'."
                ),
            )
        )
    if is_harness_weight_rl and not is_local_mlx_harness and effective_kind in ("cpu", "mps"):
        findings.append(
            CompatFinding(
                level="incompatible",
                code="cuda_harness_grpo_requires_cuda",
                block_a=step.kind,
                block_b=f"hardware:{effective_kind}",
                stage_ids=(step.step_id,),
                message=(
                    f"Harness weight-training step {step.kind!r} requires an NVIDIA CUDA "
                    f"host for vLLM/CUDA GRPO; current host is {effective_kind}."
                ),
                remedy=(
                    "Run frozen-weight harness_refine (gepa or skillopt) against a local "
                    "server (llama-server, Ollama, or MLX server) or API on this machine, "
                    "use engine='mlx' with local non-container rollouts on Apple Silicon, "
                    "or run this recipe on an NVIDIA CUDA host for weight training."
                ),
            )
        )

    # 6. Multi-GPU distillation (mopd / async_distill) requires >= 2 CUDA GPUs (Rule 13)
    _, async_distill_flag = _first_present(sources, ("async_distill",))
    mode_val = str(step.config.get("mode") or training.get("mode") or "").strip().lower()
    trainer_val = str(step.config.get("trainer") or training.get("trainer") or "").strip().lower()
    vllm_mode_val = str(training.get("vllm_mode") or step.config.get("vllm_mode") or "").strip().lower()
    is_multi_gpu_distill = step.kind == "mopd" or (
        step.kind == "distill"
        and (
            async_distill_flag is True
            or mode_val in ("mopd", "async", "async_distill")
            or trainer_val in ("mopd", "async_distill", "asyncdistillationtrainer")
            or vllm_mode_val == "async"
        )
    )
    if is_multi_gpu_distill:
        step_trainer_args = _as_mapping(step.recipe_body.get("trainer_args"))
        ext_student_url = str(
            step_trainer_args.get("vllm_server_base_url")
            or step.config.get("vllm_server_base_url")
            or ""
        ).strip()
        has_teacher_urls = bool(
            transform.get("teacher_server_urls") or step.config.get("teacher_server_urls")
        )
        mopd_ext_or_partitioned = (
            (bool(ext_student_url) and has_teacher_urls)
            or bool(
                os.environ.get("ACTUATOR_TRAINING_STAGE")
                and os.environ.get("ACTUATOR_VLLM_SERVER")
            )
        )
        min_gpus = 1 if mopd_ext_or_partitioned else 2
        too_few_gpus = effective_kind in ("cpu", "mps") or (
            hw is not None
            and hw.kind == "cuda"
            and hw.gpu_count is not None
            and hw.gpu_count < min_gpus
        )
        if too_few_gpus:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="multi_gpu_distill_requires_two_gpus",
                    block_a="mopd" if step.kind == "mopd" else "async_distill",
                    block_b=f"hardware:{host_label}",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Multi-server on-policy distillation ({step.kind}) requires at "
                        f"least {min_gpus} NVIDIA CUDA GPU(s) for dedicated student and teacher "
                        f"rollout servers; target host is {host_label}."
                    ),
                    remedy=(
                        "Run on a host with 2 or more CUDA GPUs, or switch to single-GPU "
                        "off-policy distill."
                    ),
                )
            )

    # 7. Async / shared vLLM weight training requires >= 2 CUDA GPUs unless an external server URL is supplied
    exec_mode_val = str(
        step.config.get("execution_mode")
        or transform.get("execution_mode")
        or ""
    ).strip().lower()
    trainer_args = _as_mapping(body.get("trainer_args"))
    has_external_vllm = bool(
        training.get("vllm_server_base_url")
        or trainer_args.get("vllm_server_base_url")
        or step.config.get("vllm_server_base_url")
        or body.get("vllm_server_base_url")
        or os.environ.get("ACTUATOR_VLLM_SERVER")
    )
    needs_two_gpu_async = (
        not is_multi_gpu_distill
        and not has_external_vllm
        and (exec_mode_val == "shared_vllm_async" or vllm_mode_val == "async")
    )
    if (
        needs_two_gpu_async
        and hw is not None
        and hw.kind == "cuda"
        and hw.gpu_count is not None
        and hw.gpu_count < 2
    ):
        findings.append(
            CompatFinding(
                level="incompatible",
                code="async_vllm_requires_two_gpus",
                block_a=exec_mode_val or "vllm_mode:async",
                block_b=f"hardware:{host_label}",
                stage_ids=(step.step_id,),
                message=(
                    f"Step {step.step_id!r} ({step.kind}) requests "
                    f"{exec_mode_val or 'vllm_mode: async'} without an external "
                    f"vllm_server_base_url, which requires at least 2 NVIDIA CUDA GPUs "
                    f"(1 dedicated vLLM GPU + >=1 trainer GPU); target host has {hw.gpu_count} GPU."
                ),
                remedy=(
                    "Switch to execution_mode: sleep_wake_1gpu with vllm_mode: server "
                    "(e.g. harness/harness-adapter-local-1gpu) on 1 GPU, provide an external "
                    "vllm_server_base_url, or run on a host with 2+ CUDA GPUs."
                ),
            )
        )


def _check_chunked_kl_fallback(
    step: _StepView,
    pipeline: _PipelineView,
    hw: _HardwareInfo | None,
    findings: list[CompatFinding],
) -> None:
    """Check whether Chunked Fused Adaptive KL must degrade to eager preservation anchor."""
    body = step.recipe_body
    training = _as_mapping(body.get("training"))
    trainer_args = _as_mapping(body.get("trainer_args"))
    engine_args = _as_mapping(body.get("engine_args"))
    control = _as_mapping(body.get("control") or step.config.get("control"))

    # Respect explicit opt-out
    if (
        step.config.get("chunked_kl") is False
        or training.get("chunked_kl") is False
        or engine_args.get("chunked_kl") is False
    ):
        return

    explicit_chunked = bool(
        step.config.get("chunked_kl") is True
        or step.config.get("fused_kl") is True
        or training.get("chunked_kl") is True
        or engine_args.get("chunked_kl") is True
        or control.get("chunked_kl") is True
        or control.get("fused_kl") is True
    )

    kl_enabled_via_control = False
    if control and control.get("enabled") is not False:
        preserve = _as_mapping(control.get("preserve") or control.get("preserve_kl"))
        adaptive = _as_mapping(control.get("adaptive_kl"))
        coef = _as_float(
            preserve.get("kl_coef") if "kl_coef" in preserve else preserve.get("beta")
        )
        if (coef is not None and coef > 0.0) or bool(adaptive):
            kl_enabled_via_control = True

    if not explicit_chunked and not kl_enabled_via_control:
        return

    reasons: list[str] = []
    declared_device = str(training.get("device") or step.config.get("device") or "").strip().lower()
    effective_kind = hw.kind if hw is not None and hw.kind is not None else (declared_device or None)
    if effective_kind == "cpu":
        reasons.append("CPU device")
    elif effective_kind == "mps":
        reasons.append("MPS (Apple Silicon) device")

    dtype = str(training.get("dtype") or step.config.get("dtype") or "").strip().lower()
    if dtype in ("float16", "fp16") or trainer_args.get("fp16") is True:
        reasons.append("fp16 GradScaler")

    # Full-weight trainable lm_head check
    lora_val = body.get("lora") if "lora" in body else step.config.get("lora")
    lora_args = _as_mapping(body.get("lora_args") or step.config.get("lora_args"))
    mts = _normalize_modules_to_save(lora_args) or _normalize_modules_to_save(step.config)
    has_recipe_spec = bool(body.get("transform") or body.get("training") or "lora" in body)
    trainable_lm_head = bool(
        step.config.get("trainable_lm_head") is True
        or training.get("trainable_lm_head") is True
        or "lm_head" in mts
        or (step.kind in _TRAINING_KINDS and lora_val is None and has_recipe_spec)
    )
    if trainable_lm_head:
        reasons.append("trainable lm_head")

    if reasons:
        findings.append(
            CompatFinding(
                level="degraded",
                code="chunked_kl_eager_fallback",
                block_a="chunked_kl",
                block_b=", ".join(reasons),
                stage_ids=(step.step_id,),
                message=(
                    f"Chunked fused adaptive KL cannot run with {', '.join(reasons)}; "
                    "falling back safely to eager PreservationAnchor with higher VRAM "
                    "usage (KL anchoring stays active)."
                ),
                remedy=(
                    "Use CUDA with bfloat16 and LoRA (frozen lm_head) to enable chunked "
                    "fused KL, or accept the eager fallback."
                ),
                overridable=True,
                spec_label="Degraded (Safe Fallback)",
            )
        )


def _check_sub4bit_qat_and_ptq(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[CompatFinding],
) -> None:
    """Validate sub-4-bit QAT <-> export grid pairing and sub-3-bit uniform PTQ caveats."""
    qat_grid: tuple[str, float, str] | None = None  # (step_id, bits, label)
    has_any_qat = False

    for step in enabled_steps:
        body = step.recipe_body
        training = _as_mapping(body.get("training"))
        qat_scheme = str(
            training.get("qat_scheme") or step.config.get("qat_scheme") or ""
        ).strip().lower()
        bits = _step_bits(step)

        if step.kind == "qat" or bool(qat_scheme):
            has_any_qat = True
            if (bits is not None and math.isclose(bits, 1.58, abs_tol=0.05)) or any(
                tok in qat_scheme for tok in ("1.58", "tq1", "tq2", "bitnet")
            ):
                qat_grid = (step.step_id, 1.58, qat_scheme or "1.58-bit")
            elif (bits is not None and math.isclose(bits, 2.0, abs_tol=0.05)) or any(
                tok in qat_scheme for tok in ("2bit", "2-bit", "int2", "iq2", "q2_k")
            ):
                qat_grid = (step.step_id, 2.0, qat_scheme or "2-bit")

    for step in enabled_steps:
        if not _step_has_ptq_export(step):
            continue
        body = step.recipe_body
        export_sec = _as_mapping(body.get("export"))
        quant_spec = _step_quant_spec(step)
        export_fmt = _export_format_of(step)
        export_bits = _step_bits(step) if step.kind in ("quantize", "export") else _as_float(
            export_sec.get("bits")
        )

        # 1. Sub-4-bit QAT <-> export grid pairing
        if qat_grid is not None and (quant_spec or export_bits is not None or export_fmt == "mlx"):
            qat_step_id, qat_bits, qat_label = qat_grid
            combined = f"{export_fmt}:{quant_spec}" if quant_spec else export_fmt
            if math.isclose(qat_bits, 1.58, abs_tol=0.05):
                matched = (
                    quant_spec.startswith(("tq1", "tq2", "1.58"))
                    or (export_fmt == "mlx" and (export_bits == 2.0 or "2bit" in quant_spec))
                    or (export_bits is not None and export_bits <= 2.0)
                )
                expected_hint = "tq2_0, tq1_0, or mlx 2-bit"
            else:
                matched = (
                    quant_spec.startswith(("tq2", "iq2", "q2_", "2bit", "2-bit", "int2"))
                    or (export_fmt == "mlx" and (export_bits == 2.0 or "2bit" in quant_spec))
                    or (export_bits is not None and math.isclose(export_bits, 2.0, abs_tol=0.05))
                )
                expected_hint = "tq2_0, iq2_*, q2_k, or mlx 2-bit"

            if not matched and (quant_spec or export_bits is not None):
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="sub4bit_qat_export_grid_mismatch",
                        block_a="qat",
                        block_b=step.kind if step.kind in ("quantize", "export") else "export",
                        stage_ids=(qat_step_id, step.step_id)
                        if qat_step_id != step.step_id
                        else (step.step_id,),
                        message=(
                            f"Sub-4-bit recovery QAT ({qat_label}) is paired with mismatched "
                            f"export format/grid {combined or f'{export_bits:g}-bit'!r}."
                        ),
                        remedy=(
                            f"Match the export grid to the trained QAT grid ({expected_hint}) "
                            "instead of requantizing onto a mismatched format."
                        ),
                        overridable=True,
                        spec_label="Paired",
                    )
                )
            elif matched:
                findings.append(
                    CompatFinding(
                        level="compatible",
                        code="sub4bit_qat_export_grid_matched",
                        block_a="qat",
                        block_b=step.kind if step.kind in ("quantize", "export") else "export",
                        stage_ids=(qat_step_id, step.step_id)
                        if qat_step_id != step.step_id
                        else (step.step_id,),
                        message=(
                            f"Sub-4-bit QAT ({qat_label}) matches target export grid "
                            f"{combined or f'{export_bits:g}-bit'!r}."
                        ),
                        spec_label="Paired",
                    )
                )

        # 2. Sub-3-bit uniform PTQ without imatrix / calibration / recovery QAT
        is_sub3_ptq = (
            quant_spec.startswith(("iq2", "iq1", "tq", "q2_"))
            or quant_spec in ("2bit", "2-bit", "int2", "1.58bit", "1.58-bit")
            or (export_bits is not None and export_bits < 3.0)
        )
        if is_sub3_ptq:
            has_calibration = bool(
                step.config.get("imatrix")
                or export_sec.get("imatrix")
                or body.get("imatrix")
                or step.config.get("calibration_mode")
                or export_sec.get("calibration_mode")
                or step.config.get("target_vram")
                or export_sec.get("target_vram")
                or step.config.get("from_qat")
                or step.config.get("recovery_qat")
                or has_any_qat
            )
            if not has_calibration:
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="sub3bit_ptq_without_calibration",
                        block_a=step.kind if step.kind in ("quantize", "export") else "export",
                        block_b="imatrix",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Sub-3-bit uniform PTQ ({quant_spec or f'{export_bits:g}-bit'}) "
                            "without --imatrix calibration or recovery QAT degrades "
                            "multi-turn agent and reasoning quality."
                        ),
                        remedy=(
                            "Add --imatrix --calibration-mode assistant-only, use "
                            "--target-vram mixed-precision export, or run sub-4-bit "
                            "recovery QAT first."
                        ),
                        overridable=True,
                        spec_label="Degraded (Caveat)",
                    )
                )


def _synthesize_pipeline_adapters(
    compose_step: _StepView,
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
) -> list[dict[str, Any]]:
    """Build adapter metadata dicts from explicit config or referenced earlier pipeline steps."""
    raw_adapters = compose_step.config.get("adapters")
    if (
        isinstance(raw_adapters, Sequence)
        and not isinstance(raw_adapters, (str, bytes))
        and all(isinstance(x, Mapping) for x in raw_adapters)
        and len(raw_adapters) > 0
    ):
        return [dict(x) for x in raw_adapters]

    by_id = {s.step_id: s for s in enabled_steps}
    inferred: list[dict[str, Any]] = []
    for key, ref in compose_step.inputs.items():
        from_id: str | None = None
        if isinstance(ref, StageArtifactRef):
            from_id = ref.from_step
        elif isinstance(ref, Mapping) and ref.get("from_step"):
            from_id = str(ref["from_step"])
        if from_id and from_id in by_id:
            src = by_id[from_id]
            body = src.recipe_body
            lora = _as_mapping(body.get("lora"))
            lora_args = _as_mapping(body.get("lora_args"))
            training = _as_mapping(body.get("training"))
            entry: dict[str, Any] = {
                "name": f"{key}:{src.step_id}",
                "base_model": _step_model(src, pipeline),
                "acl_scope": _effective_step_acl(src, pipeline) or "org",
                "r": lora.get("r", 16),
                "use_rslora": bool(lora_args.get("use_rslora") or src.config.get("use_rslora")),
                "rslora_rescaled": bool(
                    lora_args.get("rslora_rescaled") or src.config.get("rslora_rescaled")
                ),
                "use_dora": bool(lora_args.get("use_dora") or src.config.get("use_dora")),
                "modules_to_save": lora_args.get("modules_to_save")
                or src.config.get("modules_to_save"),
            }
            if body.get("quantization") is not None:
                entry["quantization"] = body.get("quantization")
            elif training.get("dtype") is not None:
                entry["dtype"] = training.get("dtype")
            elif src.config.get("quantization") is not None:
                entry["quantization"] = src.config.get("quantization")
            elif src.config.get("dtype") is not None:
                entry["dtype"] = src.config.get("dtype")
            inferred.append(entry)
    return inferred


# ---------------------------------------------------------------------------
# Public API 3: Unified recipe compatibility validator
# ---------------------------------------------------------------------------


_HARNESS_ROLLOUT_KINDS: frozenset[str] = frozenset(
    {"qualify", "harness_refine", "coopt", "eval_harness", "harness_adapter"}
)


def _harness_task_set_specs(
    enabled_steps: Sequence[_StepView], pipeline: _PipelineView
) -> tuple[dict[str, list[str]], set[str]]:
    """``({task_set: [step ids]}, {task sets a qualify step splits})`` for harness rollouts.

    Only recipes that run external-harness rollouts count: the native ``harbor:`` GRPO route
    (no harness) runs its own containers and is left alone.
    """
    uses_rollouts = any(
        s.kind in _HARNESS_ROLLOUT_KINDS
        or (s.kind in _ON_POLICY_RL_KINDS and _step_explicit_harness(s, pipeline))
        for s in enabled_steps
    )
    if not uses_rollouts:
        return {}, set()
    specs: dict[str, list[str]] = {}
    qualified: set[str] = set()
    for step in enabled_steps:
        if step.kind == "task_synth":
            continue
        found: list[str] = []
        if step.kind in _VERIFIER_PREP_KINDS:
            raw = str(step.config.get("dataset") or "").strip()
            if (
                raw
                and raw not in _DYNAMIC_DATASET_PLACEHOLDERS
                and not raw.startswith(("vf:", "env:"))
            ):
                found.append(raw if raw.startswith("harbor:") else f"harbor:{raw}")
                if step.kind == "qualify":
                    qualified.add(found[-1])
        transform = _as_mapping(step.recipe_body.get("transform"))
        for key in ("environment", "dataset"):
            raw = str(transform.get(key) or step.config.get(key) or "").strip()
            if raw.startswith("harbor:") and raw not in _DYNAMIC_DATASET_PLACEHOLDERS:
                found.append(raw)
        for spec in dict.fromkeys(found):
            specs.setdefault(spec, []).append(step.step_id)
    return specs, qualified


def _check_harness_task_sets(
    enabled_steps: Sequence[_StepView],
    pipeline: _PipelineView,
    findings: list[CompatFinding],
) -> None:
    """Note tasks that declare internet access (they are left out) and refuse a task set with
    too few tasks left to run or to split (reads task.toml files only)."""
    from actuator.errors import ActuatorRefusal
    from actuator.harness.qualify import MIN_SPLIT_FAMILIES, describe_family_key
    from actuator.harness.task_sets import OFFLINE_TASK_SET, scan_harbor_task_set

    specs, qualified = _harness_task_set_specs(enabled_steps, pipeline)
    for spec, step_ids in specs.items():
        try:
            scan = scan_harbor_task_set(spec)
        except ActuatorRefusal as exc:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="task_set_unreadable",
                    block_a="harness",
                    block_b="dataset",
                    stage_ids=tuple(step_ids),
                    message=str(exc),
                    remedy="Check the task set name and revision, and that this computer can reach it.",
                )
            )
            continue
        offline_remedy = (
            "Use a task set whose tasks run offline (task.toml [environment] "
            f'network_mode = "no-network"), such as {OFFLINE_TASK_SET}.'
        )
        if scan.internet_tasks:
            task_id, reason = scan.internet_tasks[0]
            count = len(scan.internet_tasks)
            if scan.offline_count == 0:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="task_set_needs_internet",
                        block_a="harness",
                        block_b="dataset",
                        stage_ids=tuple(step_ids),
                        message=(
                            f"Task set {spec!r} cannot run here: all {scan.n_tasks} of its tasks "
                            f"declare internet access (task {task_id!r}: {reason}), and harness "
                            "rollouts run every task with no internet access, on purpose: the "
                            "agent reaches only the model, through Actuator's relay, and nothing "
                            "on this computer."
                        ),
                        remedy=offline_remedy,
                    )
                )
                continue
            findings.append(
                CompatFinding(
                    level="degraded",
                    code="task_set_internet_tasks_left_out",
                    block_a="harness",
                    block_b="dataset",
                    stage_ids=tuple(step_ids),
                    message=(
                        f"{count} of the {scan.n_tasks} tasks in {spec!r} declare internet access "
                        f"(task {task_id!r}: {reason}) and are left out, because harness rollouts "
                        "run every task with no internet access (the agent reaches only the model, "
                        f"through Actuator's relay); {scan.offline_count} tasks remain."
                    ),
                    remedy=(
                        "Nothing to do if the remaining tasks are enough. This check reads only "
                        "what each task.toml declares; a task that declares no network but still "
                        "downloads something fails its reference check in verifier hygiene and "
                        "is set aside there."
                    ),
                )
            )
        if spec in qualified and scan.n_families < MIN_SPLIT_FAMILIES:
            left = " that do not need the internet" if scan.internet_tasks else ""
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="too_few_task_families",
                    block_a="qualify",
                    block_b="dataset",
                    stage_ids=tuple(step_ids),
                    message=(
                        f"Task set {spec!r} has {scan.offline_count} tasks{left} in only "
                        f"{scan.n_families} famil{'y' if scan.n_families == 1 else 'ies'} "
                        f"(grouped by {describe_family_key(scan.family_key)}), so qualification "
                        "cannot split it into separate train, dev, and untouched test sets."
                    ),
                    remedy=(
                        f"Use a task set with at least {MIN_SPLIT_FAMILIES} task families, or "
                        "label each task's family in task.toml ([metadata] family = ...)."
                        + (f" {offline_remedy}" if scan.internet_tasks else "")
                    ),
                )
            )


def _check_shared_backbone_and_init_adapter(
    step: _StepView,
    pipeline: _PipelineView,
    findings: list[CompatFinding],
) -> None:
    """Validate ``lora.targets: shared-backbone`` and ``transform.init_adapter_path`` rules."""
    from actuator.recipes.memory import is_shared_backbone_targets
    from actuator.recipes.schema import INIT_ADAPTER_ALLOWED_KINDS

    body = step.recipe_body
    transform = _as_mapping(body.get("transform"))
    training = _as_mapping(body.get("training"))
    lora_raw = body.get("lora") if "lora" in body else step.config.get("lora")
    lora_cfg = _as_mapping(lora_raw)
    sources = _step_sources(step, pipeline)

    _, raw_engine = _first_present(sources, ("engine",))
    engine = str(raw_engine).strip().lower() if isinstance(raw_engine, str) and raw_engine.strip() else ""
    _, raw_moe_router = _first_present(sources, ("moe_router",))
    moe_router = (
        str(raw_moe_router).strip().lower()
        if isinstance(raw_moe_router, str) and raw_moe_router.strip()
        else ""
    )

    lora_targets = lora_cfg.get("targets")
    if lora_targets is None:
        _, lora_targets = _first_present(sources, ("lora_targets",))

    if is_shared_backbone_targets(lora_targets):
        if engine == "unsloth":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="shared_backbone_unsloth_unsupported",
                    block_a="lora.targets:shared-backbone",
                    block_b="engine:unsloth",
                    stage_ids=(step.step_id,),
                    message=(
                        "lora.targets: 'shared-backbone' is not supported on training.engine: "
                        "unsloth because Unsloth adapts routed MoE experts via leaf-name matching."
                    ),
                    remedy="Use training.engine: actuator or trl for shared-backbone MoE LoRA.",
                )
            )
        elif engine == "mlx":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="shared_backbone_mlx_unsupported",
                    block_a="lora.targets:shared-backbone",
                    block_b="engine:mlx",
                    stage_ids=(step.step_id,),
                    message=(
                        "lora.targets: 'shared-backbone' is not supported on training.engine: mlx "
                        "(mlx-lm adapts all-linear layers)."
                    ),
                    remedy="Use training.engine: actuator or trl, or switch lora.targets to all-linear on MLX.",
                )
            )
        if moe_router == "train":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="shared_backbone_moe_router_conflict",
                    block_a="lora.targets:shared-backbone",
                    block_b="moe_router:train",
                    stage_ids=(step.step_id,),
                    message=(
                        "lora.targets: 'shared-backbone' freezes MoE routers across all methods "
                        "and cannot combine with training.moe_router: train."
                    ),
                    remedy="Remove training.moe_router: train (or switch lora.targets to all-linear).",
                )
            )

    init_adapter = (
        step.config.get("init_adapter_path")
        if step.config.get("init_adapter_path") is not None
        else transform.get("init_adapter_path")
    )
    if init_adapter is None:
        _, init_adapter = _first_present(sources, ("init_adapter_path",))

    tmk = (
        step.config.get("teacher_model_kind")
        if step.config.get("teacher_model_kind") is not None
        else transform.get("teacher_model_kind")
    )
    if isinstance(tmk, str) and tmk.strip().lower() == "init_adapter" and not init_adapter:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="teacher_init_adapter_missing_path",
                block_a="teacher_model_kind:init_adapter",
                block_b="init_adapter_path",
                stage_ids=(step.step_id,),
                message=(
                    "transform.teacher_model_kind: 'init_adapter' requires "
                    "transform.init_adapter_path to be set."
                ),
                remedy="Set transform.init_adapter_path to a Stage-1 adapter directory or use teacher_model_kind: ema.",
            )
        )

    if init_adapter:
        if step.kind and step.kind not in INIT_ADAPTER_ALLOWED_KINDS:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="init_adapter_kind_unsupported",
                    block_a=step.kind,
                    block_b="init_adapter_path",
                    stage_ids=(step.step_id,),
                    message=(
                        f"transform.init_adapter_path is not supported on {step.kind!r}; "
                        f"supported kinds: {', '.join(sorted(INIT_ADAPTER_ALLOWED_KINDS))}."
                    ),
                    remedy="Remove init_adapter_path or run on a supported LoRA post-training stage.",
                )
            )
        if engine == "unsloth":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="init_adapter_unsloth_unsupported",
                    block_a="init_adapter_path",
                    block_b="engine:unsloth",
                    stage_ids=(step.step_id,),
                    message=(
                        "transform.init_adapter_path is not supported on training.engine: unsloth."
                    ),
                    remedy="Use training.engine: actuator or trl for zero-merge adapter chaining.",
                )
            )
        elif engine == "mlx":
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="init_adapter_mlx_unsupported",
                    block_a="init_adapter_path",
                    block_b="engine:mlx",
                    stage_ids=(step.step_id,),
                    message=(
                        "transform.init_adapter_path is not supported on training.engine: mlx."
                    ),
                    remedy="Use training.engine: actuator or trl for zero-merge adapter chaining.",
                )
            )
        lora_explicitly_disabled = (
            ("lora" in body and body.get("lora") is None)
            or step.config.get("lora") is False
            or training.get("full_finetuning") is True
        )
        if lora_explicitly_disabled:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="init_adapter_requires_lora",
                    block_a="init_adapter_path",
                    block_b="full_finetuning",
                    stage_ids=(step.step_id,),
                    message=(
                        "transform.init_adapter_path continues an existing PEFT LoRA adapter "
                        "and cannot run with LoRA disabled."
                    ),
                    remedy="Enable a lora: block matching the Stage-1 adapter.",
                )
            )


def check_compatibility(
    recipe: Any,
    *,
    hardware: Any = None,
    model_traits: Any = None,
    strict_unshipped: bool = True,
    has_reflection_lm: bool = False,
    check_task_sets: bool = False,
    export_mode: str | None = None,
) -> CompatReport:
    """Validate cross-block compatibility, canonical ordering, hardware, traits, and ACLs.

    Never mutates ``recipe``, ``hardware``, or ``model_traits``. Accepts a
    :class:`~actuator.recipes.stages.PipelineRecipe`, an
    :class:`~actuator.recipes.schema.ApplianceRecipe`, or a raw recipe mapping.

    ``check_task_sets=True`` also reads the ``task.toml`` files (only those) of every
    Harbor task set that external-harness rollouts will use: tasks that declare internet
    access are noted as left out, and a task set is refused when none of its tasks is left or
    qualification cannot split what is left into train / dev / untouched test families. Off by
    default: it reads files or the Hub (or the local copy of a Hub task set when offline).
    """
    pipeline = _normalize_recipe(recipe)
    hw = _normalize_hardware(hardware)
    findings: list[CompatFinding] = []

    enabled_steps = tuple(s for s in pipeline.steps if s.enabled)
    if not enabled_steps:
        findings.append(
            CompatFinding(
                level="incompatible",
                code="empty_pipeline",
                block_a="pipeline",
                block_b="steps",
                message="Recipe has no enabled steps to execute.",
                remedy="Enable at least one step in the pipeline.",
            )
        )
        return CompatReport(findings=tuple(findings))

    # Validate top-level ACL scope syntax if declared.
    if pipeline.acl_scope is not None:
        try:
            validate_acl_scope(pipeline.acl_scope)
        except ValueError as exc:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="invalid_acl_scope",
                    block_a="pipeline",
                    block_b="acl_scope",
                    message=str(exc),
                    remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                )
            )

    # Rule 0: CLI/caller top-level export_mode override against multi-step or cartridge pipelines.
    if export_mode is not None and str(export_mode).strip():
        from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

        eff_export = str(export_mode).strip().lower()
        sp_steps = [s for s in enabled_steps if s.kind in ("cartridge", "soft_prompt_compose")]
        if sp_steps and unsupported_cartridge_export_targets(eff_export):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="cartridge_unsupported_target",
                    block_a="cartridge_bundle",
                    block_b=f"export:{eff_export}",
                    stage_ids=tuple(s.step_id for s in sp_steps),
                    message=(
                        f"Export target {eff_export!r} is unsupported for soft-prompt cartridge "
                        "pipelines (`cartridge` / `soft_prompt_compose`); soft-prompt cartridges "
                        "support Hugging Face inputs_embeds serving only (not GGUF, Ollama, MLX, "
                        "vLLM, TorchAO, adapter, or merged checkpoints)."
                    ),
                    remedy=(
                        "Omit `--export` (or use `bundle`) and load the delivered `cartridge_bundle` "
                        "via `actuator.load_cartridge(...)`."
                    ),
                )
            )
        elif pipeline.is_multi_step and not sp_steps:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="pipeline_export_flag_unsupported",
                    block_a="pipeline",
                    block_b=f"export:{eff_export}",
                    message=(
                        f"Top-level `--export {eff_export}` is not supported on multi-step "
                        "`steps:` pipeline recipes; declare an explicit `export` step in the "
                        "pipeline YAML instead."
                    ),
                    remedy="Remove `--export` and configure an `export` step inside the pipeline.",
                )
            )

    # Rule 1: Unshipped block refusal when strict_unshipped=True.
    if strict_unshipped:
        for step in enabled_steps:
            if step.kind in UNSHIPPED_BLOCK_KINDS:
                if not pipeline.is_multi_step and step.kind == "circuit_breaker":
                    continue
                status_label, alt_remedy = UNSHIPPED_BLOCK_KINDS[step.kind]
                if status_label == "stages_or_cli":
                    msg = (
                        f"Block {step.kind!r} (step {step.step_id!r}) is not yet supported inside "
                        f"`steps:` agent-harness pipelines; run it via a `stages:` pipeline or "
                        f"standalone CLI command."
                    )
                else:
                    msg = (
                        f"Block {step.kind!r} (step {step.step_id!r}) is planned for an "
                        f"{status_label} and is not available in the current release."
                    )
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="stage_not_available",
                        block_a=step.kind,
                        block_b="runtime",
                        stage_ids=(step.step_id,),
                        message=msg,
                        remedy=alt_remedy,
                    )
                )

    # Rule 2: Canonical stage ordering (0..7).
    if pipeline.is_multi_step or len(enabled_steps) > 1:
        _check_canonical_ordering(enabled_steps, findings)

    # Rule 2b: "$task_synth", "$acl_filter", "$company_brain", "$company_brain_skills",
    # "$swarm_rollout", and "$swarm_filter" require earlier enabled producers.
    seen_task_synth = False
    seen_acl_filter = False
    seen_company_brain = False
    seen_swarm_rollout = False
    seen_swarm_filter = False
    latest_company_brain_mode: str | None = None
    swarm_rollout_positions: dict[str, int] = {
        s.step_id: idx for idx, s in enumerate(enabled_steps) if s.kind == "swarm_rollout"
    }
    for idx, step in enumerate(enabled_steps):
        if step.kind == "task_synth":
            seen_task_synth = True
        if _step_uses_task_synth_placeholder(step) and not seen_task_synth:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="task_synth_order",
                    block_a=step.kind or "step",
                    block_b="task_synth",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Step {step.step_id!r} ({step.kind}) references '$task_synth', "
                        "which requires an earlier enabled task_synth step in the pipeline."
                    ),
                    remedy=(
                        "Add an enabled task_synth step before this step, or point dataset/"
                        "environment at an existing harbor: task set."
                    ),
                )
            )
        if _step_uses_acl_filter_placeholder(step) and not seen_acl_filter:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="acl_filter_order",
                    block_a=step.kind or "step",
                    block_b="acl_filter",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Step {step.step_id!r} ({step.kind}) references '$acl_filter', "
                        "which requires an earlier enabled acl_filter step in the pipeline."
                    ),
                    remedy=(
                        "Add an enabled acl_filter step before this step, or point dataset "
                        "at a local JSONL file."
                    ),
                )
            )
        if _step_uses_company_brain_placeholder(step) and not seen_company_brain:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="company_brain_order",
                    block_a=step.kind or "step",
                    block_b="company_brain",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Step {step.step_id!r} ({step.kind}) references '$company_brain', "
                        "which requires an earlier enabled company_brain step in the pipeline."
                    ),
                    remedy=(
                        "Add an enabled company_brain step before this step, or point dataset "
                        "at an exported consolidation_rows.jsonl file."
                    ),
                )
            )
        if _step_uses_company_brain_skills_placeholder(step):
            if not seen_company_brain:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="company_brain_skills_order",
                        block_a=step.kind or "step",
                        block_b="company_brain",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) requires skill cards from "
                            "'$company_brain_skills', which needs an earlier enabled company_brain "
                            "step in the pipeline."
                        ),
                        remedy=(
                            "Add an enabled company_brain step (mode: brightendata) before this "
                            "step, or point skald_skill_cards_dir at a local directory."
                        ),
                    )
                )
            elif latest_company_brain_mode == "vtr":
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="company_brain_skills_unavailable_in_vtr",
                        block_a=step.kind or "step",
                        block_b="company_brain:vtr",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) requests '$company_brain_skills', "
                            "but the preceding company_brain step runs mode='vtr' which removes "
                            "skill_cards/ instead of exporting them."
                        ),
                        remedy=(
                            "Switch the company_brain step to mode='brightendata' to emit "
                            "skill_cards/, or disable SKALD."
                        ),
                    )
                )
        if _step_uses_swarm_filter_placeholder(step) and not seen_swarm_filter:
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="swarm_filter_order",
                    block_a=step.kind or "step",
                    block_b="swarm_filter",
                    stage_ids=(step.step_id,),
                    message=(
                        f"Step {step.step_id!r} ({step.kind}) references '$swarm_filter', "
                        "which requires an earlier enabled swarm_filter step in the pipeline."
                    ),
                    remedy=(
                        "Add an enabled swarm_filter step before this step, or point dataset "
                        "at a local swarm traces JSONL file."
                    ),
                )
            )
        if step.kind == "swarm_filter":
            raw_in = str(step.config.get("input") or step.config.get("rollouts") or "").strip()
            uses_rollout_placeholder = raw_in == _SWARM_ROLLOUT_PLACEHOLDER
            refs_later_rollout = False
            for ref in step.inputs.values():
                from actuator.recipes.stages import parse_step_input_ref

                parsed_ref = parse_step_input_ref(ref, known_step_ids=set(swarm_rollout_positions))
                if (
                    parsed_ref is not None
                    and parsed_ref[0] == "step"
                    and parsed_ref[1] in swarm_rollout_positions
                    and swarm_rollout_positions[parsed_ref[1]] >= idx
                ):
                    refs_later_rollout = True
            has_later_rollout_implicit = (
                not seen_swarm_rollout
                and not raw_in
                and any(pos > idx for pos in swarm_rollout_positions.values())
            )
            if (uses_rollout_placeholder and not seen_swarm_rollout) or refs_later_rollout or has_later_rollout_implicit:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="swarm_rollout_order",
                        block_a="swarm_filter",
                        block_b="swarm_rollout",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} (swarm_filter) requires an earlier enabled "
                            "swarm_rollout step when consuming pipeline rollouts."
                        ),
                        remedy=(
                            "Place swarm_rollout before swarm_filter, or set config.input to an "
                            "existing local rollouts.jsonl file."
                        ),
                        spec_label="Ordered",
                    )
                )
        if step.kind == "acl_filter":
            seen_acl_filter = True
        if step.kind == "company_brain":
            seen_company_brain = True
            latest_company_brain_mode = str(step.config.get("mode") or "brightendata").strip().lower()
        if step.kind == "swarm_rollout":
            seen_swarm_rollout = True
        if step.kind == "swarm_filter":
            seen_swarm_filter = True

    # Rule 2c: Swarm rollout/eval disjoint split guard (prevent silent train-on-test leakage).
    run_section = pipeline.root_doc.get("run") if isinstance(pipeline.root_doc.get("run"), Mapping) else {}
    default_pipeline_seed = _as_int(run_section.get("seed")) if run_section else None
    if default_pipeline_seed is None:
        default_pipeline_seed = 42

    def _swarm_task_source_norm(step: _StepView) -> str:
        raw = str(
            step.config.get("tasks")
            or step.config.get("dataset")
            or step.config.get("source")
            or ""
        ).strip()
        if not raw:
            return ""
        if raw.startswith(("env:", "vf:", "harbor:", "openenv:")):
            return raw
        try:
            return str(Path(raw).expanduser().resolve())
        except OSError:
            return raw

    def _swarm_split_params(step: _StepView) -> tuple[str | None, int, float, int | None, int | None]:
        raw_split = step.config.get("split")
        split_val = str(raw_split).strip().lower() if raw_split is not None and str(raw_split).strip() else None
        seed_val = _as_int(step.config.get("seed"))
        if seed_val is None:
            seed_val = default_pipeline_seed
        ef_raw = _as_float(step.config.get("eval_fraction"))
        ef_val = 0.3 if ef_raw is None else ef_raw
        tr_val = _as_int(step.config.get("train_tasks"))
        ev_val = _as_int(step.config.get("eval_tasks"))
        return split_val, seed_val, ef_val, tr_val, ev_val

    swarm_rollout_steps: list[_StepView] = []
    for step in enabled_steps:
        if step.kind in ("swarm_rollout", "eval_swarm"):
            split_val, _seed, _ef, _tr, _ev = _swarm_split_params(step)
            if split_val is not None and split_val not in ("train", "eval"):
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="swarm_invalid_split",
                        block_a=step.kind,
                        block_b="split",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) has invalid split={split_val!r}; "
                            "expected 'train' or 'eval'."
                        ),
                        remedy="Set config.split to 'train' on swarm_rollout and 'eval' on eval_swarm.",
                    )
                )
        if step.kind == "swarm_rollout":
            swarm_rollout_steps.append(step)
        elif step.kind == "eval_swarm":
            eval_src = _swarm_task_source_norm(step)
            if not eval_src:
                continue
            eval_split, eval_seed, eval_ef, eval_tr, eval_ev = _swarm_split_params(step)
            for r_step in swarm_rollout_steps:
                roll_src = _swarm_task_source_norm(r_step)
                if not roll_src or roll_src != eval_src:
                    continue
                roll_split, roll_seed, roll_ef, roll_tr, roll_ev = _swarm_split_params(r_step)
                disjoint_ok = (
                    roll_split == "train"
                    and eval_split == "eval"
                    and roll_seed == eval_seed
                    and abs(roll_ef - eval_ef) <= 1e-9
                    and roll_tr == eval_tr
                    and roll_ev == eval_ev
                )
                if not disjoint_ok:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="swarm_eval_train_leakage",
                            block_a="eval_swarm",
                            block_b="swarm_rollout",
                            stage_ids=(step.step_id, r_step.step_id),
                            message=(
                                f"Step {step.step_id!r} (eval_swarm) and step {r_step.step_id!r} "
                                f"(swarm_rollout) target the same tasks source ({eval_src!r}) "
                                "without matching disjoint split: 'train' / split: 'eval' settings "
                                "(train-on-test leakage)."
                            ),
                            remedy=(
                                "Set split: train on swarm_rollout and split: eval on eval_swarm "
                                "with identical seed, eval_fraction, train_tasks, and eval_tasks — "
                                "or point eval_swarm.config.tasks at a separate held-out .jsonl file."
                            ),
                        )
                    )

    if check_task_sets:
        _check_harness_task_sets(enabled_steps, pipeline, findings)

    # Collect pipeline-wide context for cross-step rules.
    enabled_kinds = {s.kind for s in enabled_steps}
    has_harness_opt = bool(enabled_kinds & {"harness_refine", "coopt"})
    has_judge_group_step = "judge_group" in enabled_kinds
    verdict_judges = _extract_verdict_judges(enabled_steps, pipeline)

    # Collect restricted source scopes and produced ACL scopes from Stage 0 steps
    # (e.g., company_brain / acl_filter / qualify / capture).
    restricted_source_steps: list[tuple[str, str, bool]] = []  # (step_id, scope, weight_eligible)
    produced_acl_by_step: dict[str, tuple[str, str]] = {}  # step_id -> (kind, produced_scope)
    for step in enabled_steps:
        step_acl = _effective_step_acl(step, pipeline)
        if step_acl is not None:
            try:
                step_acl = validate_acl_scope(step_acl)
            except ValueError as exc:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_acl_scope",
                        block_a=step.kind or "step",
                        block_b="acl_scope",
                        stage_ids=(step.step_id,),
                        message=f"Step {step.step_id!r}: {exc}",
                        remedy="Use 'public', 'org', or '<namespace>:<id>' (e.g. 'org:public', 'team:ml', 'tenant:acme').",
                    )
                )
                step_acl = None
        if step.kind in ("company_brain", "acl_filter"):
            raw_produced = (
                step.config.get("target_acl_scope")
                or step.config.get("source_acl_scope")
                or step_acl
            )
            if raw_produced is not None:
                try:
                    produced_acl_by_step[step.step_id] = (
                        step.kind,
                        validate_acl_scope(str(raw_produced)),
                    )
                except ValueError:
                    pass
        if step.kind in ("company_brain", "acl_filter", "capture", "qualify") and step_acl and _is_restricted_acl(step_acl):
            eligible = bool(step.config.get("weight_eligible") is True)
            restricted_source_steps.append((step.step_id, step_acl, eligible))

    # Inspect qualify step for base_pass_rate and split settings.
    qualify_pass_rate: float | None = None
    qualify_split_problems: list[tuple[str, str]] = []
    for step in enabled_steps:
        if step.kind == "qualify":
            pr = _as_float(
                step.config.get("base_pass_rate")
                if step.config.get("base_pass_rate") is not None
                else step.config.get("qualify_pass_rate")
            )
            if pr is not None:
                qualify_pass_rate = pr
            sm = str(step.config.get("split_mode") or "").strip().lower()
            if sm in _TWO_WAY_SPLIT_MODES or step.config.get("require_test_split") is False:
                qualify_split_problems.append((step.step_id, sm or "require_test_split=False"))
            splits_val = step.config.get("splits")
            if (
                isinstance(splits_val, Sequence)
                and not isinstance(splits_val, (str, bytes))
                and (len(splits_val) < 3 or "test" not in {str(x).strip().lower() for x in splits_val})
            ):
                qualify_split_problems.append((step.step_id, f"splits={list(splits_val)!r}"))

    # Per-step rule evaluation
    for step_idx, step in enumerate(enabled_steps):
        if pipeline.is_multi_step and step.config:
            unknown_keys = validate_step_config(step.kind, step.config)
            if unknown_keys:
                allowed = sorted(ALLOWED_STEP_CONFIG_KEYS.get(step.kind, ()))
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="unknown_step_config_key",
                        block_a=step.kind or "step",
                        block_b="config",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) contains unrecognized "
                            f"config key(s): {', '.join(unknown_keys)}."
                        ),
                        remedy=(
                            f"Remove or rename unknown config keys; accepted keys for "
                            f"{step.kind!r} are: {', '.join(allowed)}."
                        ),
                    )
                )

        if step.kind in ("company_brain", "acl_filter"):
            cb_mode = str(step.config.get("mode") or "brightendata").strip().lower()
            if cb_mode not in _COMPANY_BRAIN_MODES:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="invalid_company_brain_mode",
                        block_a=step.kind,
                        block_b="mode",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) set unsupported mode {cb_mode!r}; "
                            "expected 'brightendata' or 'vtr'."
                        ),
                        remedy="Use mode='brightendata' (default safe split) or mode='vtr'.",
                    )
                )
            for acl_key in ("source_acl_scope", "target_acl_scope"):
                raw_scope_val = step.config.get(acl_key)
                if raw_scope_val is not None:
                    try:
                        validate_acl_scope(str(raw_scope_val))
                    except ValueError as exc:
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="invalid_acl_scope",
                                block_a=step.kind,
                                block_b=acl_key,
                                stage_ids=(step.step_id,),
                                message=f"Step {step.step_id!r}: {exc}",
                                remedy=(
                                    "Use 'public', 'org', 'org:public', 'tenant:<id>', "
                                    "'group:<id>', 'team:<id>', 'user:<id>', or 'role:<id>'."
                                ),
                            )
                        )
            if step.kind == "company_brain":
                raw_cls = step.config.get("classification")
                cls_norm = str(raw_cls).strip().lower() if raw_cls is not None else None
                if cls_norm is not None and cls_norm not in _COMPANY_BRAIN_CLASSIFICATIONS:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="invalid_company_brain_classification",
                            block_a="company_brain",
                            block_b="classification",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Step {step.step_id!r} (company_brain) set unsupported "
                                f"classification {raw_cls!r}; expected one of "
                                "'volatile', 'restricted', 'workflow', or 'procedure'."
                            ),
                            remedy=(
                                "Set classification to 'workflow' or 'procedure' for cleared "
                                "shared procedures, or 'volatile'/'restricted' for retrieval-only facts."
                            ),
                        )
                    )
                if (
                    cb_mode == "brightendata"
                    and cls_norm in ("volatile", "restricted")
                    and step.config.get("weight_eligible") is True
                ):
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="volatile_not_weight_eligible",
                            block_a="company_brain",
                            block_b="weight_eligible",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Step {step.step_id!r} (company_brain, mode='brightendata') "
                                f"cannot mark classification={cls_norm!r} as weight_eligible=true: "
                                "volatile and restricted facts must stay in the ACL-pre-filtered "
                                "retrieval store, never baked into shared model weights."
                            ),
                            remedy=(
                                "Remove weight_eligible: true (keep volatile/restricted facts in "
                                "retrieval), or classify cleared org-wide SOPs as 'workflow' or "
                                "'procedure'."
                            ),
                        )
                    )
                if cb_mode == "vtr":
                    est_tokens = _as_int(step.config.get("write_cost_tokens")) or 100_000_000
                    findings.append(
                        CompatFinding(
                            level="degraded",
                            code="company_brain_vtr_write_cost",
                            block_a="company_brain",
                            block_b="vtr",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Step {step.step_id!r} enables opt-in Route-to-Remember (vtr) "
                                f"factual OPSD mode (~{est_tokens:,}-token write cost) which "
                                "requires authenticated per-principal ACL pre-filtering, isolated "
                                "KV-prefix caching, and rebuild revocation via "
                                "`actuator company-brain revoke <doc_sha>`."
                            ),
                            remedy=(
                                "Use default mode='brightendata' to keep volatile/restricted facts "
                                "in retrieval and bake only cleared workflows/procedures into weights, "
                                "or confirm the write-cost and revocation lifecycle before running vtr."
                            ),
                            overridable=True,
                        )
                    )

        if step.kind in ("harness_refine", "coopt"):
            refl_model = str(
                step.config.get("reflection_model")
                or pipeline.root_doc.get("reflection_model")
                or os.environ.get("ACTUATOR_REFLECTION_MODEL")
                or ""
            ).strip()
            if not has_reflection_lm and not refl_model:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="reflection_model_required",
                        block_a=step.kind,
                        block_b="reflection_model",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) requires a reflection model "
                            "to propose harness refinements, and none is configured."
                        ),
                        remedy=(
                            "Set config.reflection_model in the recipe, pass --reflection-model "
                            "MODEL, or set ACTUATOR_REFLECTION_MODEL (preferably a different model "
                            "family from the target model)."
                        ),
                    )
                )

        sources = _step_sources(step, pipeline)
        body = step.recipe_body
        transform = _as_mapping(body.get("transform"))
        training = _as_mapping(body.get("training"))
        export_sec = _as_mapping(body.get("export"))
        prior_steps = enabled_steps[:step_idx]
        prior_kinds = {s.kind for s in prior_steps}

        step_model = _step_model(step, pipeline)
        enable_thinking_raw = training.get("enable_thinking")
        enable_thinking = enable_thinking_raw if isinstance(enable_thinking_raw, bool) else None
        traits = _normalize_model_traits(
            model_traits, step_model, enable_thinking=enable_thinking
        )
        harnesses = _step_harnesses(step, pipeline)

        # Rule 3: External harness + on-policy RL without exact token-ID capture
        is_ext_harness_rl = (
            step.kind == "harness_adapter"
            or (step.kind in ("grpo", "sdpo") and bool(harnesses))
            or (step.kind == "coopt" and _step_modifies_weights(step))
        )
        if is_ext_harness_rl:
            found_cap, cap_val = _first_present_including_false(
                sources,
                ("capture_tokens", "token_id_capture", "exact_token_capture", "use_capture_server"),
            )
            _, retok = _first_present(sources, ("retokenize_offline",))
            if (found_cap and cap_val is False) or retok is True:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="harness_rl_missing_token_capture",
                        block_a=step.kind,
                        block_b="capture_tokens",
                        stage_ids=(step.step_id,),
                        message=(
                            f"On-policy RL ({step.kind!r}) with an external harness requires "
                            "exact token-ID and logprob capture; offline chat-template "
                            "re-tokenization drifts and corrupts multi-turn RL."
                        ),
                        remedy=(
                            "Set capture_tokens: true (the default with the in-process "
                            "OpenEnv CaptureServer) and disable offline re-tokenization."
                        ),
                    )
                )

        # Rule 4: Loop-owning harness rollout directly into static offline transforms
        if step.kind in _OFFLINE_TRANSFORMS:
            has_preceding_capture = "capture" in prior_kinds or any(
                (isinstance(ref, StageArtifactRef) and ref.artifact == "traces")
                or (isinstance(ref, Mapping) and ref.get("artifact") == "traces")
                for ref in step.inputs.values()
            )
            dataset_val = str(
                step.config.get("dataset")
                or transform.get("dataset")
                or transform.get("environment")
                or ""
            ).strip()
            direct_harness = _step_explicit_harness(step, pipeline) or (
                bool(pipeline.harness)
                and (
                    dataset_val.lower().startswith(_MANAGED_VERIFIABLE_PREFIXES)
                    or (not dataset_val and not step.inputs)
                )
            )
            if direct_harness and not has_preceding_capture:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="harness_into_offline_transform",
                        block_a="harness",
                        block_b=step.kind,
                        stage_ids=(step.step_id,),
                        message=(
                            f"Loop-owning harness rollouts cannot feed directly into static "
                            f"offline transform {step.kind!r} without a preceding trace "
                            "capture step."
                        ),
                        remedy=(
                            "Capture or export static JSONL traces before running offline "
                            f"{step.kind}, or use on-policy harness_adapter / grpo for live "
                            "harness rollouts."
                        ),
                    )
                )

        # Rule 5: Multi-harness GRPO with non-deterministic per-rollout routing
        if step.kind in ("grpo", "harness_adapter", "coopt", "sdpo"):
            _, routing_raw = _first_present(sources, ("harness_routing", "routing"))
            found_det, det_val = _first_present_including_false(
                sources, ("deterministic_harness_routing",)
            )
            routing = str(routing_raw).strip().lower() if routing_raw is not None else ""
            if routing in _NONDETERMINISTIC_ROUTING_MODES or (found_det and det_val is False):
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="nondeterministic_harness_routing",
                        block_a=step.kind,
                        block_b="harness_routing",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Multi-harness RL step {step.step_id!r} uses non-deterministic "
                            f"per-rollout harness routing ({routing or 'disabled'!r}), "
                            "causing GRPO group advantages to fit harness variance."
                        ),
                        remedy=(
                            "Use deterministic per-group harness routing "
                            "(harness_routing: deterministic) hashing group_id -> harness."
                        ),
                    )
                )

        # Rule 6: Harness optimizer editable surface overlap or disabled semantic floor
        if step.kind in _HARNESS_OPT_KINDS:
            surface_obj = step.config.get("surface")
            surface_map = _as_mapping(surface_obj) if surface_obj is not None else {}

            editable_root = surface_map.get("editable_root") or step.config.get("editable_root")
            allowlisted = (
                surface_map.get("allowlisted_paths")
                if "allowlisted_paths" in surface_map
                else step.config.get("allowlisted_paths")
            )
            floor_paths: list[str | os.PathLike[str]] = []
            for key in (
                "readonly_floor_paths",
                "evaluator_paths",
                "verifier_paths",
                "shipgate_paths",
                "guard_paths",
            ):
                raw_paths = surface_map.get(key) if key in surface_map else step.config.get(key)
                if isinstance(raw_paths, (str, os.PathLike)):
                    floor_paths.append(raw_paths)
                elif isinstance(raw_paths, Sequence):
                    floor_paths.extend(raw_paths)

            has_battery = True
            sf_cfg = step.config.get("semantic_floor")
            if sf_cfg is False or (
                isinstance(sf_cfg, Mapping)
                and (
                    sf_cfg.get("enabled") is False
                    or sf_cfg.get("has_control_battery") is False
                    or sf_cfg.get("control_battery") is False
                )
            ):
                has_battery = False
            for flag_key in (
                "has_control_battery",
                "control_battery",
                "behavioral_semantic_floor",
                "enable_semantic_floor",
            ):
                if step.config.get(flag_key) is False:
                    has_battery = False
            if step.config.get("disable_semantic_floor") is True:
                has_battery = False

            if editable_root is not None or floor_paths or not has_battery:
                surf_report = check_harness_surface(
                    editable_root if editable_root is not None else ".",
                    allowlisted if allowlisted is not None else (),
                    floor_paths,
                    has_control_battery=has_battery,
                )
                for f in surf_report.findings:
                    if f.level != "compatible":
                        findings.append(
                            f.model_copy(
                                update={"block_a": step.kind, "stage_ids": (step.step_id,)}
                            )
                        )

        # Rule 7: coopt without separate untouched test split
        if step.kind in ("coopt", "joint_evo2"):
            split_mode = str(
                step.config.get("split_mode") or pipeline.root_doc.get("split_mode") or ""
            ).strip().lower()
            req_test_found, req_test_val = _first_present_including_false(
                sources,
                ("require_test_split", "has_test_split", "untouched_test", "three_way_split"),
            )
            splits_val = step.config.get("splits")
            missing_splits_test = (
                isinstance(splits_val, Sequence)
                and not isinstance(splits_val, (str, bytes))
                and (len(splits_val) < 3 or "test" not in {str(x).strip().lower() for x in splits_val})
            )
            empty_test_split = "test_split" in step.config and (
                step.config["test_split"] in (False, None, "")
            )
            if (
                split_mode in _TWO_WAY_SPLIT_MODES
                or (req_test_found and req_test_val is False)
                or missing_splits_test
                or empty_test_split
                or bool(qualify_split_problems)
            ):
                stage_ids = (
                    (qualify_split_problems[0][0], step.step_id)
                    if qualify_split_problems
                    else (step.step_id,)
                )
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="coopt_missing_test_split",
                        block_a=step.kind,
                        block_b="split_mode",
                        stage_ids=stage_ids,
                        message=(
                            f"Co-optimization ({step.kind}) requires a separate untouched "
                            "'test' split (3-way train / dev / test); selecting candidates "
                            "on the evaluation split causes winner's-curse selection bias."
                        ),
                        remedy=(
                            "Configure split_mode: three_way and require_test_split: true "
                            "so dev selects candidates and untouched test runs once at Verdict."
                        ),
                    )
                )

        # Rule 8: Efficiency reward shaper guards + Rule 15 episode_token_norm caveat
        shaper_on, shaper_cfg = _efficiency_shaper_active(step, pipeline)
        if shaper_on:
            shaper_sources = (shaper_cfg, *sources) if shaper_cfg else sources
            gate_found, gate_val = _first_present_including_false(
                shaper_sources,
                (
                    "require_correctness_gate",
                    "correctness_gate",
                    "conditioned_on_correctness",
                    "success_gated",
                ),
            )
            if gate_found and gate_val is False:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="unconditioned_efficiency_shaper",
                        block_a="efficiency_shaper",
                        block_b="correctness_gate",
                        stage_ids=(step.step_id,),
                        message=(
                            "Efficiency reward shaping (efficiency_weight > 0) cannot run "
                            "without conditioning on correctness (c >= 1.0); an unconditioned "
                            "brevity bonus rewards all-fail rollouts for exiting in zero tool "
                            "calls."
                        ),
                        remedy=(
                            "Set require_correctness_gate: true so brevity shaping applies "
                            "only to passing rollouts."
                        ),
                    )
                )

            group_judge_here = _extract_group_judge_model(step, pipeline) is not None
            if group_judge_here or has_judge_group_step:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="efficiency_shaper_with_group_judge",
                        block_a="efficiency_shaper",
                        block_b="judge_group",
                        stage_ids=(step.step_id,),
                        message=(
                            "Efficiency reward shaping cannot combine with judge:group: "
                            "relative group rewards because absolute correctness (c >= 1.0) "
                            "is undefined."
                        ),
                        remedy=(
                            "Set efficiency_weight: 0 when using judge:group:, or switch to "
                            "a deterministic verifier with binary/graded correctness."
                        ),
                    )
                )

            _, norm_raw = _first_present(
                shaper_sources,
                (
                    "segment_weighting",
                    "token_weighting",
                    "token_norm",
                    "loss_normalization",
                    "weighting_mode",
                ),
            )
            if isinstance(norm_raw, str) and norm_raw.strip().lower() == "episode_token_norm":
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="efficiency_shaper_with_episode_token_norm",
                        block_a="efficiency_shaper",
                        block_b="episode_token_norm",
                        stage_ids=(step.step_id,),
                        message=(
                            "Combining efficiency reward shaping with episode_token_norm "
                            "stacks per-response length bias onto brevity shaping."
                        ),
                        remedy="Switch token weighting to 'uniform' (global token mean) or 'dr_grpo'.",
                        overridable=True,
                        spec_label="Degraded (Caveat)",
                    )
                )

        # Rule 9: Adapter composition inside a pipeline step
        if step.kind in _COMPOSITION_KINDS:
            comb_type = step.config.get("combination_type") or step.config.get("method")
            comp_adapters = _synthesize_pipeline_adapters(step, enabled_steps, pipeline)
            target_acl = step.config.get("target_acl_scope") or _effective_step_acl(step, pipeline)
            max_rank = _as_int(step.config.get("max_lora_rank"))
            weight_val = _as_float(step.config.get("weight"))
            cos_val = _as_float(step.config.get("pairwise_max_cosine"))

            if comp_adapters:
                comp_report = check_adapter_composition(
                    comp_adapters,
                    mode=step.kind,  # type: ignore[arg-type]
                    target_acl_scope=str(target_acl) if target_acl is not None else None,
                    max_lora_rank=max_rank,
                    weight=weight_val,
                    pairwise_max_cosine=cos_val,
                    combination_type=str(comb_type) if comb_type is not None else None,
                )
                for f in comp_report.findings:
                    if f.level != "compatible":
                        findings.append(f.model_copy(update={"stage_ids": (step.step_id,)}))
            elif isinstance(comb_type, str) and comb_type.strip().lower() == "linear":
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="adapter_linear_combination_forbidden",
                        block_a=step.kind,
                        block_b="combination_type",
                        stage_ids=(step.step_id,),
                        message=(
                            f"{step.kind} forbids PEFT combination_type='linear' because "
                            "linear averaging of LoRA factors introduces B_i * A_j cross-terms."
                        ),
                        remedy="Use combination_type='cat' or explicit-rank 'svd' instead.",
                    )
                )

        # Rule 9b: Cartridge & CSPD soft_prompt_compose upfront supported-outputs refusals
        if step.kind in ("cartridge", "soft_prompt_compose"):
            from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

            cfg_export_sp = _as_mapping(step.config.get("export"))
            cfg_training_sp = _as_mapping(step.config.get("training"))
            export_sec_sp = _as_mapping(body.get("export"))
            step_ollama = bool(
                export_sec_sp.get("ollama")
                or cfg_export_sp.get("ollama")
                or step.config.get("ollama")
            )
            bad_step_targets = unsupported_cartridge_export_targets(
                *_all_declared_export_formats(step),
                ollama=step_ollama,
            )
            if bad_step_targets:
                bad_tgt = bad_step_targets[0]
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="cartridge_unsupported_target",
                        block_a=step.kind,
                        block_b=bad_tgt,
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) does not support export/serving "
                            f"target {bad_tgt!r}; soft-prompt cartridges support Hugging Face "
                            "inputs_embeds serving only (not GGUF, Ollama, MLX, vLLM, TorchAO, "
                            "adapter, or merged checkpoints)."
                        ),
                        remedy=(
                            "Emit a `cartridge_bundle` (`export.format: bundle`) and serve on a "
                            "16-bit Hugging Face model via `actuator.load_cartridge(...)`."
                        ),
                    )
                )
            step_training_sp = _as_mapping(body.get("training"))
            step_vllm = bool(
                step_training_sp.get("use_vllm")
                or cfg_training_sp.get("use_vllm")
                or step.config.get("use_vllm")
                or step_training_sp.get("vllm_mode")
                or cfg_training_sp.get("vllm_mode")
                or step.config.get("vllm_mode")
            )
            if step_vllm:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="cartridge_vllm_unsupported",
                        block_a=step.kind,
                        block_b="vllm",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) does not support vLLM serving "
                            "or rollouts; soft-prompt cartridges support Hugging Face inputs_embeds only."
                        ),
                        remedy="Set `use_vllm: false` and omit `vllm_mode`.",
                    )
                )
            step_engine_sp = str(
                step_training_sp.get("engine")
                or cfg_training_sp.get("engine")
                or step.config.get("engine")
                or ""
            ).strip().lower()
            if step_engine_sp == "mlx":
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="cartridge_mlx_unsupported",
                        block_a=step.kind,
                        block_b="mlx",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Step {step.step_id!r} ({step.kind}) does not support MLX; "
                            "soft-prompt cartridges run on PyTorch / Hugging Face inputs_embeds."
                        ),
                        remedy="Use `engine: actuator` or `trl` (or omit `engine`).",
                    )
                )
            if step.kind == "soft_prompt_compose":
                from actuator.adapters.specialist.cartridge import (
                    CARTRIDGE_CONFIG_FILENAME,
                    CARTRIDGE_WEIGHTS_FILENAME,
                    verify_cartridge_bundle,
                )
                from actuator.adapters.specialist.policy import ContractMismatch, IntegrityError
                from actuator.errors import ActuatorRefusal

                def _validate_literal_cartridge_path(raw_p: str | Path) -> str | None:
                    p = Path(str(raw_p).strip()).expanduser()
                    if not p.exists():
                        return f"path {p!r} does not exist on disk"
                    if not p.is_dir():
                        return f"path {p!r} is not a cartridge bundle directory"
                    if not (
                        (p / CARTRIDGE_CONFIG_FILENAME).is_file()
                        and (p / CARTRIDGE_WEIGHTS_FILENAME).is_file()
                    ):
                        return (
                            f"directory {p!r} is not a valid cartridge bundle "
                            f"(missing {CARTRIDGE_CONFIG_FILENAME} or {CARTRIDGE_WEIGHTS_FILENAME})"
                        )
                    try:
                        verify_cartridge_bundle(p)
                    except (IntegrityError, ContractMismatch, ActuatorRefusal, OSError, ValueError) as exc:
                        return f"bundle {p!r} failed verification: {exc}"
                    return None

                from actuator.recipes.stages import parse_step_input_ref

                cur_pos = next(
                    (i for i, s in enumerate(enabled_steps) if s is step),
                    len(enabled_steps),
                )
                preceding_by_id = {s.step_id: s for s in enabled_steps[:cur_pos]}
                disabled_step_ids = {s.step_id for s in pipeline.steps if not s.enabled}
                known_ids = set(preceding_by_id) | disabled_step_ids
                cartridge_producer_ids: set[str] = set()
                for prev in enabled_steps[:cur_pos]:
                    if _step_produces_cartridge(prev):
                        cartridge_producer_ids.add(prev.step_id)
                    elif prev.kind == "export":
                        if any(
                            _ref_consumes_cartridge(
                                prev_ref, cartridge_producer_ids, known_step_ids=known_ids
                            )
                            for prev_ref in prev.inputs.values()
                        ) or any(
                            (p_ref := parse_step_input_ref(prev_ref, known_step_ids=known_ids))
                            is not None
                            and p_ref[0] == "path"
                            and _validate_literal_cartridge_path(p_ref[1]) is None
                            for prev_ref in prev.inputs.values()
                        ):
                            cartridge_producer_ids.add(prev.step_id)

                valid_bundle_count = 0
                for in_key, ref in step.inputs.items():
                    parsed_ref = parse_step_input_ref(ref, known_step_ids=known_ids)
                    if parsed_ref is None:
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="soft_prompt_compose_invalid_input",
                                block_a="soft_prompt_compose",
                                block_b=f"inputs.{in_key}",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Step {step.step_id!r} (soft_prompt_compose) has invalid "
                                    f"input {in_key!r}: {ref!r}."
                                ),
                                remedy="Supply a preceding enabled cartridge step reference or a verified bundle path.",
                            )
                        )
                        continue
                    if parsed_ref[0] == "path":
                        lit_err = _validate_literal_cartridge_path(parsed_ref[1])
                        if lit_err is not None:
                            findings.append(
                                CompatFinding(
                                    level="incompatible",
                                    code="soft_prompt_compose_invalid_input",
                                    block_a="soft_prompt_compose",
                                    block_b=f"inputs.{in_key}",
                                    stage_ids=(step.step_id,),
                                    message=(
                                        f"Step {step.step_id!r} (soft_prompt_compose) literal "
                                        f"input {in_key!r} is invalid: {lit_err}."
                                    ),
                                    remedy=(
                                        "Point the input to an existing, verified cartridge "
                                        "bundle directory or a preceding cartridge step."
                                    ),
                                )
                            )
                        else:
                            valid_bundle_count += 1
                        continue
                    _, from_id, ref_art = parsed_ref
                    if not from_id or from_id not in preceding_by_id:
                        reason = (
                            "disabled"
                            if from_id in disabled_step_ids
                            else "missing or not executed before this step"
                        )
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="soft_prompt_compose_invalid_input",
                                block_a="soft_prompt_compose",
                                block_b=f"inputs.{in_key}",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Step {step.step_id!r} (soft_prompt_compose) input {in_key!r} "
                                    f"references step {from_id!r}, which is {reason}."
                                ),
                                remedy=(
                                    f"Enable step {from_id!r} before {step.step_id!r} or remove "
                                    f"the unresolved input {in_key!r}."
                                ),
                            )
                        )
                    elif from_id not in cartridge_producer_ids:
                        src_step = preceding_by_id[from_id]
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="soft_prompt_compose_invalid_input",
                                block_a="soft_prompt_compose",
                                block_b=f"inputs.{in_key}",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Step {step.step_id!r} (soft_prompt_compose) input {in_key!r} "
                                    f"references step {from_id!r} (kind={src_step.kind!r}), which "
                                    "does not produce a 'cartridge_bundle'."
                                ),
                                remedy=(
                                    "Reference a preceding `cartridge` or `soft_prompt_compose` "
                                    "step that produces a `cartridge_bundle`."
                                ),
                            )
                        )
                    elif ref_art and ref_art.lower().replace("-", "_") not in (
                        "cartridge_bundle",
                        "bundle",
                    ):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="soft_prompt_compose_invalid_input",
                                block_a="soft_prompt_compose",
                                block_b=f"inputs.{in_key}",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Step {step.step_id!r} (soft_prompt_compose) input {in_key!r} "
                                    f"requests artifact {ref_art!r} from step {from_id!r}, "
                                    "expected 'cartridge_bundle'."
                                ),
                                remedy="Set `artifact: cartridge_bundle` on the step input reference.",
                            )
                        )
                    else:
                        valid_bundle_count += 1

                raw_bundles = step.config.get("bundles")
                if raw_bundles is not None:
                    if isinstance(raw_bundles, (str, bytes)) or not isinstance(
                        raw_bundles, Sequence
                    ):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="soft_prompt_compose_invalid_input",
                                block_a="soft_prompt_compose",
                                block_b="config.bundles",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Step {step.step_id!r} (soft_prompt_compose) config.bundles "
                                    "must be a list of cartridge bundle paths."
                                ),
                                remedy="Set `config.bundles` to a YAML list of bundle directory paths.",
                            )
                        )
                    else:
                        for b_idx, b_path in enumerate(raw_bundles):
                            if not isinstance(b_path, (str, Path)) or not str(b_path).strip():
                                findings.append(
                                    CompatFinding(
                                        level="incompatible",
                                        code="soft_prompt_compose_invalid_input",
                                        block_a="soft_prompt_compose",
                                        block_b=f"config.bundles[{b_idx}]",
                                        stage_ids=(step.step_id,),
                                        message=(
                                            f"Step {step.step_id!r} (soft_prompt_compose) "
                                            f"config.bundles[{b_idx}] must be a non-empty path."
                                        ),
                                        remedy="Provide valid cartridge bundle directory paths in `config.bundles`.",
                                    )
                                )
                            else:
                                lit_err = _validate_literal_cartridge_path(b_path)
                                if lit_err is not None:
                                    findings.append(
                                        CompatFinding(
                                            level="incompatible",
                                            code="soft_prompt_compose_invalid_input",
                                            block_a="soft_prompt_compose",
                                            block_b=f"config.bundles[{b_idx}]",
                                            stage_ids=(step.step_id,),
                                            message=(
                                                f"Step {step.step_id!r} (soft_prompt_compose) "
                                                f"config.bundles[{b_idx}] is invalid: {lit_err}."
                                            ),
                                            remedy=(
                                                "Provide existing, verified cartridge bundle "
                                                "directory paths in `config.bundles`."
                                            ),
                                        )
                                    )
                                else:
                                    valid_bundle_count += 1

                if valid_bundle_count < 2:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="soft_prompt_compose_too_few_bundles",
                            block_a="soft_prompt_compose",
                            block_b="inputs",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Step {step.step_id!r} (soft_prompt_compose) requires at least 2 "
                                f"valid cartridge bundle inputs to concatenate, found {valid_bundle_count}."
                            ),
                            remedy="Provide at least 2 enabled cartridge step inputs or verified bundle paths in `config.bundles`.",
                        )
                    )

        # Rule 9c: Refuse downstream unsupported export or quantize of a cartridge/soft_prompt_compose pipeline
        if step.kind in ("export", "quantize"):
            from actuator.adapters.specialist.cartridge import unsupported_cartridge_export_targets

            sp_step_ids = {s.step_id for s in enabled_steps if _step_produces_cartridge(s)}
            all_step_ids = {s.step_id for s in pipeline.steps}
            consumes_cartridge = any(
                _ref_consumes_cartridge(ref, sp_step_ids, known_step_ids=all_step_ids)
                for ref in step.inputs.values()
            )
            only_sp_producers = bool(sp_step_ids) and not any(
                not _step_produces_cartridge(s)
                and s.kind in (_TRAINING_KINDS | _COMPOSITION_KINDS | {"merge_base", "mergekit"})
                for s in enabled_steps
            )
            if consumes_cartridge or only_sp_producers:
                downstream_ollama = bool(
                    _as_mapping(body.get("export")).get("ollama")
                    or _as_mapping(step.config.get("export")).get("ollama")
                    or step.config.get("ollama")
                )
                bad_downstream = unsupported_cartridge_export_targets(
                    *_all_declared_export_formats(step),
                    ollama=downstream_ollama,
                )
                if bad_downstream:
                    bad_tgt = bad_downstream[0]
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="cartridge_unsupported_target",
                            block_a="cartridge_bundle",
                            block_b=f"{step.kind}:{bad_tgt}",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Step {step.step_id!r} ({step.kind}) targets {bad_tgt!r}, which is "
                                "unsupported for soft-prompt cartridge bundles (HF inputs_embeds only)."
                            ),
                            remedy=(
                                "Remove unsupported export/quantization targets after "
                                "`cartridge` / `soft_prompt_compose`, and serve via `actuator.load_cartridge(...)`."
                            ),
                        )
                    )

        # Rule 10: Restricted acl_scope on shared/org-wide adapter training without clearance
        if step.kind in _TRAINING_KINDS:
            step_acl_raw = _effective_step_acl(step, pipeline)
            step_acl = None
            if step_acl_raw is not None:
                try:
                    step_acl = validate_acl_scope(step_acl_raw)
                except ValueError:
                    step_acl = None

            source_acl_raw = (
                step.config.get("source_acl_scope")
                or step.config.get("data_acl_scope")
                or step.config.get("dataset_acl_scope")
                or body.get("source_acl_scope")
                or body.get("data_acl_scope")
                or body.get("dataset_acl_scope")
            )
            source_acl: str | None = None
            if source_acl_raw is not None:
                try:
                    source_acl = validate_acl_scope(str(source_acl_raw))
                except ValueError as exc:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="invalid_acl_scope",
                            block_a=step.kind,
                            block_b="source_acl_scope",
                            stage_ids=(step.step_id,),
                            message=str(exc),
                            remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                        )
                    )

            target_acl_raw = (
                step.config.get("target_acl_scope")
                or step.config.get("output_acl_scope")
                or body.get("target_acl_scope")
                or body.get("output_acl_scope")
            )
            target_acl: str | None = None
            if target_acl_raw is not None:
                try:
                    target_acl = validate_acl_scope(str(target_acl_raw))
                except ValueError as exc:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="invalid_acl_scope",
                            block_a=step.kind,
                            block_b="target_acl_scope",
                            stage_ids=(step.step_id,),
                            message=str(exc),
                            remedy="Use 'public', 'org', 'tenant:<id>', or 'group:<id>'.",
                        )
                    )

            weight_eligible = bool(
                step.config.get("weight_eligible") is True
                or body.get("weight_eligible") is True
                or transform.get("weight_eligible") is True
            )
            shared_adapter = bool(
                step.config.get("shared_adapter") is True
                or step.config.get("shared") is True
                or body.get("shared_adapter") is True
                or body.get("shared") is True
            )
            dataset_str = str(
                step.config.get("dataset") or transform.get("dataset") or ""
            ).strip().lower()
            cb_uri = _step_company_brain_uri(step)
            from_company_brain = dataset_str.startswith("company_brain:") or cb_uri is not None

            valid_pipeline_acl: str | None = None
            if pipeline.acl_scope is not None:
                try:
                    valid_pipeline_acl = validate_acl_scope(pipeline.acl_scope)
                except ValueError:
                    valid_pipeline_acl = None

            effective_target = target_acl or (
                "org" if shared_adapter else (step_acl or valid_pipeline_acl or "org")
            )

            # Enforce produced ACL scope from preceding company_brain / acl_filter steps
            # whenever this training step consumes $company_brain, $acl_filter, company_brain:*,
            # or an explicit StageArtifactRef from one of those producers.
            latest_cb_before: tuple[str, str, str] | None = None
            latest_acl_before: tuple[str, str, str] | None = None
            for prev in prior_steps:
                prod_entry = produced_acl_by_step.get(prev.step_id)
                if prod_entry is None:
                    continue
                if prev.kind == "company_brain":
                    latest_cb_before = (prev.step_id, prod_entry[0], prod_entry[1])
                elif prev.kind == "acl_filter":
                    latest_acl_before = (prev.step_id, prod_entry[0], prod_entry[1])

            consumed_producers: list[tuple[str, str, str]] = []
            if _step_uses_company_brain_placeholder(step) and latest_cb_before is not None:
                consumed_producers.append(latest_cb_before)
            if _step_uses_acl_filter_placeholder(step) and latest_acl_before is not None:
                consumed_producers.append(latest_acl_before)
            if from_company_brain:
                if latest_cb_before is not None:
                    consumed_producers.append(latest_cb_before)
                if cb_uri is not None:
                    uri_suffix = cb_uri.split(":", 1)[1].strip()
                    if uri_suffix:
                        try:
                            uri_scope = validate_acl_scope(uri_suffix)
                            consumed_producers.append((cb_uri, "company_brain", uri_scope))
                        except ValueError:
                            pass
            for ref in step.inputs.values():
                ref_step: str | None = None
                if isinstance(ref, Mapping) and ref.get("from_step"):
                    ref_step = str(ref["from_step"]).strip()
                else:
                    attr_from = getattr(ref, "from_step", None)
                    if attr_from:
                        ref_step = str(attr_from).strip()
                if ref_step and ref_step in produced_acl_by_step:
                    p_kind, p_scope = produced_acl_by_step[ref_step]
                    consumed_producers.append((ref_step, p_kind, p_scope))

            seen_leaks: set[tuple[str, str]] = set()
            for prod_id, prod_kind, prod_scope in consumed_producers:
                if not _acl_allows_target(prod_scope, effective_target):
                    leak_key = (prod_id, prod_scope)
                    if leak_key in seen_leaks:
                        continue
                    seen_leaks.add(leak_key)
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="acl_scope_leak",
                            block_a=prod_kind,
                            block_b=step.kind,
                            stage_ids=(
                                (prod_id, step.step_id)
                                if prod_id in produced_acl_by_step
                                else (step.step_id,)
                            ),
                            message=(
                                f"Step {step.step_id!r} ({step.kind}, target acl_scope="
                                f"{effective_target!r}) consumes {prod_kind} output produced at "
                                f"narrower/incompatible ACL scope {prod_scope!r} (from {prod_id!r}), "
                                "which would leak restricted data across ACL boundaries."
                            ),
                            remedy=(
                                f"Scope step {step.step_id!r} (or the pipeline) to "
                                f"acl_scope={prod_scope!r}, or narrow the upstream {prod_kind} "
                                f"target_acl_scope to match {effective_target!r}."
                            ),
                        )
                    )

            # Check explicit source_acl -> target_acl flow
            if (
                source_acl is not None
                and _is_restricted_acl(source_acl)
                and not _acl_allows_target(source_acl, effective_target)
            ):
                cross_restricted = _is_restricted_acl(effective_target)
                if cross_restricted or not weight_eligible:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="restricted_acl_shared_training",
                            block_a=step.kind,
                            block_b="acl_scope",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Restricted source acl_scope {source_acl!r} cannot train "
                                f"an adapter scoped to {effective_target!r}"
                                + (
                                    " across distinct tenant/group boundaries."
                                    if cross_restricted
                                    else " without explicit weight_eligible: true clearance."
                                )
                            ),
                            remedy=(
                                f"Keep restricted {source_acl!r} data in an ACL-filtered "
                                "retrieval store or train a dedicated adapter scoped to "
                                f"{source_acl!r}, or explicitly clear non-restricted "
                                "procedures with weight_eligible: true."
                            ),
                        )
                    )

            # Check step itself carrying restricted acl_scope into shared/org-wide training or company_brain
            if step_acl is not None and _is_restricted_acl(step_acl):
                target_is_broader = (
                    (target_acl is not None and not _acl_allows_target(step_acl, target_acl))
                    or shared_adapter
                    or from_company_brain
                )
                if target_is_broader and not weight_eligible:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="restricted_acl_shared_training",
                            block_a=step.kind,
                            block_b="acl_scope",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Training step {step.step_id!r} uses restricted acl_scope "
                                f"{step_acl!r} for shared/org-wide or company_brain adapter "
                                "training without explicit weight_eligible: true clearance."
                            ),
                            remedy=(
                                "Keep restricted tenant/group facts in an ACL-pre-filtered "
                                "retrieval store, or explicitly authorize cleared workflows "
                                "with weight_eligible: true."
                            ),
                        )
                    )

            # Check preceding Stage 0 restricted source steps feeding this training step
            for src_id, src_scope, src_eligible in restricted_source_steps:
                if not _acl_allows_target(src_scope, effective_target):
                    cross_restricted = _is_restricted_acl(effective_target)
                    if cross_restricted or not (weight_eligible or src_eligible):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="restricted_acl_shared_training",
                                block_a=step.kind,
                                block_b="acl_scope",
                                stage_ids=(src_id, step.step_id),
                                message=(
                                    f"Restricted source step {src_id!r} ({src_scope!r}) "
                                    f"cannot train shared/org-wide step {step.step_id!r} "
                                    f"({effective_target!r}) without explicit "
                                    "weight_eligible: true clearance."
                                ),
                                remedy=(
                                    "Keep restricted data out of shared adapter weights, "
                                    f"scope the adapter to {src_scope!r}, or explicitly clear "
                                    "weight_eligible: true after declassification."
                                ),
                            )
                        )

        # Rule 11: verifier_hygiene / qualify on plain-text SFT dataset with no verifiable reward
        if step.kind in _VERIFIER_PREP_KINDS:
            has_verifiable = _has_verifiable_reward_in_step(step, pipeline)
            if not has_verifiable:
                # Check downstream/sibling steps for verifiable RL/harness targets
                downstream = [s for s in enabled_steps if s.step_id != step.step_id]
                has_verifiable = any(
                    _has_verifiable_reward_in_step(other, pipeline)
                    for other in downstream
                    if other.kind not in _OFFLINE_TRANSFORMS
                )
            if not has_verifiable:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="verifier_step_without_verifiable_reward",
                        block_a=step.kind,
                        block_b="dataset",
                        stage_ids=(step.step_id,),
                        message=(
                            f"{step.kind} (step {step.step_id!r}) requires a verifiable "
                            "reward or environment (harbor:, vf:, env:, or reward callable), "
                            "not a plain-text SFT dataset."
                        ),
                        remedy=(
                            "Supply a harbor:, vf:, or env: environment or a reward verifier, "
                            f"or remove {step.kind} for plain-text SFT."
                        ),
                    )
                )

        # Rules 12, 13, 16 (hardware kernels): CUDA harness GRPO, multi-GPU distill, NVFP4/FP8/MLX
        _check_hardware_kernels(step, pipeline, hw, findings)

        # Rule 14: judge:group: vs Verdict & Policy same-family guards + deterministic verifier caveat
        train_judge = _extract_group_judge_model(step, pipeline)
        if train_judge is not None or step.kind == "judge_group":
            if train_judge is not None:
                t_norm, t_family = _model_family(train_judge)
                if step_model:
                    p_norm, p_family = _model_family(step_model)
                    if t_norm == p_norm or (t_family and t_family == p_family):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="judge_group_same_family_as_policy",
                                block_a="judge_group",
                                block_b="policy_model",
                                stage_ids=(step.step_id,),
                                message=(
                                    f"Training group judge {train_judge!r} shares model "
                                    f"family {t_family!r} with policy model {step_model!r}, "
                                    "risking self-judging reward collapse."
                                ),
                                remedy=(
                                    "Select a group judge from a different model family than "
                                    "the policy being trained."
                                ),
                            )
                        )
                for verdict_step_id, v_judge in verdict_judges:
                    v_norm, v_family = _model_family(v_judge)
                    if t_norm == v_norm or (t_family and t_family == v_family):
                        findings.append(
                            CompatFinding(
                                level="incompatible",
                                code="judge_group_same_family_as_verdict",
                                block_a="judge_group",
                                block_b="eval_harness",
                                stage_ids=(
                                    (step.step_id, verdict_step_id)
                                    if verdict_step_id != step.step_id
                                    else (step.step_id,)
                                ),
                                message=(
                                    f"Training group judge {train_judge!r} shares model "
                                    f"family {t_family!r} with Verdict judge {v_judge!r}, "
                                    "which allows policy optimization to overfit the grader."
                                ),
                                remedy=(
                                    "Use a deterministic verifier or pick a Verdict judge from "
                                    "a different model family than the training reward judge."
                                ),
                            )
                        )
            if _pipeline_has_deterministic_verifier(step, enabled_steps, pipeline):
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="judge_group_with_deterministic_verifier",
                        block_a="judge_group",
                        block_b="deterministic_verifier",
                        stage_ids=(step.step_id,),
                        message=(
                            "judge:group: relative LLM judging is configured alongside an "
                            "existing deterministic verifier, adding judge variance and cost."
                        ),
                        remedy=(
                            "Use the deterministic verifier directly for training rewards "
                            "and reserve judge:group: for unverifiable rubric tasks."
                        ),
                        overridable=True,
                        spec_label="Degraded (Caveat)",
                    )
                )

        # Rule 15a: trace_sft after harness_refine / coopt
        if step.kind == "trace_sft":
            evolved_prior = [s for s in prior_steps if s.kind in ("harness_refine", "coopt")]
            if evolved_prior or step.config.get("after_harness_refine") is True or step.config.get("evolved_harness") is True:
                ref_block = evolved_prior[-1].kind if evolved_prior else "harness_refine"
                s_ids = (
                    (evolved_prior[-1].step_id, step.step_id)
                    if evolved_prior
                    else (step.step_id,)
                )
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="trace_sft_after_harness_refine",
                        block_a="trace_sft",
                        block_b=ref_block,
                        stage_ids=s_ids,
                        message=(
                            f"Full-trajectory imitation (trace_sft) placed after {ref_block} "
                            "frequently regresses performance under an evolved harness."
                        ),
                        remedy=(
                            "Use localized single-turn trace_repair or teacher-free on-policy "
                            "grpo / harness_adapter instead of full-trace trace_sft."
                        ),
                        overridable=True,
                        spec_label="Degraded (Caveat)",
                    )
                )

        # Rule 15b: grpo / harness_adapter base pass rate < 0.10 without warm-start
        if step.kind in ("grpo", "harness_adapter"):
            step_pr = _as_float(
                step.config.get("base_pass_rate")
                if step.config.get("base_pass_rate") is not None
                else (
                    step.config.get("qualify_pass_rate")
                    if step.config.get("qualify_pass_rate") is not None
                    else (
                        body.get("base_pass_rate")
                        if body.get("base_pass_rate") is not None
                        else (
                            qualify_pass_rate
                            if qualify_pass_rate is not None
                            else traits.base_pass_rate
                        )
                    )
                )
            )
            has_warm_start = bool(
                (prior_kinds & _WARM_START_KINDS)
                or step.config.get("warm_start") is True
                or step.config.get("warm_started") is True
                or step.config.get("init_adapter")
                or body.get("warm_start") is True
            )
            if step_pr is not None and step_pr < 0.10 and not has_warm_start:
                evolved_active = has_harness_opt or step.config.get("evolved_harness") is True
                remedy = (
                    "Warm-start with localized single-turn trace_repair (avoiding full-trace "
                    "trace_sft while harness_refine/coopt is active) before RL."
                    if evolved_active
                    else "Add a short trace warm-start (sft / trace_sft) on passing traces "
                    "before RL so prompt groups have nonzero reward variance."
                )
                findings.append(
                    CompatFinding(
                        level="degraded",
                        code="grpo_low_base_pass_rate",
                        block_a=step.kind,
                        block_b="qualify",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Base pass rate is {step_pr:.1%} (< 10%) on {step.kind} without "
                            "a warm-start, risking high all-fail zero-advantage groups."
                        ),
                        remedy=remedy,
                        overridable=True,
                        spec_label="Degraded (Caveat)",
                    )
                )

        # Rule 15d: sdft / sdpo / on-policy distill on thinking models (NEVER off-policy distill)
        is_on_policy_distill = step.kind in _ON_POLICY_DISTILL_KINDS or (
            step.kind == "distill"
            and bool(training.get("distill_on_policy") or step.config.get("distill_on_policy"))
        )
        if is_on_policy_distill and traits.is_thinking:
            findings.append(
                CompatFinding(
                    level="degraded",
                    code="on_policy_distill_thinking_advisory",
                    block_a=step.kind,
                    block_b="trsd_trust_region",
                    stage_ids=(step.step_id,),
                    message=(
                        f"On-policy distillation ({step.kind}) on a thinking/reasoning model "
                        "can trigger reasoning-length collapse; monitor chain-of-thought "
                        "health on dev and consider the opt-in trsd_trust_region toggle."
                    ),
                    remedy=(
                        "Track reasoning token counts on dev and enable opt-in "
                        "trsd_trust_region: true if thinking collapse appears (off-policy "
                        "distill is unaffected)."
                    ),
                    overridable=True,
                    spec_label="Degraded (Caveat)",
                )
            )

        # Rule 15e: distill, sdft, self_distill, sdpo, mopd pre-load guards
        _check_distillation_blocks(step, pipeline, traits, findings)

        # Rule 16: QLoRA x QAT
        quantization = str(body.get("quantization") or step.config.get("quantization") or "").strip().lower()
        qat_scheme = str(training.get("qat_scheme") or step.config.get("qat_scheme") or "").strip()
        is_qat = step.kind == "qat" or bool(qat_scheme)
        if is_qat and quantization in ("nf4", "affine4"):
            findings.append(
                CompatFinding(
                    level="incompatible",
                    code="qlora_with_qat",
                    block_a=f"quantization:{quantization}",
                    block_b="qat",
                    stage_ids=(step.step_id,),
                    message=(
                        f"QAT ({qat_scheme or step.kind}) cannot combine with 4-bit QLoRA "
                        f"({quantization}); fake-quant QAT requires 16-bit base weights."
                    ),
                    remedy=(
                        f"Drop quantization: {quantization} to train QAT on a 16-bit base, "
                        "or drop QAT and use PTQ export after QLoRA."
                    ),
                )
            )

        # Rule 16: Directional surgery x Pre-quantized weights & Single-stage Surgery x PTQ
        if step.kind in _SURGERY_KINDS:
            if quantization or traits.is_quantized:
                q_label = quantization or traits.quant_detail or "quantized"
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="surgery_on_quantized_weights",
                        block_a=step.kind,
                        block_b=f"quantized:{q_label}",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Directional surgery ({step.kind}) cannot run losslessly on "
                            f"pre-quantized weights ({q_label})."
                        ),
                        remedy=(
                            "Run surgery on the 16-bit base (or merge an adapter into 16-bit "
                            "first), then quantize afterward."
                        ),
                    )
                )
            if not pipeline.is_multi_step and _step_has_ptq_export(step):
                findings.append(
                    CompatFinding(
                        level="ordered",
                        code="surgery_before_ptq",
                        block_a=step.kind,
                        block_b=f"export:{_export_format_of(step)}",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Directional surgery ({step.kind}) must complete on 16-bit "
                            f"weights before {_export_format_of(step)} PTQ export."
                        ),
                        spec_label="Ordered",
                    )
                )

        # Rule 16: Live steering hook x GGUF / vLLM / MLX / TorchAO export
        if step.kind == "steer":
            has_later_export = any(
                s.kind == "quantize" or _step_has_ptq_export(s)
                for s in enabled_steps[step_idx + 1 :]
            )
            has_inline_export = _step_has_ptq_export(step)
            if has_later_export or has_inline_export:
                bake_val = step.config.get("bake")
                if bake_val is None:
                    bake_val = step.config.get("baked")
                if bake_val is None:
                    bake_val = step.config.get("bake_mode")
                live_only = bool(
                    step.config.get("live_only") is True
                    or str(step.config.get("mode") or "").strip().lower() == "live"
                )
                is_baked = (
                    not live_only
                    and bake_val not in (None, False, "", "none", "live", "false")
                )
                if not is_baked:
                    findings.append(
                        CompatFinding(
                            level="incompatible",
                            code="unbaked_live_steer_export",
                            block_a="steer",
                            block_b="export",
                            stage_ids=(step.step_id,),
                            message=(
                                "Live steering hooks run only on warm PyTorch/Studio models "
                                "and cannot be exported directly to GGUF, vLLM, TorchAO, or MLX."
                            ),
                            remedy=(
                                "Bake the steering direction into weights or an adapter "
                                "(bake: adapter or bake: merged) before exporting."
                            ),
                            spec_label="Conditional",
                        )
                    )
                else:
                    findings.append(
                        CompatFinding(
                            level="ordered",
                            code="steer_baked_before_export",
                            block_a="steer",
                            block_b="export",
                            stage_ids=(step.step_id,),
                            message=(
                                f"Steering direction is baked ({bake_val!r}) prior to "
                                "quantized export."
                            ),
                            spec_label="Conditional",
                        )
                    )

        # Rule 16: Offline Weight Rotation x non-absorbable trait / pre-quantized weights
        if step.kind == "rotate":
            if traits.rotation_absorbable is False:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="rotation_unsupported_architecture",
                        block_a="rotate",
                        block_b="model_traits",
                        stage_ids=(step.step_id,),
                        message=(
                            "Offline weight rotation requires absorbable RMSNorm/residual "
                            "symmetry; this model architecture cannot absorb rotations "
                            "offline without corrupting weights."
                        ),
                        remedy=(
                            "Remove the rotate step and export directly with calibration "
                            "(--imatrix or --target-vram)."
                        ),
                        spec_label="Ordered + Trait-Checked",
                    )
                )
            if quantization or traits.is_quantized:
                q_label = quantization or traits.quant_detail or "quantized"
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="rotate_on_quantized_weights",
                        block_a="rotate",
                        block_b=f"quantized:{q_label}",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Offline weight rotation requires 16-bit weights and cannot "
                            f"run on pre-quantized weights ({q_label})."
                        ),
                        remedy="Run rotate on a 16-bit checkpoint before PTQ quantization.",
                        spec_label="Ordered + Trait-Checked",
                    )
                )

        # Rule 16: VLM x text-only quantized exporters (GGUF / TorchAO / vLLM / MLX)
        if traits.is_vlm and _step_has_ptq_export(step):
            exp_fmt = _export_format_of(step) or ("quantize" if step.kind == "quantize" else "export")
            multimodal_ok = bool(
                step.config.get("multimodal_export") is True
                or export_sec.get("multimodal_export") is True
            )
            if not multimodal_ok:
                findings.append(
                    CompatFinding(
                        level="incompatible",
                        code="vlm_text_only_exporter",
                        block_a="vlm",
                        block_b=f"export:{exp_fmt}",
                        stage_ids=(step.step_id,),
                        message=(
                            f"Vision-language models with an image processor cannot use "
                            f"text-only quantized exporter {exp_fmt!r}."
                        ),
                        remedy=(
                            "Export as a LoRA adapter (format: adapter) or merged 16-bit "
                            "checkpoint instead; LoRA export and text-tower surgery remain "
                            "compatible."
                        ),
                    )
                )

        # Rule 16: Chunked Fused Adaptive KL safe fallback
        _check_chunked_kl_fallback(step, pipeline, hw, findings)

        # Rule 17: shared-backbone MoE LoRA & zero-merge init_adapter_path guards
        _check_shared_backbone_and_init_adapter(step, pipeline, findings)

    # Rule 16: Sub-4-bit QAT <-> Export grid pairing & Sub-3-bit uniform PTQ caveats
    _check_sub4bit_qat_and_ptq(enabled_steps, pipeline, findings)

    # Rule 16: Standalone eval / diff / quantized verdict -> compatible
    if all(s.kind in _VERIFICATION_KINDS for s in enabled_steps) and not any(
        f.level == "incompatible" for f in findings
    ):
        findings.append(
            CompatFinding(
                level="compatible",
                code="standalone_eval_compatible",
                block_a=enabled_steps[0].kind,
                block_b="external_checkpoint",
                stage_ids=tuple(s.step_id for s in enabled_steps),
                message=(
                    "Standalone verification runs directly on any local or Hugging Face "
                    "checkpoint without requiring Actuator training."
                ),
                spec_label="Compatible (Standalone)",
            )
        )

    if not findings:
        findings.append(
            CompatFinding(
                level="compatible",
                code="recipe_compatible",
                block_a=enabled_steps[0].kind or "recipe",
                block_b=enabled_steps[-1].kind or "recipe",
                stage_ids=tuple(s.step_id for s in enabled_steps),
                message="All enabled blocks passed compatibility, ordering, and ACL checks.",
            )
        )

    return CompatReport(findings=_dedupe_findings(findings))
