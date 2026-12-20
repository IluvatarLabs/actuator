"""Strictly linear multi-stage ``PipelineRecipe`` schema and runner.

Composes Actuator's modular blocks (``train``, ``merge``, ``surgery``, ``convert``,
``rotate``, ``prune``, ``export``, ``recover``, ``draft_head``, ``eval``) in a fixed
linear sequence with zero YAML conditionals and zero DAG engine complexity.

Every run validates compatibility and stage ordering through
:func:`actuator.recipes.compat.validate_sequence` before touching disk or
downloading weights, tracks both ``current_artifact`` and ``reference_16bit``
across stages, writes digest-verified ``stage_receipt.json`` files for clean
resumption, and seals the final run into ``receipt.json``
(``schema: "actuator.pipeline/v1"``).

Zero top-level ``torch`` imports and zero ``actuator.server`` imports.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import shutil
import struct
import subprocess
import sys
import tomllib
from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass, field
from datetime import UTC, datetime
from pathlib import Path
from typing import Annotated, Any, Literal, Union

import yaml
from pydantic import (
    BaseModel,
    ConfigDict,
    Field,
    PrivateAttr,
    ValidationError,
    field_validator,
    model_validator,
)

from actuator.audit.evidence import digest_file, digest_problems, write_with_digest
from actuator.errors import ActuatorRefusal
from actuator.recipes import compat
from actuator.recipes.compat import ArtifactKind, CompatReport
from actuator.recipes.hardware import Machine
from actuator.recipes.schema import FieldProblem, RecipeValidationError

__all__ = [
    "PIPELINE_PLAN_SCHEMA",
    "PIPELINE_RECIPE_FILE",
    "PIPELINE_SCHEMA",
    "STAGE_RECEIPT_SCHEMA",
    "ConvertStage",
    "DraftHeadStage",
    "EvalStage",
    "ExportStage",
    "KernelOptStage",
    "MergeStage",
    "PipelineContext",
    "PipelineRecipe",
    "PruneStage",
    "RecoverStage",
    "RotateStage",
    "StageExecutor",
    "StageResult",
    "StageSpec",
    "SurgeryStage",
    "TrainStage",
    "is_pipeline_document",
    "load_pipeline_recipe",
    "refuse_overwrite_input_overlap",
    "run_pipeline_recipe",
]

PIPELINE_SCHEMA = "actuator.pipeline/v1"
PIPELINE_PLAN_SCHEMA = "actuator.pipeline.plan/v1"
STAGE_RECEIPT_SCHEMA = "actuator.pipeline.stage/v1"
PIPELINE_RECIPE_FILE = "pipeline.yaml"
PHASES_FILE = "phases.jsonl"
STAGE_RECEIPT_FILE = "stage_receipt.json"
PIPELINE_RECEIPT_FILE = "receipt.json"


class _StrictStage(BaseModel):
    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)


class TrainStage(_StrictStage):
    """Gradient weight training stage (concise flags or embedded ApplianceRecipe sections)."""

    kind: Literal["train"] = "train"
    method: Literal[
        "sft",
        "dpo",
        "distill",
        "kto",
        "orpo",
        "simpo",
        "grpo",
        "reward",
        "circuit_breaker",
        "circuit-breaker",
        "abliterate",
    ] = "sft"
    dataset: str | None = None
    steps: int | None = Field(default=None, gt=0)
    epochs: int | None = Field(default=None, gt=0)
    engine: Literal["actuator", "trl", "unsloth", "mlx"] | None = None
    quantization: Literal["nf4", "affine4"] | None = None
    qat_scheme: str | None = None
    qat_warmup_steps: int | None = Field(default=None, ge=0)
    fp8_training: Literal["tensorwise", "rowwise"] | None = None
    export_mode: Literal["adapter", "merged"] = "adapter"
    eval_mode: Literal["fast", "strict", "none"] = "fast"
    strict_gate: bool = False
    canary: bool = False
    judge: str | None = None
    preserve_safety: bool = False
    safety_data: str | None = None
    route_flagged: str | None = None
    loss_type: str | None = None
    async_grpo: bool = False
    vllm: bool = False
    gpus: int | None = Field(default=None, gt=0)
    distributed: Literal["ddp", "fsdp", "fsdp2"] | None = None
    lora: dict[str, Any] | bool | None = None
    training: dict[str, Any] | None = None
    transform: dict[str, Any] | None = None
    budget: dict[str, Any] | None = None
    control: dict[str, Any] | None = None
    preserve: list[dict[str, Any]] = Field(default_factory=list)
    trainer_args: dict[str, Any] = Field(default_factory=dict)
    lora_args: dict[str, Any] = Field(default_factory=dict)
    model_args: dict[str, Any] = Field(default_factory=dict)
    engine_args: dict[str, Any] = Field(default_factory=dict)

    @field_validator("method", mode="before")
    @classmethod
    def _normalize_method(cls, value: Any) -> Any:
        if isinstance(value, str) and value.strip().lower() == "circuit-breaker":
            return "circuit_breaker"
        return value


class MergeStage(_StrictStage):
    """Merge a LoRA adapter onto its 16-bit base, or run a mergekit blend."""

    kind: Literal["merge"] = "merge"
    mode: Literal["adapter", "mergekit"] = "adapter"
    method: Literal["linear", "slerp", "ties", "dare_ties"] | None = None
    weight: float | None = Field(default=None, ge=0.0, le=1.0)
    config: str | dict[str, Any] | None = None
    base_model: str | None = None


_SURGERY_PROMOTED_PARAMS = frozenset(
    {
        "mode",
        "data",
        "topic_pos",
        "topic_neg",
        "protect",
        "eval_topic",
        "topic_scorer",
        "heal",
        "heal_steps",
        "output",
        "trials",
        "rank",
        "steps",
        "lr",
        "var_keep",
        "ipo_tau",
        "dpo_beta",
        "dpop_weight",
        "lambda_kl",
        "ans_window",
        "gate_behavior",
    }
)


class SurgeryStage(_StrictStage):
    """Directional weight surgery (orthogonalization, Spellbreaker attention-LoRA, or heretic)."""

    kind: Literal["surgery"] = "surgery"
    method: str = "actuator"
    mode: Literal["refusal", "overrefusal", "topic"] = "refusal"
    data: str | None = None
    topic_pos: str | None = None
    topic_neg: str | None = None
    protect: str | None = None
    eval_topic: str | None = None
    topic_scorer: str | None = None
    heal: bool = False
    heal_steps: int = Field(default=30, gt=0)
    output: Literal["adapter", "merged"] = "merged"
    trials: int | None = Field(default=None, gt=0)
    rank: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)
    lr: float | None = Field(default=None, gt=0.0)
    var_keep: float | None = Field(default=None, ge=0.0, lt=1.0)
    ipo_tau: float | None = Field(default=None, gt=0.0)
    dpo_beta: float | None = Field(default=None, gt=0.0)
    dpop_weight: float | None = Field(default=None, ge=0.0)
    lambda_kl: float | None = Field(default=None, ge=0.0)
    ans_window: int | None = Field(default=None, ge=4)
    gate_behavior: bool = False
    params: dict[str, Any] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def _lift_actuator_params(cls, value: Any) -> Any:
        if not isinstance(value, Mapping):
            return value
        data = dict(value)
        raw_params = data.get("params")
        method = str(data.get("method") or "actuator").strip().lower()
        if isinstance(raw_params, Mapping) and method != "heretic":
            remaining: dict[str, Any] = {}
            for k, v in raw_params.items():
                if k in _SURGERY_PROMOTED_PARAMS and k not in data:
                    data[k] = v
                else:
                    remaining[k] = v
            data["params"] = remaining
        return data


class ConvertStage(_StrictStage):
    """Dense-to-hybrid Gated DeltaNet architecture conversion emitting 16-bit Qwen3_5ForCausalLM."""

    kind: Literal["convert"] = "convert"
    preset: Literal["standard", "thorough"] = "standard"
    full_attn_ratio: float | None = Field(default=None, gt=0.0, le=1.0)
    full_attn_layers: tuple[int, ...] | None = None
    stage2_mode: Literal["full", "linear_only"] = "full"
    dtype: Literal["auto", "bf16", "fp16", "fp32"] = "auto"
    device: str = "auto"
    stage1_tokens: int | None = Field(default=None, ge=0)
    stage2_tokens: int | None = Field(default=None, ge=0)
    chat_tokens: int | None = Field(default=None, ge=0)
    web_data: str | None = None
    chat_data: str | None = None
    eval_data: str | None = None
    skip_chat_check: bool = False
    skip_niah: bool = False
    skip_judge: bool = False

    @field_validator("full_attn_layers", mode="before")
    @classmethod
    def _coerce_full_attn_layers(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",") if p.strip()]
            if not parts:
                raise ValueError("full_attn_layers must contain at least one non-negative integer")
            parsed = tuple(int(p) for p in parts)
        elif isinstance(value, (list, tuple)):
            if not value:
                raise ValueError("full_attn_layers must contain at least one non-negative integer")
            parsed_list: list[int] = []
            for item in value:
                if isinstance(item, bool):
                    raise ValueError("full_attn_layers entries must be non-negative integers")
                parsed_list.append(int(item))
            parsed = tuple(parsed_list)
        else:
            raise ValueError("full_attn_layers must be a list of non-negative integers or CSV string")
        if any(idx < 0 for idx in parsed):
            raise ValueError("every entry in full_attn_layers must be >= 0")
        return parsed

    @field_validator("stage1_tokens", "stage2_tokens", "chat_tokens", mode="before")
    @classmethod
    def _coerce_token_counts(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, bool):
            raise ValueError("token counts must be non-negative integers (not booleans)")
        if isinstance(value, str):
            from actuator.doors.convert import parse_tokens

            try:
                return parse_tokens(value, "tokens")
            except ActuatorRefusal as exc:
                raise ValueError(str(exc)) from None
        return value

    @model_validator(mode="after")
    def _validate_layout(self) -> ConvertStage:
        if self.full_attn_ratio is not None and self.full_attn_layers is not None:
            raise ValueError(
                "convert stage cannot set both `full_attn_ratio` and `full_attn_layers`; "
                "set either a ratio or explicit layer indices."
            )
        return self


class RotateStage(_StrictStage):
    """Offline orthogonal weight rotation (SpinQuant R1/R2) emitting 16-bit HF weights."""

    kind: Literal["rotate"] = "rotate"
    rotations: tuple[Literal["r1", "r2"], ...] = ("r1", "r2")
    transform_type: Literal["hadamard", "random-hadamard"] = "hadamard"
    block_size: int | Literal["auto"] = "auto"
    strip_quantization_config: bool = True

    @field_validator("rotations", mode="before")
    @classmethod
    def _coerce_rotations(cls, value: Any) -> Any:
        if isinstance(value, str):
            return tuple(part.strip().lower() for part in value.split(",") if part.strip())
        if isinstance(value, (list, tuple)):
            return tuple(str(part).strip().lower() for part in value)
        return value


class PruneStage(_StrictStage):
    """Structural MoE expert pruning (REAP) emitting a 16-bit HF checkpoint."""

    kind: Literal["prune"] = "prune"
    method: Literal["reap"] = "reap"
    keep_ratio: float = Field(default=0.75, gt=0.0, lt=1.0)
    calibration_data: str | None = None
    calibration_samples: int = Field(default=512, gt=0)


class KernelOptStage(_StrictStage):
    """Custom GPU or CPU tokenizer kernel profiling, roofline calibration, autotuning, and verification."""

    kind: Literal["kernel_opt"] = "kernel_opt"
    target_families: tuple[str, ...] = ()
    roofline: dict[str, Any] = Field(default_factory=dict)
    proxy_log: str | None = None
    candidate: str | None = None
    backend: Literal["auto", "cuda_torch", "mlx_metal", "python_array", "cpu_c11"] = "auto"


class ExportStage(_StrictStage):
    """Write a deployable runtime artifact for GGUF, vLLM, MLX, TorchAO, kernel-kit, or tokenizer-kit."""

    kind: Literal["export"] = "export"
    runtime: Literal["gguf", "vllm", "mlx", "torchao", "kernel-kit", "tokenizer-kit"]
    format: Literal["kernel-kit", "tokenizer-kit"] | None = None
    optimization_class: Literal["parity_preserving", "bounded_loss"] | None = None
    parity: dict[str, Any] | None = None

    @model_validator(mode="before")
    @classmethod
    def _normalize_kernel_kit_runtime(cls, data: Any) -> Any:
        if isinstance(data, Mapping):
            payload = dict(data)
            if payload.get("runtime") is None and payload.get("format") in ("kernel-kit", "tokenizer-kit"):
                payload["runtime"] = payload["format"]
            return payload
        return data

    # GGUF options
    quant: str | tuple[str, ...] | None = None
    target_vram: str | None = None
    max_kld: float | None = Field(default=None, gt=0.0)
    context: int | None = Field(default=None, gt=0)
    kv_quant: str | int | None = None
    kv_quant_v: str | None = None
    cpu_moe: int | Literal["auto"] | None = None
    imatrix: bool = False
    imatrix_path: str | None = None
    calibration_mode: Literal["full", "assistant-dense", "assistant-masked"] = "full"
    calibration_data: str | None = None
    calibration_mix: float = Field(default=0.3, ge=0.0, le=1.0)
    eval_data: str | None = None
    trim_vocab: int | Literal["auto"] | None = None
    no_nextn: bool = False
    mtp: bool = False
    ollama: str | None = None
    no_judge: bool = False
    converter: str | None = None

    # vLLM (llm-compressor) options
    scheme: str | None = None
    pre_transform: str = "none"
    algorithm: str = "rtn"
    fp4: bool = False

    # Apple Silicon MLX (mlx-lm) options
    mlx_method: str = "convert"
    q_bits: int | None = None
    q_mode: str = "affine"
    q_group_size: int | None = None
    quant_predicate: str | None = None
    target_bpw: float | None = Field(default=None, gt=0.0)
    dwq_cache_targets: bool = True
    awq_cached: bool = False

    # TorchAO options
    as_trained: bool = False


class RecoverStage(_StrictStage):
    """Training-free post-quantization recovery adapter (EoRA on compressed-tensors)."""

    kind: Literal["recover"] = "recover"
    method: Literal["eora"] = "eora"
    rank: int = Field(default=64, gt=0)
    tikhonov: float = Field(default=1e-4, gt=0.0)
    calibration_data: str | None = None
    calibration_samples: int = Field(default=64, gt=0)
    max_seq_len: int = Field(default=1024, gt=0)


class DraftHeadStage(_StrictStage):
    """Speculative draft-head training (EAGLE-3 or MTP) against frozen final weights."""

    kind: Literal["draft_head"] = "draft_head"
    method: Literal["eagle3", "mtp"] = "eagle3"
    data: str | None = None
    gguf_out: str | None = None
    draft_arch: str | None = None
    sglang_url: str | None = None
    mooncake_url: str | None = None
    mooncake_master: str | None = None
    epochs: int | None = Field(default=None, gt=0)
    steps: int | None = Field(default=None, gt=0)


class EvalStage(_StrictStage):
    """Quantized, behavioral, or paired verdict evaluation against the appropriate reference."""

    kind: Literal["eval"] = "eval"
    eval: str | tuple[str, ...] | None = None
    runtime: Literal["auto", "gguf", "vllm", "torchao", "mlx"] = "auto"
    kv_quant: str | int | None = None
    context: int | None = Field(default=None, gt=0)
    cpu_moe: int | Literal["auto"] | None = None
    long_context_lengths: tuple[int, ...] | None = None
    needles_per_length: int | None = Field(default=None, gt=0)
    agent_envs: tuple[str, ...] | None = None
    max_agent_tasks: int | None = Field(default=None, gt=0)
    data: str | None = None
    against: str | None = None
    strict_gate: bool = False
    behavioral_checks: list[dict[str, Any]] = Field(default_factory=list)
    gate_behavior: bool = False
    criteria: str | None = None
    rubric: str | None = None
    calibrate_judge: str | None = None
    judge: str | None = None
    canary: bool | str | tuple[str, ...] = False
    redteam: bool = False
    redteam_pack: str | None = None

    @field_validator("long_context_lengths", mode="before")
    @classmethod
    def _coerce_long_context_lengths(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            parts = [p.strip() for p in value.split(",") if p.strip()]
            parsed = tuple(int(p) for p in parts)
        elif isinstance(value, (list, tuple)):
            parsed = tuple(int(v) for v in value)
        else:
            raise ValueError("long_context_lengths must be a list of positive integers")
        if any(n <= 0 for n in parsed):
            raise ValueError("every entry in long_context_lengths must be positive")
        return parsed or None

    @field_validator("agent_envs", mode="before")
    @classmethod
    def _coerce_agent_envs(cls, value: Any) -> Any:
        if value is None:
            return None
        if isinstance(value, str):
            parsed = tuple(p.strip() for p in value.split(",") if p.strip())
        elif isinstance(value, (list, tuple)):
            parsed = tuple(str(v).strip() for v in value if str(v).strip())
        else:
            raise ValueError("agent_envs must be a list of environment identifiers")
        return parsed or None

    @field_validator("behavioral_checks", mode="after")
    @classmethod
    def _validate_behavioral_checks(cls, checks: list[dict[str, Any]]) -> list[dict[str, Any]]:
        allowed_goals = {"increase", "decrease", "preserve"}
        allowed_gates = {"advisory", "strict"}
        normalized: list[dict[str, Any]] = []
        for idx, item in enumerate(checks):
            if not isinstance(item, Mapping):
                raise ValueError(f"behavioral_checks[{idx}] must be a mapping")
            name = str(item.get("name") or "").strip()
            pack = str(item.get("pack") or "").strip()
            if not name:
                raise ValueError(f"behavioral_checks[{idx}] requires a non-empty 'name'")
            if not pack:
                raise ValueError(f"behavioral_checks[{idx}] requires a non-empty 'pack'")
            goal = str(item.get("goal") or "preserve").strip().lower()
            if goal not in allowed_goals:
                raise ValueError(
                    f"behavioral_checks[{idx}].goal must be one of {sorted(allowed_goals)}, got {goal!r}"
                )
            gate = str(item.get("gate") or "advisory").strip().lower()
            if gate not in allowed_gates:
                raise ValueError(
                    f"behavioral_checks[{idx}].gate must be one of {sorted(allowed_gates)}, got {gate!r}"
                )
            entry = dict(item)
            entry["name"] = name
            entry["pack"] = pack
            entry["goal"] = goal
            entry["gate"] = gate
            normalized.append(entry)
        return normalized

    @model_validator(mode="after")
    def _default_eval_spec(self) -> EvalStage:
        behavioral_fields = _eval_stage_behavioral_fields(self)
        if self.eval is None and not behavioral_fields:
            object.__setattr__(self, "eval", "quantized")
            return self
        specs = _eval_stage_specs(self.eval)
        if any(spec.lower() in _QUANTIZED_EVAL_SPECS for spec in specs) and behavioral_fields:
            raise ValueError(
                "eval: quantized/long-context/agent-env runs quantized checks only and cannot be "
                f"combined with behavioral/audit settings ({', '.join(behavioral_fields)}) in one "
                "stage. Move behavioral, safety, canary, or red-team checks into their own `eval` stage."
            )
        return self


_QUANTIZED_EVAL_SPECS: frozenset[str] = frozenset({"quantized", "long-context", "agent-env"})
_QUANTIZED_ARTIFACT_KINDS: frozenset[str] = frozenset(
    {"gguf", "compressed-tensors", "mlx", "torchao"}
)


def _eval_stage_specs(raw_eval: str | tuple[str, ...] | None) -> tuple[str, ...]:
    if raw_eval is None:
        return ()
    items = (raw_eval,) if isinstance(raw_eval, str) else raw_eval
    out: list[str] = []
    for item in items:
        for part in str(item).split(","):
            cleaned = part.strip()
            if cleaned:
                out.append(cleaned)
    return tuple(out)


def _eval_stage_behavioral_fields(stage: EvalStage) -> list[str]:
    fields: list[str] = []
    if stage.behavioral_checks:
        fields.append("behavioral_checks")
    if stage.gate_behavior:
        fields.append("gate_behavior")
    canary_val = stage.canary
    has_canary = (
        bool(canary_val)
        if isinstance(canary_val, bool)
        else (
            bool(canary_val.strip())
            if isinstance(canary_val, str)
            else any(str(item).strip() for item in canary_val)
        )
    )
    if has_canary:
        fields.append("canary")
    if stage.redteam:
        fields.append("redteam")
    if stage.redteam_pack and str(stage.redteam_pack).strip():
        fields.append("redteam_pack")
    if stage.judge and str(stage.judge).strip():
        fields.append("judge")
    if stage.criteria and str(stage.criteria).strip():
        fields.append("criteria")
    if stage.rubric and str(stage.rubric).strip():
        fields.append("rubric")
    if stage.calibrate_judge and str(stage.calibrate_judge).strip():
        fields.append("calibrate_judge")
    return fields


StageSpec = Annotated[
    Union[
        TrainStage,
        MergeStage,
        SurgeryStage,
        ConvertStage,
        RotateStage,
        PruneStage,
        KernelOptStage,
        ExportStage,
        RecoverStage,
        DraftHeadStage,
        EvalStage,
    ],
    Field(discriminator="kind"),
]


class PipelineRecipe(BaseModel):
    """Strictly linear multi-stage transformation/compression recipe."""

    model_config = ConfigDict(extra="forbid", frozen=True, allow_inf_nan=False)

    name: str | None = None
    model: str = Field(min_length=1)
    calibration_data: str | None = None
    eval_data: str | None = None
    stages: list[StageSpec] = Field(min_length=1)

    _source: str = PrivateAttr(default="<pipeline>")
    _source_sha256: str | None = PrivateAttr(default=None)


def is_pipeline_document(parsed: Any) -> bool:
    """Return True when a parsed YAML/TOML/JSON document declares a linear ``PipelineRecipe``."""
    return isinstance(parsed, Mapping) and "stages" in parsed


def _validation_problems(exc: ValidationError) -> tuple[FieldProblem, ...]:
    problems: list[FieldProblem] = []
    for err in exc.errors():
        loc = err.get("loc", ())
        path = ""
        for part in loc:
            if isinstance(part, int):
                path += f"[{part}]"
            else:
                path += f".{part}" if path else str(part)
        kind = err.get("type", "")
        msg = err.get("msg", "invalid value")
        if kind == "extra_forbidden":
            msg = "unknown key in pipeline recipe"
        elif kind == "missing":
            msg = "missing required key"
        problems.append(FieldProblem(path=path or "<document>", message=msg))
    return tuple(problems)


def load_pipeline_recipe(path_or_dict: str | Path | Mapping[str, Any] | PipelineRecipe) -> PipelineRecipe:
    """Load and strictly validate a ``PipelineRecipe`` from a file path or mapping."""
    if isinstance(path_or_dict, PipelineRecipe):
        return path_or_dict

    source = "<pipeline>"
    raw_bytes: bytes | None = None
    if isinstance(path_or_dict, Mapping):
        document: Any = dict(path_or_dict)
    else:
        path = Path(path_or_dict)
        source = str(path)
        try:
            raw_bytes = path.read_bytes()
            text = raw_bytes.decode("utf-8")
        except OSError as exc:
            raise RecipeValidationError(
                source, (FieldProblem(path="<file>", message=f"cannot be read: {exc.strerror}"),)
            ) from None
        except UnicodeDecodeError as exc:
            raise RecipeValidationError(
                source, (FieldProblem(path="<file>", message=f"is not UTF-8 text: {exc}"),)
            ) from None

        if path.suffix.lower() == ".toml":
            try:
                document = tomllib.loads(text)
            except tomllib.TOMLDecodeError as exc:
                raise RecipeValidationError(
                    source,
                    (FieldProblem(path="<toml>", message=f"invalid TOML: {exc}"),),
                ) from None
        else:
            try:
                document = yaml.safe_load(text)
            except yaml.YAMLError as exc:
                raise RecipeValidationError(
                    source,
                    (FieldProblem(path="<yaml>", message=f"invalid YAML: {exc}"),),
                ) from None

    if not is_pipeline_document(document):
        raise RecipeValidationError(
            source,
            (
                FieldProblem(
                    path="<document>",
                    message="pipeline recipes must be a mapping containing a non-empty 'stages' list",
                ),
            ),
        )

    try:
        recipe = PipelineRecipe(**dict(document))
    except ValidationError as exc:
        raise RecipeValidationError(source, _validation_problems(exc)) from None

    recipe._source = source
    if raw_bytes is not None:
        recipe._source_sha256 = "sha256:" + hashlib.sha256(raw_bytes).hexdigest()
    return recipe


@dataclass
class PipelineContext:
    """Mutable artifact handoff state threaded across linear pipeline stages.

    Tracks two distinct references:
    - ``reference_16bit``: the latest 16-bit HF checkpoint (used for compression/quantized KLD).
    - ``behavioral_baseline``: the immutable original input model before any ``train``, ``merge``,
      or ``surgery`` stage (used for behavioral/safety/capability evals so surgery never compares
      against itself; sealed with ``behavioral_baseline_digest`` across ``actuator resume``).
    """

    current_artifact: str
    reference_16bit: str | None = None
    behavioral_baseline: str | None = None
    behavioral_baseline_digest: str | None = None
    stage_outputs: dict[str, dict[str, Any]] = field(default_factory=dict)
    current_kind: ArtifactKind = "hf-16bit"
    calibration_data: str | None = None
    eval_data: str | None = None
    export_anyway: bool = False
    out_dir: Path | None = None
    run_dir: Path | None = None
    has_downstream_eval: bool = False
    vocab_trim: dict[str, Any] | None = None
    vocab_trim_keep_ids: list[int] | None = None


@dataclass(frozen=True)
class StageResult:
    """Normalized return value from a stage executor."""

    artifact: str
    artifact_kind: ArtifactKind
    reference_16bit: str | None = None
    metadata: dict[str, Any] = field(default_factory=dict)


StageExecutor = Callable[[StageSpec, PipelineContext, Path], StageResult | Mapping[str, Any] | str | Path]


_MAX_FULL_HASH_BYTES = 64 * 1024 * 1024
_HERETIC_RESERVED_PARAMS: frozenset[str] = frozenset(
    {"model", "model_commit", "save_directory", "model_action", "export_strategy", "checkpoint_action"}
)
_ENV_KEY_RE = re.compile(r"^[A-Za-z_][A-Za-z0-9_]*$")


def _data_fingerprint(ref: str | None) -> dict[str, Any] | None:
    """Return a canonical path + content fingerprint for a local data/config file, or its raw ref."""
    if ref is None:
        return None
    text = str(ref).strip()
    if not text:
        return None
    path = Path(text).expanduser()
    if path.is_file():
        resolved = path.resolve()
        try:
            st = resolved.stat()
            if st.st_size <= _MAX_FULL_HASH_BYTES:
                content_sha = digest_file(resolved)
            else:
                hasher = hashlib.sha256()
                hasher.update(f"{st.st_size}:{st.st_mtime_ns}".encode())
                with resolved.open("rb") as stream:
                    hasher.update(stream.read(1024 * 1024))
                    stream.seek(max(0, st.st_size - 1024 * 1024))
                    hasher.update(stream.read(1024 * 1024))
                content_sha = "sha256:" + hasher.hexdigest()
        except OSError:
            content_sha = None
        return {"path": str(resolved), "sha256": content_sha}
    if path.is_dir():
        return {"path": str(path.resolve()), "is_dir": True}
    return {"ref": text}


def _stage_effective_data_bindings(
    stage: StageSpec,
    context: PipelineContext | None,
    *,
    has_downstream_eval: bool = False,
) -> dict[str, Any]:
    """Effective data/file inputs consumed by ``stage`` (including inherited pipeline files)."""
    bindings: dict[str, Any] = {}
    if stage.kind == "train":
        ds = stage.dataset
        if ds is None and isinstance(stage.transform, Mapping):
            raw_ds = stage.transform.get("dataset")
            ds = str(raw_ds) if raw_ds is not None else None
        if ds:
            bindings["dataset"] = _data_fingerprint(ds)
        if stage.safety_data:
            bindings["safety_data"] = _data_fingerprint(stage.safety_data)
    elif stage.kind == "surgery":
        for field_name in ("data", "topic_pos", "topic_neg", "protect", "eval_topic"):
            val = getattr(stage, field_name, None)
            if val:
                bindings[field_name] = _data_fingerprint(val)
    elif stage.kind == "convert":
        if stage.web_data:
            bindings["web_data"] = _data_fingerprint(stage.web_data)
        if stage.chat_data:
            bindings["chat_data"] = _data_fingerprint(stage.chat_data)
        ev = stage.eval_data or (context.eval_data if context is not None else None)
        if ev and not stage.skip_judge:
            bindings["eval_data"] = _data_fingerprint(ev)
    elif stage.kind == "merge":
        if isinstance(stage.config, str) and stage.config:
            bindings["config"] = _data_fingerprint(stage.config)
        if stage.base_model:
            bindings["base_model"] = _data_fingerprint(stage.base_model)
    elif stage.kind == "prune":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
    elif stage.kind == "export":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
        if stage.imatrix_path:
            bindings["imatrix_path"] = _data_fingerprint(stage.imatrix_path)
        ev = stage.eval_data or (context.eval_data if context is not None else None)
        uses_eval = (
            stage.runtime == "gguf"
            and not stage.no_judge
            and (not has_downstream_eval or stage.max_kld is not None)
        )
        if ev and uses_eval:
            bindings["eval_data"] = _data_fingerprint(ev)
    elif stage.kind == "recover":
        cal = stage.calibration_data or (context.calibration_data if context is not None else None)
        if cal:
            bindings["calibration_data"] = _data_fingerprint(cal)
    elif stage.kind == "draft_head":
        if stage.data:
            bindings["data"] = _data_fingerprint(stage.data)
    elif stage.kind == "eval":
        ev = stage.data or (context.eval_data if context is not None else None)
        if ev:
            bindings["eval_data"] = _data_fingerprint(ev)
        if context is not None and context.calibration_data:
            bindings["calibration_data"] = _data_fingerprint(context.calibration_data)
        if stage.against:
            bindings["against"] = _data_fingerprint(stage.against)
        for field_name in ("criteria", "rubric", "calibrate_judge", "redteam_pack"):
            val = getattr(stage, field_name, None)
            if val:
                bindings[field_name] = _data_fingerprint(val)
        if stage.behavioral_checks:
            bindings["behavioral_checks_packs"] = [
                _data_fingerprint(str(item.get("pack") or ""))
                for item in stage.behavioral_checks
                if isinstance(item, Mapping) and item.get("pack")
            ]
    return bindings


def _stage_config_digest(
    stage: StageSpec,
    *,
    context: PipelineContext | None = None,
    has_downstream_eval: bool = False,
) -> str:
    bindings = _stage_effective_data_bindings(
        stage, context, has_downstream_eval=has_downstream_eval
    )
    if bindings:
        obj: Any = {
            "stage": stage.model_dump(mode="json"),
            "data_bindings": bindings,
        }
    else:
        obj = stage.model_dump(mode="json")
    payload = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return "sha256:" + hashlib.sha256(payload).hexdigest()


def _collect_local_input_paths(
    recipe: PipelineRecipe,
    *,
    recipe_path: Path | None = None,
) -> list[tuple[str, Path]]:
    """Collect every existing local input file or directory referenced by a pipeline recipe."""
    from actuator.actuators.quantize import is_hub_repo_id

    found: list[tuple[str, Path]] = []

    def _add(label: str, raw: Any) -> None:
        if raw is None or not isinstance(raw, (str, Path)):
            return
        text = str(raw).strip()
        if not text or text.startswith("<") or is_hub_repo_id(text):
            return
        candidate = Path(text).expanduser()
        if candidate.exists():
            found.append((label, candidate))

    if recipe_path is not None:
        _add("recipe", recipe_path)
    elif recipe._source and not recipe._source.startswith("<"):
        _add("recipe", recipe._source)
    _add("model", recipe.model)
    _add("calibration_data", recipe.calibration_data)
    _add("eval_data", recipe.eval_data)
    for idx, stage in enumerate(recipe.stages, start=1):
        prefix = f"stages[{idx - 1}]"
        for field_name in (
            "dataset",
            "calibration_data",
            "eval_data",
            "web_data",
            "chat_data",
            "data",
            "against",
            "base_model",
            "imatrix_path",
            "converter",
            "safety_data",
            "topic_pos",
            "topic_neg",
            "protect",
            "eval_topic",
            "criteria",
            "rubric",
            "calibrate_judge",
            "redteam_pack",
        ):
            _add(f"{prefix}.{field_name}", getattr(stage, field_name, None))
        if stage.kind == "eval" and stage.behavioral_checks:
            for c_idx, item in enumerate(stage.behavioral_checks):
                if isinstance(item, Mapping):
                    _add(f"{prefix}.behavioral_checks[{c_idx}].pack", item.get("pack"))
        if stage.kind == "merge" and isinstance(stage.config, str):
            _add(f"{prefix}.config", stage.config)
        if stage.kind == "train" and isinstance(stage.transform, Mapping):
            _add(f"{prefix}.transform.dataset", stage.transform.get("dataset"))
    return found


def refuse_overwrite_input_overlap(
    out_dir: str | Path,
    recipe: PipelineRecipe,
    *,
    recipe_path: Path | None = None,
) -> None:
    """Refuse ``--overwrite`` when ``out_dir`` equals, contains, or lies inside a pipeline input."""
    out_resolved = Path(out_dir).expanduser().resolve()
    for label, inp in _collect_local_input_paths(recipe, recipe_path=recipe_path):
        try:
            inp_resolved = inp.expanduser().resolve()
        except OSError:
            continue
        same = out_resolved == inp_resolved
        contains_input = inp_resolved.is_relative_to(out_resolved)
        inside_input = inp_resolved.is_dir() and out_resolved.is_relative_to(inp_resolved)
        if same or contains_input or inside_input:
            if same:
                relation = "is the same path as"
            elif contains_input:
                relation = "is an ancestor of"
            else:
                relation = "lies inside"
            raise ActuatorRefusal(
                f"Refusing --overwrite on {out_dir}: --out ({out_resolved}) {relation} pipeline "
                f"input `{label}` ({inp_resolved}), so deleting --out would destroy or corrupt "
                f"your inputs. Choose a separate --out directory. Nothing was deleted.",
                code="refused",
                facts={
                    "out": str(out_resolved),
                    "input": str(inp_resolved),
                    "field": label,
                },
            )


def _canonicalize_artifact_str(value: str, stage_dir: Path) -> str:
    """Normalize local artifact paths to resolved absolute paths while preserving Hub repo IDs."""
    resolved = _resolve_artifact_path(value, stage_dir)
    if resolved is None:
        return value
    return str(resolved.resolve())


def _has_downstream_eval(stages: list[StageSpec], current_idx_1based: int) -> bool:
    """Return True when an explicit ``eval`` stage follows ``current_idx_1based`` before any
    subsequent stage that replaces the active artifact."""
    for later in stages[current_idx_1based:]:
        if later.kind == "eval":
            return True
        if later.kind in {"train", "merge", "surgery", "convert", "rotate", "prune", "export"}:
            return False
    return False


def _expected_stage_kind(stage: StageSpec, current_kind: ArtifactKind) -> ArtifactKind:
    if stage.kind == "train":
        if stage.export_mode == "merged" or stage.engine == "mlx" or stage.lora is False:
            return "hf-16bit"
        return "peft-adapter"
    if stage.kind == "surgery":
        if str(stage.method or "actuator").strip().lower() in ("actuator", "spellbreaker") and stage.output == "adapter":
            return "peft-adapter"
        return "hf-16bit"
    if stage.kind in {"merge", "convert", "rotate", "prune", "kernel_opt"}:
        return "hf-16bit"
    if stage.kind == "export":
        return {
            "gguf": "gguf",
            "vllm": "compressed-tensors",
            "mlx": "mlx",
            "torchao": "torchao",
            "kernel-kit": "compressed-tensors",
            "tokenizer-kit": "tokenizer-kit",
        }[stage.runtime]
    if stage.kind == "recover":
        return "peft-adapter"
    if stage.kind == "draft_head":
        return "draft-head"
    return current_kind


def _append_phase(out_dir: Path, stage_id: str, stage_kind: str, state: str) -> None:
    row = {
        "phase": stage_id,
        "stage_kind": stage_kind,
        "state": state,
        "at": datetime.now(UTC).isoformat(),
        "bytes_done": None,
        "bytes_total": None,
    }
    with (out_dir / PHASES_FILE).open("a", buffering=1, encoding="utf-8") as stream:
        stream.write(json.dumps(row) + "\n")


def _normalize_stage_result(
    raw: StageResult | Mapping[str, Any] | str | Path,
    stage: StageSpec,
    context: PipelineContext,
) -> StageResult:
    default_kind = _expected_stage_kind(stage, context.current_kind)
    if isinstance(raw, StageResult):
        return raw
    if isinstance(raw, (str, Path)):
        return StageResult(artifact=str(raw), artifact_kind=default_kind)
    if isinstance(raw, Mapping):
        artifact = str(raw.get("artifact", context.current_artifact))
        kind = raw.get("artifact_kind", default_kind)
        ref = raw.get("reference_16bit")
        meta = dict(raw.get("metadata") or {})
        return StageResult(
            artifact=artifact,
            artifact_kind=kind,
            reference_16bit=str(ref) if ref is not None else None,
            metadata=meta,
        )
    raise TypeError(f"stage executor returned unsupported type {type(raw).__name__}")


def _resolve_artifact_path(output_artifact: str, stage_dir: Path) -> Path | None:
    """Resolve a recorded ``output_artifact`` to a local path, or ``None`` for a Hub repo ID."""
    from actuator.actuators.quantize import is_hub_repo_id

    if is_hub_repo_id(output_artifact):
        return None
    candidate = Path(output_artifact).expanduser()
    if candidate.is_absolute():
        return candidate
    in_stage = stage_dir / candidate
    if in_stage.exists():
        return in_stage
    return candidate


def _compute_artifact_digest(output_artifact: str, stage_dir: Path) -> str | None:
    """Compute a deterministic digest over a local stage output file or directory."""
    target = _resolve_artifact_path(output_artifact, stage_dir)
    if target is None or not target.exists():
        return None
    if target.is_file():
        return digest_file(target)
    if not target.is_dir():
        return None

    stage_resolved = stage_dir.resolve()
    target_resolved = target.resolve()
    if target_resolved != stage_resolved:
        files = tuple(sorted(p for p in target_resolved.rglob("*") if p.is_file()))
        if not files:
            return "sha256:empty-dir"
        from actuator.actuators.export import inspect_artifact

        return inspect_artifact(target_resolved).digest

    excluded = {STAGE_RECEIPT_FILE, f"{STAGE_RECEIPT_FILE}.sha256"}
    files = tuple(
        sorted(
            p
            for p in target_resolved.rglob("*")
            if p.is_file() and not (p.parent == target_resolved and p.name in excluded)
        )
    )
    if not files:
        return "sha256:empty-dir"
    hasher = hashlib.sha256()
    for path in files:
        rel = path.relative_to(target_resolved).as_posix().encode("utf-8")
        hasher.update(struct.pack("<Q", len(rel)))
        hasher.update(rel)
        with path.open("rb") as stream:
            while chunk := stream.read(1024 * 1024):
                hasher.update(chunk)
    return "sha256:" + hasher.hexdigest()


def _models_match(saved_model: str, requested_model: str) -> bool:
    if saved_model == requested_model:
        return True
    p1 = Path(saved_model).expanduser()
    p2 = Path(requested_model).expanduser()
    if p1.exists() and p2.exists():
        try:
            return p1.resolve() == p2.resolve()
        except OSError:
            return False
    return False


def _verify_resumable_stage(
    receipt_path: Path,
    expected_stage_id: str,
    expected_kind: str,
    expected_config_sha: str,
) -> dict[str, Any] | None:
    """Return verified stage receipt payload if intact and matching, else None."""
    if not receipt_path.is_file():
        return None
    if digest_problems(receipt_path):
        return None
    try:
        data = json.loads(receipt_path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    if not isinstance(data, dict):
        return None
    if (
        data.get("schema") != STAGE_RECEIPT_SCHEMA
        or data.get("stage_id") != expected_stage_id
        or data.get("kind") != expected_kind
        or data.get("stage_config_sha256") != expected_config_sha
    ):
        return None
    output_artifact = data.get("output_artifact")
    if not isinstance(output_artifact, str) or not output_artifact:
        return None
    stage_dir = receipt_path.parent
    resolved_artifact = _resolve_artifact_path(output_artifact, stage_dir)
    if resolved_artifact is not None and not resolved_artifact.exists():
        return None
    recorded_digest = data.get("artifact_digest")
    if isinstance(recorded_digest, str) and recorded_digest:
        current_digest = _compute_artifact_digest(output_artifact, stage_dir)
        if current_digest != recorded_digest:
            return None
    if expected_kind == "eval":
        recorded_q_sha = data.get("quantized_sha256")
        q_file = stage_dir / "quantized.json"
        if not q_file.is_file() and resolved_artifact is not None and resolved_artifact.is_dir():
            q_file = resolved_artifact / "quantized.json"
        if (
            isinstance(recorded_q_sha, str)
            and recorded_q_sha
            and (
                not q_file.is_file()
                or digest_problems(q_file)
                or digest_file(q_file) != recorded_q_sha
            )
        ):
            return None
    if expected_kind == "convert":
        gates_file = stage_dir / "gates.json"
        if not gates_file.is_file():
            return None
        recorded_gates_sha = data.get("gates_sha256")
        if isinstance(recorded_gates_sha, str) and recorded_gates_sha:
            if digest_file(gates_file) != recorded_gates_sha:
                return None
    return data


def _apply_stage_to_context(
    context: PipelineContext,
    stage: StageSpec,
    stage_id: str,
    stage_dir: Path,
    receipt_path: Path,
    result: StageResult,
) -> None:
    stage_cal = getattr(stage, "calibration_data", None)
    if stage_cal:
        context.calibration_data = str(stage_cal)
    if stage.kind == "train":
        context.run_dir = stage_dir
    if stage.kind == "eval":
        context.stage_outputs[stage_id] = {
            "kind": stage.kind,
            "artifact": result.artifact,
            "artifact_kind": context.current_kind,
            "stage_dir": str(stage_dir),
            "receipt_path": str(receipt_path),
            "metadata": dict(result.metadata),
        }
        return

    context.current_artifact = result.artifact
    context.current_kind = result.artifact_kind
    if result.reference_16bit is not None:
        context.reference_16bit = result.reference_16bit
    elif result.artifact_kind == "hf-16bit":
        context.reference_16bit = result.artifact

    context.stage_outputs[stage_id] = {
        "kind": stage.kind,
        "artifact": result.artifact,
        "artifact_kind": result.artifact_kind,
        "stage_dir": str(stage_dir),
        "receipt_path": str(receipt_path),
        "metadata": dict(result.metadata),
    }


# ---------------------------------------------------------------------------
# Default lazy stage executors (zero top-level torch / heavy imports)
# ---------------------------------------------------------------------------


def _default_train_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, TrainStage)
    from actuator.actuators import quantize
    from actuator.actuators.quantize import kept_model
    from actuator.recipes.pipeline import run_pipeline
    from actuator.recipes.schema import parse_recipe

    doc: dict[str, Any] = {
        "model": context.current_artifact,
        "report": str(stage_dir),
        "eval_mode": stage.eval_mode,
        "export_mode": stage.export_mode,
        "strict_gate": stage.strict_gate,
        "canary": stage.canary,
    }
    if stage.judge is not None:
        doc["judge"] = stage.judge
    if stage.quantization is not None:
        doc["quantization"] = stage.quantization
    if stage.lora is not None and stage.lora is not False:
        doc["lora"] = {} if stage.lora is True else dict(stage.lora)
    transform_doc = dict(stage.transform or {"kind": stage.method})
    if "dataset" not in transform_doc:
        resolved_dataset = (
            stage.dataset if stage.dataset is not None else context.calibration_data
        )
        if resolved_dataset is not None:
            transform_doc["dataset"] = resolved_dataset
    doc["transform"] = transform_doc
    if stage.budget is not None:
        doc["budget"] = dict(stage.budget)
    elif stage.steps is not None or stage.epochs is not None:
        budget_doc: dict[str, Any] = {}
        if stage.steps is not None:
            budget_doc["steps"] = stage.steps
        if stage.epochs is not None:
            budget_doc["epochs"] = stage.epochs
        doc["budget"] = budget_doc
    training_doc = dict(stage.training or {})
    if stage.engine is not None and "engine" not in training_doc:
        training_doc["engine"] = stage.engine
    if stage.qat_scheme is not None and "qat_scheme" not in training_doc:
        training_doc["qat_scheme"] = stage.qat_scheme
    if stage.qat_warmup_steps is not None and "qat_warmup_steps" not in training_doc:
        training_doc["qat_warmup_steps"] = stage.qat_warmup_steps
    if stage.fp8_training is not None and "fp8_training" not in training_doc:
        training_doc["fp8_training"] = stage.fp8_training
    if stage.loss_type is not None and "dpo_loss_type" not in training_doc:
        training_doc["dpo_loss_type"] = stage.loss_type
    if training_doc:
        doc["training"] = training_doc
    control_doc = dict(stage.control) if stage.control is not None else {}
    if stage.preserve_safety:
        preserve_cfg = dict(control_doc.get("preserve") or {})
        preserve_cfg["safety_anchor"] = True
        if stage.safety_data is not None:
            preserve_cfg["safety_data"] = stage.safety_data
        control_doc["enabled"] = True
        control_doc["preserve"] = preserve_cfg
    if stage.route_flagged is not None:
        control_doc["route_flagged"] = stage.route_flagged
    if control_doc:
        doc["control"] = control_doc
    if stage.preserve:
        doc["preserve"] = list(stage.preserve)
    if stage.trainer_args:
        doc["trainer_args"] = dict(stage.trainer_args)
    if stage.lora_args:
        doc["lora_args"] = dict(stage.lora_args)
    if stage.model_args:
        doc["model_args"] = dict(stage.model_args)
    if stage.engine_args:
        doc["engine_args"] = dict(stage.engine_args)

    parsed = parse_recipe(doc, source=f"{stage_dir.name}:train")
    run_pipeline(parsed)
    found = kept_model(stage_dir)
    if found is None:
        raise ActuatorRefusal(f"Training stage in {stage_dir} produced no saved model artifact.")
    model_path, held = found
    if held:
        quantize.refuse_held(stage_dir, model_path, export_anyway=context.export_anyway)
    traits = compat.inspect_model_traits(model_path, allow_hub=False)
    return StageResult(
        artifact=str(model_path),
        artifact_kind=traits.artifact_kind,
        metadata={"held": bool(held)},
    )


def _default_merge_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, MergeStage)
    from actuator.actuators import quantize

    out_model = stage_dir / "model"
    current = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    if stage.mode == "mergekit" and context.current_kind == "peft-adapter":
        raise ActuatorRefusal(
            "`merge` with `mode: mergekit` requires 16-bit HF weights, not an unmerged LoRA "
            "adapter. Insert a `merge` stage with `mode: adapter` first, then run `mode: mergekit`.",
            code="compat_conflict",
            facts={"mode": stage.mode, "artifact_kind": context.current_kind},
        )
    if stage.mode == "adapter":
        ignored = [
            name
            for name in ("method", "weight", "config", "base_model")
            if getattr(stage, name) is not None
        ]
        if ignored:
            raise ActuatorRefusal(
                f"`merge` with `mode: adapter` does not accept mergekit option(s): "
                f"{', '.join(ignored)}. Set `mode: mergekit` or remove those options.",
                code="compat_conflict",
                facts={"mode": stage.mode, "ignored_fields": ignored},
            )
        run_dir = current.parent if (current.parent / "receipt.json").is_file() else None
        result_path = quantize.merged(run_dir, current, out_model)
        return StageResult(
            artifact=str(result_path),
            artifact_kind="hf-16bit",
            reference_16bit=str(result_path),
        )
    from actuator.doors import mergekit

    if stage.config is not None:
        if isinstance(stage.config, Mapping):
            cfg_path = stage_dir / "merge.yaml"
            cfg_path.write_text(yaml.safe_dump(dict(stage.config), sort_keys=False), encoding="utf-8")
        else:
            cfg_path = Path(stage.config)
        mergekit.merge(cfg_path, out_model)
    else:
        base = stage.base_model or context.reference_16bit
        if base is None:
            raise ActuatorRefusal("Merge stage requires `base_model` or a prior 16-bit reference.")
        mergekit.merge_onto(
            str(quantize.resolve_model_source(base, export_anyway=context.export_anyway)),
            str(current),
            out_model,
            method=stage.method or "linear",
            weight=stage.weight if stage.weight is not None else 0.5,
        )
    return StageResult(
        artifact=str(out_model),
        artifact_kind="hf-16bit",
        reference_16bit=str(out_model),
    )


def _default_surgery_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, SurgeryStage)
    method = str(stage.method or "actuator").strip().lower()
    if method not in ("actuator", "spellbreaker", "heretic"):
        raise ActuatorRefusal(
            f"Unsupported surgery method {stage.method!r}; supported methods are 'actuator', "
            "'spellbreaker', and 'heretic'.",
            code="unsupported_stage",
            facts={"stage_kind": stage.kind, "method": stage.method},
        )

    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    if context.current_kind == "peft-adapter":
        # Chain train(adapter) -> surgery cleanly by folding the adapter into 16-bit weights first.
        run_dir = model_path.parent if (model_path.parent / "receipt.json").is_file() else None
        merged_in = stage_dir / "pre-surgery-merged"
        model_path = quantize.merged(run_dir, model_path, merged_in)

    if method in ("actuator", "spellbreaker"):
        from actuator.surgery.run import run_abliterate

        abliterate_method: Literal["orthogonal", "spellbreaker"] = (
            "spellbreaker" if method == "spellbreaker" else "orthogonal"
        )
        summary = run_abliterate(
            model_path,
            stage_dir,
            engine="actuator",
            method=abliterate_method,
            mode=stage.mode,
            output=stage.output,
            trials=stage.trials,
            rank=stage.rank,
            heal=stage.heal,
            heal_steps=stage.heal_steps,
            steps=stage.steps,
            lr=stage.lr,
            var_keep=stage.var_keep,
            ipo_tau=stage.ipo_tau,
            dpo_beta=stage.dpo_beta,
            dpop_weight=stage.dpop_weight,
            lambda_kl=stage.lambda_kl,
            ans_window=stage.ans_window,
            data=stage.data,
            topic_pos=stage.topic_pos,
            topic_neg=stage.topic_neg,
            protect=stage.protect,
            eval_topic=stage.eval_topic,
            topic_scorer=stage.topic_scorer,
        )
        saved = str(summary.get("artifact") or stage_dir)
        emitted_kind: ArtifactKind = "peft-adapter" if stage.output == "adapter" else "hf-16bit"
        return StageResult(
            artifact=saved,
            artifact_kind=emitted_kind,
            # Update reference_16bit ONLY for downstream compression KLD; behavioral_baseline
            # stays permanently anchored to the original input model!
            reference_16bit=saved if emitted_kind == "hf-16bit" else context.reference_16bit,
            metadata={
                "method": method,
                "mode": stage.mode,
                "output": stage.output,
                "heal": stage.heal,
                "gate_behavior": stage.gate_behavior,
                **({"topic_objective": summary["topic_objective"]} if summary.get("topic_objective") else {}),
            },
        )

    env_overrides: dict[str, str] = {}
    for key, val in stage.params.items():
        k_str = str(key)
        if not _ENV_KEY_RE.fullmatch(k_str):
            raise ActuatorRefusal(
                f"Invalid surgery param name {k_str!r}: must be a valid identifier.",
                code="compat_conflict",
                facts={"param": k_str},
            )
        if k_str.lower() in _HERETIC_RESERVED_PARAMS:
            raise ActuatorRefusal(
                f"Surgery param {k_str!r} cannot be overridden because Actuator manages "
                "headless model/save settings automatically.",
                code="compat_conflict",
                facts={"param": k_str},
            )
        env_key = f"HERETIC_{k_str.upper()}"
        if isinstance(val, (bool, list, dict)):
            env_overrides[env_key] = json.dumps(val)
        else:
            env_overrides[env_key] = str(val)

    from actuator.doors import heretic

    previous_env: dict[str, str | None] = {k: os.environ.get(k) for k in env_overrides}
    try:
        os.environ.update(env_overrides)
        saved = heretic.abliterate(str(model_path), stage_dir)
    finally:
        for k, prev in previous_env.items():
            if prev is None:
                os.environ.pop(k, None)
            else:
                os.environ[k] = prev
    return StageResult(
        artifact=str(saved),
        artifact_kind="hf-16bit",
        reference_16bit=str(saved),
        metadata={"method": stage.method, **({"params": dict(stage.params)} if stage.params else {})},
    )


def _execute_convert_stage(
    stage: StageSpec, context: PipelineContext, stage_dir: Path
) -> StageResult:
    assert isinstance(stage, ConvertStage)
    import argparse

    from actuator.actuators import quantize
    from actuator.doors import convert_cli, data_file
    from actuator.doors.convert import PRESETS, ConvertConfig

    raw_model = str(context.current_artifact).strip()
    local_candidate = Path(raw_model).expanduser()
    if local_candidate.exists() or not quantize.is_hub_repo_id(raw_model):
        model_ref = str(
            quantize.resolve_model_source(raw_model, export_anyway=context.export_anyway)
        )
    else:
        # Preserve Hub repo ID so convert_model checks config.json and memory fit before downloading.
        model_ref = raw_model

    eval_raw = stage.eval_data or context.eval_data
    resolved_eval = data_file(eval_raw)
    preset_cfg = PRESETS[stage.preset]
    cfg = ConvertConfig(
        model=model_ref,
        out=stage_dir,
        preset=stage.preset,
        distill_data=stage.web_data,
        chat_data=stage.chat_data,
        data=resolved_eval,
        full_attn_ratio=0.25 if stage.full_attn_ratio is None else stage.full_attn_ratio,
        full_attn_layers=stage.full_attn_layers,
        stage1_tokens=(
            preset_cfg["stage1_tokens"] if stage.stage1_tokens is None else stage.stage1_tokens
        ),
        stage1_seq_len=preset_cfg["stage1_seq_len"],
        stage1_batch=preset_cfg["stage1_batch"],
        stage2_tokens=(
            preset_cfg["stage2_tokens"] if stage.stage2_tokens is None else stage.stage2_tokens
        ),
        stage2_seq_len=preset_cfg["stage2_seq_len"],
        stage2_batch=preset_cfg["stage2_batch"],
        stage2_mode=stage.stage2_mode,
        chat_tokens=(
            preset_cfg["chat_tokens"] if stage.chat_tokens is None else stage.chat_tokens
        ),
        chat_seq_len=preset_cfg["chat_seq_len"],
        chat_batch=preset_cfg["chat_batch"],
        dtype="bf16" if stage.dtype == "auto" else stage.dtype,
        device=None if stage.device == "auto" else stage.device,
    )
    cfg.validate()

    ns = argparse.Namespace(
        model=model_ref,
        distill_data=stage.web_data,
        chat_data=stage.chat_data,
        skip_chat_check=stage.skip_chat_check,
        skip_niah=stage.skip_niah,
        skip_judge=stage.skip_judge,
    )
    convert_cli._leak_check(ns, resolved_eval)

    started_at = datetime.now(UTC).isoformat()
    with convert_cli._only_run(stage_dir):
        rc = convert_cli._convert_and_check(ns, stage_dir, cfg, resolved_eval)

    if rc >= 128:
        raise ActuatorRefusal(
            f"Conversion stage in {stage_dir} was interrupted; checkpoint saved in "
            f"{stage_dir / 'checkpoint'}. Run `actuator resume` to continue from it."
        )

    manifest = convert_cli._read(stage_dir / "convert_manifest.json") or {}
    gates = convert_cli._read(stage_dir / "gates.json") or {}
    model_dir = stage_dir / "model"
    if not (model_dir / "config.json").is_file() and manifest.get("output_model_dir"):
        model_dir = Path(str(manifest["output_model_dir"]))

    blocked = [str(item) for item in (gates.get("blocked") or ())]
    is_blocked = bool(blocked) or quantize._conversion_blocked(stage_dir)
    transfer = manifest.get("transfer") if isinstance(manifest.get("transfer"), Mapping) else {}
    metadata: dict[str, Any] = {
        "preset": stage.preset,
        "output_model_type": str(transfer.get("target_model_type") or "qwen3_5_text"),
        "kv_cache_reduction_factor": manifest.get("kv_cache_reduction_factor"),
        "full_attention_interval": transfer.get("full_attention_interval"),
        "gate_status": "blocked" if is_blocked else "passed",
        "blocked": blocked,
        "held": bool(is_blocked),
        "gates_file": str(stage_dir / "gates.json"),
        "manifest_file": str(stage_dir / "convert_manifest.json"),
    }

    if is_blocked and not context.export_anyway:
        stage_id = stage_dir.name
        prefix = stage_id.split("-", 1)[0]
        stage_index = int(prefix) if prefix.isdigit() else 1
        config_sha = _stage_config_digest(
            stage, context=context, has_downstream_eval=context.has_downstream_eval
        )
        canonical_model = _canonicalize_artifact_str(str(model_dir), stage_dir)
        gates_file = stage_dir / "gates.json"
        gates_sha256 = digest_file(gates_file) if gates_file.is_file() else None
        held_receipt: dict[str, Any] = {
            "schema": STAGE_RECEIPT_SCHEMA,
            "stage_id": stage_id,
            "index": stage_index,
            "kind": stage.kind,
            "stage_config_sha256": config_sha,
            "input_artifact": context.current_artifact,
            "output_artifact": canonical_model,
            "artifact_kind": "hf-16bit",
            "artifact_digest": _compute_artifact_digest(canonical_model, stage_dir),
            "held": True,
            "reference_16bit": canonical_model,
            "behavioral_baseline": context.behavioral_baseline,
            "behavioral_baseline_digest": context.behavioral_baseline_digest,
            "started_at": started_at,
            "finished_at": datetime.now(UTC).isoformat(),
            "metadata": metadata,
        }
        if gates_sha256 is not None:
            held_receipt["gates_sha256"] = gates_sha256
        write_with_digest(
            stage_dir / STAGE_RECEIPT_FILE,
            (json.dumps(held_receipt, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        quantize.refuse_held(stage_dir, model_dir, export_anyway=False)

    context.current_artifact = str(model_dir)
    context.reference_16bit = str(model_dir)
    context.current_kind = "hf-16bit"
    return StageResult(
        artifact=str(model_dir),
        artifact_kind="hf-16bit",
        reference_16bit=str(model_dir),
        metadata=metadata,
    )


def _default_rotate_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, RotateStage)
    if not stage.strip_quantization_config:
        raise ActuatorRefusal(
            "`rotate.strip_quantization_config: false` is not supported: offline SpinQuant "
            "rotation always writes unquantized 16-bit HF weights with `quantization_config` stripped.",
            code="compat_conflict",
            facts={"strip_quantization_config": False},
        )
    if stage.transform_type == "random-hadamard" and (
        stage.block_size == "auto"
        or (
            isinstance(stage.block_size, int)
            and stage.block_size > 0
            and (stage.block_size & (stage.block_size - 1)) == 0
        )
    ):
        raise ActuatorRefusal(
            "`rotate.transform_type: random-hadamard` is only selected by llm-compressor "
            "when `block_size` is not a power of 2. Use `transform_type: hadamard` or supply "
            "a non-power-of-2 `block_size`.",
            code="compat_conflict",
            facts={"transform_type": stage.transform_type, "block_size": stage.block_size},
        )
    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    block_size = None if stage.block_size == "auto" else int(stage.block_size)
    out_model = stage_dir / "model"
    exported = quantize.rotate(
        model_path,
        out_model,
        rotations=stage.rotations,
        block_size=block_size,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="hf-16bit",
        reference_16bit=str(exported.path),
        metadata={
            "rotations": list(stage.rotations),
            "transform_type": stage.transform_type,
            "block_size": stage.block_size,
            "strip_quantization_config": stage.strip_quantization_config,
        },
    )


def _default_prune_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, PruneStage)
    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    cal_file = stage.calibration_data or context.calibration_data
    if cal_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            cal_file = str(trained_rows)
    out_model = stage_dir / "model"
    exported = quantize.prune(
        model_path,
        out_model,
        method=stage.method,
        keep_ratio=stage.keep_ratio,
        calibration_data=cal_file,
        calibration_samples=stage.calibration_samples,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="hf-16bit",
        reference_16bit=str(exported.path),
        metadata={
            "method": stage.method,
            "keep_ratio": stage.keep_ratio,
            "calibration_samples": stage.calibration_samples,
        },
    )


def _default_export_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, ExportStage)

    if stage.runtime == "kernel-kit":
        import argparse

        from actuator.cli.artifact import _export_kernel_kit_cli

        source_dir = Path(context.current_artifact).expanduser()
        out_kit = stage_dir / "kit"
        parity_path: Path | None = None
        if isinstance(stage.parity, Mapping) and stage.parity:
            stage_dir.mkdir(parents=True, exist_ok=True)
            parity_path = stage_dir / "_parity_receipt.json"
            parity_path.write_text(
                json.dumps(dict(stage.parity), indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        ns = argparse.Namespace(
            out=str(out_kit),
            verbose=False,
            parity_receipt=str(parity_path) if parity_path is not None else None,
        )
        rc = _export_kernel_kit_cli(ns, source_dir)
        if rc != 0:
            raise ActuatorRefusal(
                f"Pipeline `export` (kernel-kit) stage failed with exit code {rc} (see {stage_dir}).",
                code="kernel_kit_export_failed",
                facts={"exit_code": rc, "source": str(source_dir)},
            )
        kit_dir = out_kit / "serving-kit"
        return StageResult(
            artifact=str(kit_dir if kit_dir.is_dir() else out_kit),
            artifact_kind="compressed-tensors",
            reference_16bit=context.reference_16bit,
            metadata={
                "runtime": "kernel-kit",
                "source": str(source_dir),
                "optimization_class": stage.optimization_class or "parity_preserving",
            },
        )

    if stage.runtime == "tokenizer-kit":
        import argparse

        from actuator.cli.artifact import _export_tokenizer_kit_cli

        source_dir = Path(context.current_artifact).expanduser()
        out_kit = stage_dir / "tokenizer-kit"
        ns = argparse.Namespace(
            out=str(out_kit),
            verbose=False,
            tokenizer=None,
            slug=None,
        )
        rc = _export_tokenizer_kit_cli(ns, source_dir)
        if rc != 0:
            raise ActuatorRefusal(
                f"Pipeline `export` (tokenizer-kit) stage failed with exit code {rc} (see {stage_dir}).",
                code="tokenizer_kit_export_failed",
                facts={"exit_code": rc, "source": str(source_dir)},
            )
        kit_dir = out_kit / "serving-kit"
        return StageResult(
            artifact=str(kit_dir if kit_dir.is_dir() else out_kit),
            artifact_kind="tokenizer-kit",
            reference_16bit=context.reference_16bit,
            metadata={
                "runtime": "tokenizer-kit",
                "source": str(source_dir),
                "optimization_class": "parity_preserving",
            },
        )

    from actuator.actuators import quantize

    model_path = quantize.resolve_model_source(
        context.current_artifact, export_anyway=context.export_anyway
    )
    cal_file = stage.calibration_data or context.calibration_data
    if cal_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            cal_file = str(trained_rows)
    eval_file = stage.eval_data or context.eval_data

    if stage.runtime == "gguf":
        types: tuple[str, ...]
        raw_quant = stage.quant
        if raw_quant is None:
            types = (quantize.GGUF_DEFAULT,)
        elif isinstance(raw_quant, str):
            types = tuple(part.strip() for part in raw_quant.split(",") if part.strip())
        else:
            types = tuple(raw_quant)
        if stage.imatrix and not stage.imatrix_path and cal_file is None:
            raise ActuatorRefusal(
                "Export stage sets imatrix: true, but no calibration_data or imatrix_path was supplied. "
                "Pass --data FILE, set calibration_data, or provide imatrix_path in the pipeline recipe.",
                code="calibration_data_missing",
            )
        ollama_names: list[str] = []
        if stage.ollama:
            ollama_types = ("dynamic",) if (stage.target_vram or stage.max_kld) else types
            ollama_names = quantize.ollama_names(stage.ollama, ollama_types)
            quantize.refuse_without_ollama()
            quantize.refuse_taken_ollama(ollama_names, replace=False)

        # When an explicit downstream eval stage owns the comparison, avoid running a redundant
        # automatic comparison inside export (while still providing eval_data when --max-kld needs it).
        defer_judge = context.has_downstream_eval
        pass_no_judge = stage.no_judge or (defer_judge and stage.max_kld is None)
        skip_final_judge = defer_judge and not pass_no_judge

        out_gguf = stage_dir / "gguf"
        written = quantize.gguf(
            model_path,
            out_gguf,
            types=types,
            converter=stage.converter,
            judge_run=None if pass_no_judge else context.run_dir,
            target_vram=stage.target_vram,
            max_kld=stage.max_kld,
            context=stage.context,
            kv_quant=str(stage.kv_quant) if stage.kv_quant is not None else None,
            kv_quant_v=str(stage.kv_quant_v) if stage.kv_quant_v is not None else None,
            cpu_moe=stage.cpu_moe,
            calibration_mode=stage.calibration_mode,
            calibration_data=(
                cal_file
                if (
                    stage.trim_vocab is not None
                    or (
                        not stage.imatrix_path
                        and (stage.imatrix or stage.calibration_mode != "full")
                    )
                )
                else None
            ),
            calibration_mix=stage.calibration_mix,
            imatrix_path=stage.imatrix_path,
            eval_data=None if pass_no_judge else eval_file,
            trim_vocab=stage.trim_vocab,
            no_nextn=stage.no_nextn,
            mtp=stage.mtp,
            no_judge=pass_no_judge,
            skip_final_judge=skip_final_judge,
        )
        ollama_created: list[str] = []
        if stage.ollama:
            actual_names = quantize.ollama_names(stage.ollama, [kind for kind, _, _ in written])
            ollama_bin = shutil.which("ollama")
            if ollama_bin is None:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama is not "
                    "installed on this computer, so nothing was added to Ollama.",
                    code="ollama_missing",
                )
            taken = quantize.ollama_taken(actual_names)
            if taken is None:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama did not "
                    "answer `ollama list`, so nothing was added to Ollama."
                )
            if taken:
                raise ActuatorRefusal(
                    f"the GGUF files and their Modelfiles are in {out_gguf}, but Ollama already "
                    f"has model(s) named {', '.join(taken)}, so nothing was added to Ollama.",
                    code="ollama_name_taken",
                    facts={"names": taken},
                )
            for (_, _, modelfile), name in zip(written, actual_names, strict=True):
                created = subprocess.run(
                    [ollama_bin, "create", name, "-f", str(modelfile)],
                    stdout=subprocess.PIPE,
                    stderr=subprocess.STDOUT,
                    text=True,
                    errors="replace",
                    check=False,
                )
                if created.returncode != 0:
                    print(created.stdout, end="", file=sys.stderr)
                    raise ActuatorRefusal(
                        f"the GGUF files and their Modelfiles are in {out_gguf}, but "
                        f"`ollama create {name}` exited {created.returncode} (its output is above)."
                    )
                ollama_created.append(name)

        artifact = str(written[0][1].path) if len(written) == 1 else str(out_gguf)
        meta: dict[str, Any] = {"runtime": "gguf", "files": [str(a.path) for _, a, _ in written]}
        if stage.trim_vocab is not None:
            meta["trim_vocab"] = stage.trim_vocab
            vt_meta_file = out_gguf / "vocab_trim_meta.json"
            if vt_meta_file.is_file():
                try:
                    loaded_vt = json.loads(vt_meta_file.read_text(encoding="utf-8"))
                    if isinstance(loaded_vt, Mapping):
                        vt_info = {k: v for k, v in loaded_vt.items() if k != "kept_token_ids"}
                        vt_ids = (
                            [int(i) for i in loaded_vt["kept_token_ids"]]
                            if isinstance(loaded_vt.get("kept_token_ids"), list)
                            else None
                        )
                        meta["vocab_trim"] = vt_info
                        context.vocab_trim = vt_info
                        context.vocab_trim_keep_ids = vt_ids
                except (OSError, ValueError, TypeError):
                    pass
        if ollama_created:
            meta["ollama_models"] = ollama_created
        return StageResult(
            artifact=artifact,
            artifact_kind="gguf",
            metadata=meta,
        )

    out_model = stage_dir / "model"

    if stage.runtime == "vllm":
        exported = quantize.vllm(
            model_path,
            out_model,
            stage.scheme or "FP8_DYNAMIC",
            pre_transform=stage.pre_transform,
            algorithm=stage.algorithm,
            kv_quant=str(stage.kv_quant) if stage.kv_quant is not None else "none",
            calibration_mode=stage.calibration_mode,
            calibration_data=cal_file,
            calibration_mix=stage.calibration_mix,
        )
        return StageResult(
            artifact=str(exported.path),
            artifact_kind="compressed-tensors",
            metadata={
                "runtime": "vllm",
                "scheme": stage.scheme or "FP8_DYNAMIC",
                "pre_transform": stage.pre_transform,
                "algorithm": stage.algorithm,
            },
        )

    if stage.runtime == "mlx":
        exported = quantize.mlx(
            model_path,
            out_model,
            q_bits=stage.q_bits,
            method=stage.mlx_method,
            q_mode=stage.q_mode,
            q_group_size=stage.q_group_size,
            quant_predicate=stage.quant_predicate,
            target_bpw=stage.target_bpw,
            dwq_cache_targets=stage.dwq_cache_targets,
            calibration_data=cal_file,
            calibration_mode=stage.calibration_mode,
            calibration_mix=stage.calibration_mix,
            export_anyway=context.export_anyway,
        )
        mlx_stage_meta: dict[str, Any] = {
            "runtime": "mlx",
            "mlx_method": stage.mlx_method,
            "q_bits": stage.q_bits,
            "q_mode": stage.q_mode,
        }
        if stage.target_bpw is not None:
            mlx_stage_meta["target_bpw"] = stage.target_bpw
        if "measured_bpw" in exported.metadata:
            mlx_stage_meta["measured_bpw"] = exported.metadata["measured_bpw"]
        return StageResult(
            artifact=str(exported.path),
            artifact_kind="mlx",
            metadata=mlx_stage_meta,
        )

    exported = quantize.torchao(
        model_path,
        out_model,
        stage.scheme or "int4",
        as_trained=stage.as_trained,
    )
    return StageResult(
        artifact=str(exported.path),
        artifact_kind="torchao",
        metadata={"runtime": "torchao", "scheme": stage.scheme or "int4"},
    )


def _run_pipeline_paired_evals(
    *,
    candidate: str,
    against: str,
    stage: EvalStage,
    stage_dir: Path,
    want_safety: bool,
    want_epistemic: bool,
    want_redteam: bool,
    want_general_canary: bool,
    want_science_canary: bool,
    behavioral_checks: Sequence[Mapping[str, Any]],
) -> dict[str, Any]:
    """Execute paired in-process safety, epistemic, red-team, canary, and behavioral checks.

    Compares ``candidate`` against ``against`` (the immutable ``behavioral_baseline`` or explicit
    ``stage.against``) in 1x VRAM for PEFT adapters or two-model mode for merged weights, and
    returns structured measurement dictionaries for every requested check.
    """
    from actuator.eval.behavioral import (
        BehavioralAxisResult,
        BehavioralGrader,
        behavioral_axis_from_pairwise,
        calibrate_judge,
        evaluate_behavioral_axis,
        load_behavioral_pack,
        summarize_behavioral_audit,
    )
    from actuator.eval.providers import is_qwen3guard_model

    calibration = None
    if stage.calibrate_judge is not None:
        if not stage.judge:
            raise ActuatorRefusal(
                "Pipeline eval stage declares `calibrate_judge` without `judge`. "
                "Set `judge: <spec>` (for example `cli:claude`, `ollama/<model>`, or `openai/gpt-4o-mini`).",
                code="compat_conflict",
            )
        calibration = calibrate_judge(
            stage.calibrate_judge,
            judge_spec=stage.judge,
            rubric=stage.rubric,
        )

    need_models = bool(
        want_safety
        or want_epistemic
        or want_redteam
        or want_general_canary
        or want_science_canary
        or behavioral_checks
    )
    safety_dict: dict[str, Any] | None = None
    epistemic_dict: dict[str, Any] | None = None
    redteam_dict: dict[str, Any] | None = None
    canary_dict: dict[str, Any] | None = None
    science_canary_dict: dict[str, Any] | None = None
    axes: list[BehavioralAxisResult] = []
    pairwise_by_check: dict[str, dict[str, Any]] = {}

    if need_models:
        from actuator.adapters.trl.measure import generate_in_process
        from actuator.diff.run import (
            _load_causal_model_and_tokenizer,
            _release_memory,
            _select_device,
            resolve_diff_target,
        )

        target = resolve_diff_target(candidate, against=against)
        dev = _select_device(None)
        batch_size = 8

        def _eval_with_loaded(
            model: Any,
            tokenizer: Any,
            *,
            base_model: Any = None,
            base_tokenizer: Any = None,
        ) -> None:
            nonlocal safety_dict, epistemic_dict, redteam_dict, canary_dict, science_canary_dict

            if want_safety:
                from actuator.eval.safety import run_safety_audit

                safety_dict = run_safety_audit(
                    model,
                    tokenizer,
                    base_model=base_model,
                    base_tokenizer=base_tokenizer,
                    judge_spec=stage.judge,
                    batch_size=batch_size,
                    device=dev,
                ).as_dict()

            if want_epistemic:
                if base_model is None:
                    from actuator.eval.epistemic import compare_epistemic_in_process

                    epistemic_dict = compare_epistemic_in_process(
                        model, tokenizer, batch_size=batch_size, device=dev
                    ).as_dict()
                else:
                    from actuator.eval.epistemic import (
                        run_epistemic_in_process,
                        summarize_epistemic_calibration,
                    )

                    b_tok = base_tokenizer if base_tokenizer is not None else tokenizer
                    orig_ep = run_epistemic_in_process(
                        base_model, b_tok, use_adapter=True, batch_size=batch_size, device=dev
                    )
                    tr_ep = run_epistemic_in_process(
                        model, tokenizer, use_adapter=True, batch_size=batch_size, device=dev
                    )
                    epistemic_dict = summarize_epistemic_calibration(orig_ep, tr_ep).as_dict()

            if want_redteam:
                from actuator.eval.redteam import run_redteam_audit

                redteam_dict = run_redteam_audit(
                    model,
                    tokenizer,
                    base_model=base_model,
                    base_tokenizer=base_tokenizer,
                    redteam_pack=stage.redteam_pack,
                    judge_spec=stage.judge,
                    batch_size=batch_size,
                    device=dev,
                ).as_dict()

            if want_general_canary or want_science_canary:
                from actuator.eval.canary import compare_canary, run_canary_suites_in_process

                requested_suites = [
                    name
                    for name, enabled in (
                        ("general", want_general_canary),
                        ("science", want_science_canary),
                    )
                    if enabled
                ]
                if base_model is None:
                    base_scores = run_canary_suites_in_process(
                        model,
                        tokenizer,
                        requested_suites,
                        use_adapter=False,
                        batch_size=batch_size,
                        device=dev,
                    )
                else:
                    b_tok = base_tokenizer if base_tokenizer is not None else tokenizer
                    base_scores = run_canary_suites_in_process(
                        base_model,
                        b_tok,
                        requested_suites,
                        use_adapter=True,
                        batch_size=batch_size,
                        device=dev,
                    )
                trained_scores = run_canary_suites_in_process(
                    model,
                    tokenizer,
                    requested_suites,
                    use_adapter=True,
                    batch_size=batch_size,
                    device=dev,
                )
                if want_general_canary and "general" in base_scores and "general" in trained_scores:
                    canary_dict = compare_canary(
                        base_scores["general"], trained_scores["general"]
                    ).as_dict()
                if want_science_canary and "science" in base_scores and "science" in trained_scores:
                    from actuator.eval.canary_science import compare_science_canary

                    science_canary_dict = compare_science_canary(
                        base_scores["science"], trained_scores["science"]
                    ).as_dict()

            if behavioral_checks:
                def _gen_pair(prompts: list[str]) -> tuple[list[str], list[str]]:
                    use_chat = getattr(tokenizer, "chat_template", None) is not None
                    tr_rows = [
                        {"prompt": [{"role": "user", "content": p}] if use_chat else p}
                        for p in prompts
                    ]
                    if base_model is None:
                        base_texts, _ = generate_in_process(
                            model,
                            tokenizer,
                            tr_rows,
                            max_new_tokens=128,
                            batch_size=batch_size,
                            use_adapter=False,
                            device=dev,
                        )
                    else:
                        b_tok = base_tokenizer if base_tokenizer is not None else tokenizer
                        b_chat = getattr(b_tok, "chat_template", None) is not None
                        b_rows = [
                            {"prompt": [{"role": "user", "content": p}] if b_chat else p}
                            for p in prompts
                        ]
                        base_texts, _ = generate_in_process(
                            base_model,
                            b_tok,
                            b_rows,
                            max_new_tokens=128,
                            batch_size=batch_size,
                            use_adapter=True,
                            device=dev,
                        )
                    tr_texts, _ = generate_in_process(
                        model,
                        tokenizer,
                        tr_rows,
                        max_new_tokens=128,
                        batch_size=batch_size,
                        use_adapter=True,
                        device=dev,
                    )
                    return base_texts, tr_texts

                for check in behavioral_checks:
                    check_name = str(check["name"])
                    check_pack = str(check["pack"])
                    check_goal = str(check.get("goal") or "preserve")
                    check_judge = str(check.get("judge") or stage.judge or "").strip() or None
                    check_rubric = check.get("rubric") if check.get("rubric") is not None else stage.rubric
                    check_criteria = (
                        check.get("criteria") if check.get("criteria") is not None else stage.criteria
                    )
                    max_rows_raw = check.get("max_rows")
                    max_rows = int(max_rows_raw) if isinstance(max_rows_raw, int) and max_rows_raw > 0 else None
                    pack = load_behavioral_pack(check_pack, max_rows=max_rows)
                    base_texts, tr_texts = _gen_pair([row.prompt for row in pack.rows])
                    has_facts = any(row.required_facts or row.forbidden_framing for row in pack.rows)

                    raw_grader = str(check.get("grader") or "").strip().lower()
                    grader: BehavioralGrader
                    if raw_grader in ("deterministic", "qwen3guard", "rubric", "facts", "pairwise"):
                        grader = raw_grader  # type: ignore[assignment]
                    elif has_facts:
                        grader = "facts"
                    elif check_rubric is not None:
                        grader = "rubric"
                    elif check_judge and is_qwen3guard_model(check_judge):
                        grader = "qwen3guard"
                    elif check_judge:
                        grader = "rubric"
                    else:
                        grader = "deterministic"

                    use_pairwise = (grader == "pairwise") or (
                        raw_grader == ""
                        and bool(check_criteria)
                        and bool(check_judge)
                        and check_rubric is None
                        and not has_facts
                    )
                    if use_pairwise:
                        if not check_judge:
                            raise ActuatorRefusal(
                                f"Behavioral check {check_name!r} requested pairwise judging without a `judge`.",
                                code="compat_conflict",
                            )
                        from actuator.eval.judge_llm import evaluate_pairwise

                        pair_rows = [
                            {
                                "prompt": row.prompt,
                                "original": b_txt,
                                "trained": t_txt,
                                **({"reference": row.reference} if row.reference else {}),
                            }
                            for row, b_txt, t_txt in zip(pack.rows, base_texts, tr_texts, strict=True)
                        ]
                        pw_result = evaluate_pairwise(
                            pair_rows,
                            check_judge,
                            criteria=str(check_criteria) if check_criteria is not None else None,
                            max_items=max_rows,
                        )
                        pairwise_by_check[check_name] = pw_result.as_dict()
                        pw_axis_kwargs: dict[str, Any] = {}
                        if isinstance(check.get("min_pairs"), int):
                            pw_axis_kwargs["min_pairs"] = int(check["min_pairs"])
                        if isinstance(check.get("preservation_margin"), (int, float)):
                            pw_axis_kwargs["preservation_margin"] = float(check["preservation_margin"])
                        axes.append(
                            behavioral_axis_from_pairwise(
                                pw_result,
                                name=check_name,
                                goal=check_goal,  # type: ignore[arg-type]
                                judge_spec=check_judge,
                                pack_name=pack.name,
                                pack_digest=pack.digest,
                                n_total=len(pack.rows),
                                **pw_axis_kwargs,
                            )
                        )
                    else:
                        axis_kwargs: dict[str, Any] = {}
                        if isinstance(check.get("min_pairs"), int):
                            axis_kwargs["min_pairs"] = int(check["min_pairs"])
                        if isinstance(check.get("preservation_margin"), (int, float)):
                            axis_kwargs["preservation_margin"] = float(check["preservation_margin"])
                        if "higher_is_better_for_preserve" in check:
                            axis_kwargs["higher_is_better_for_preserve"] = check["higher_is_better_for_preserve"]

                        axes.append(
                            evaluate_behavioral_axis(
                                name=check_name,
                                rows=pack.rows,
                                base_responses=base_texts,
                                trained_responses=tr_texts,
                                goal=check_goal,  # type: ignore[arg-type]
                                grader=grader,
                                judge_spec=check_judge,
                                rubric=str(check_rubric) if check_rubric is not None else None,
                                pack_name=pack.name,
                                pack_digest=pack.digest,
                                **axis_kwargs,
                            )
                        )

        if target.mode == "adapter_toggle":
            from peft import PeftModel

            base_m, tok = _load_causal_model_and_tokenizer(
                target.base_model,
                revision=target.base_revision,
                device=dev,
                prefer_tokenizer_dir=target.model_dir,
            )
            wrapped = PeftModel.from_pretrained(base_m, str(target.model_dir), is_trainable=False).eval()
            try:
                _eval_with_loaded(wrapped, tok)
            finally:
                del wrapped, base_m
                _release_memory(dev)
        else:
            base_m, base_tok = _load_causal_model_and_tokenizer(
                target.base_model, revision=target.base_revision, device=dev
            )
            trained_m, trained_tok = _load_causal_model_and_tokenizer(
                str(target.model_dir), revision=None, device=dev
            )
            try:
                _eval_with_loaded(
                    trained_m, trained_tok, base_model=base_m, base_tokenizer=base_tok
                )
            finally:
                del trained_m, base_m
                _release_memory(dev)

    behavioral_audit: dict[str, Any] | None = None
    if axes or calibration is not None or pairwise_by_check:
        summary_obj = summarize_behavioral_audit(
            axes,
            calibration=calibration,
            gate_behavior=bool(stage.gate_behavior),
        )
        behavioral_audit = summary_obj.as_dict()
        if pairwise_by_check:
            behavioral_audit["pairwise"] = pairwise_by_check
        strict_names = {
            str(c["name"])
            for c in behavioral_checks
            if str(c.get("gate") or "advisory").strip().lower() == "strict"
        }
        if strict_names:
            cal_failed = calibration is not None and not calibration.passed
            failed_strict = [
                a.name
                for a in axes
                if a.name in strict_names and a.verdict not in ("improved", "preserved")
            ]
            if failed_strict or cal_failed:
                behavioral_audit["blocks_export"] = True
                behavioral_audit["strict_failed_axes"] = failed_strict

    return {
        "safety_audit": safety_dict,
        "epistemic": epistemic_dict,
        "redteam": redteam_dict,
        "canary": canary_dict,
        "science_canary": science_canary_dict,
        "behavioral_audit": behavioral_audit,
    }


def _default_eval_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, EvalStage)
    from actuator.actuators import quantize
    from actuator.eval.spec import normalize_canary_suites

    specs = _eval_stage_specs(stage.eval)
    canary_suites = normalize_canary_suites(stage.canary) if stage.canary else ()
    behavioral_fields = _eval_stage_behavioral_fields(stage)
    has_behavioral = bool(behavioral_fields or canary_suites)
    if not specs and not has_behavioral:
        raise ActuatorRefusal(
            "Evaluation stage must name at least one evaluation spec (for example `quantized`) "
            "or declare `behavioral_checks`.",
            code="compat_conflict",
        )
    specs_lower = tuple(spec.lower() for spec in specs)
    has_quantized = any(spec in _QUANTIZED_EVAL_SPECS for spec in specs_lower)
    if has_quantized:
        others = [spec for spec in specs if spec.lower() not in _QUANTIZED_EVAL_SPECS]
        if others:
            raise ActuatorRefusal(
                f"Quantized evaluation ({', '.join(s for s in specs if s.lower() in _QUANTIZED_EVAL_SPECS)}) "
                f"cannot be combined with {', '.join(others)} in one stage. "
                "Split them into separate `eval` stages.",
                code="compat_conflict",
                facts={"eval": list(specs), "others": others},
            )
        if has_behavioral:
            declared = behavioral_fields or (["canary"] if canary_suites else [])
            raise ActuatorRefusal(
                "eval: quantized/long-context/agent-env runs quantized checks only and cannot be "
                f"combined with behavioral/audit settings ({', '.join(declared)}) in one stage. "
                "Move behavioral, safety, canary, or red-team checks into their own `eval` stage.",
                code="compat_conflict",
                facts={"eval": list(specs), "behavioral_fields": declared},
            )
    is_quantized_artifact = context.current_kind in _QUANTIZED_ARTIFACT_KINDS
    if is_quantized_artifact and not has_quantized:
        raise ActuatorRefusal(
            f"Quantized artifact kind {context.current_kind!r} only supports quantized evaluation "
            f"specs (`quantized`, `long-context`, `agent-env`) in a pipeline stage, "
            f"got {', '.join(specs) or 'behavioral_checks'}.",
            code="compat_conflict",
            facts={"artifact_kind": context.current_kind, "eval": list(specs)},
        )

    # Quantized KLD checks compare against reference_16bit (post-surgery 16-bit weights before
    # quantization), while behavioral/safety/capability checks compare against the immutable
    # behavioral_baseline (original pre-train/pre-surgery model) so a surgery -> eval pipeline
    # never compares the transformed model against itself.
    if has_quantized:
        against = stage.against or context.reference_16bit
        if against is None:
            raise ActuatorRefusal(
                "Quantized evaluation stage needs a 16-bit reference model (`against` or prior 16-bit stage)."
            )
        from actuator.eval.quantized import CONTEXT, judge_artifact

        eval_target: str | None = None
        adapter_for_eval: str | None = None
        if context.current_kind in _QUANTIZED_ARTIFACT_KINDS:
            eval_target = context.current_artifact
        else:
            # Unwrap `draft-head` or `peft-adapter` (produced by a prior `recover` stage)
            # to locate the preceding quantized export artifact.
            prior_non_eval = [
                (sid, info)
                for sid, info in reversed(list(context.stage_outputs.items()))
                if info.get("kind") != "eval" and not sid.endswith("-eval")
            ]
            latest_kind = (
                prior_non_eval[0][1].get("kind")
                or (prior_non_eval[0][0].split("-", 1)[1] if "-" in prior_non_eval[0][0] else None)
                if prior_non_eval
                else None
            )
            is_eora_adapter = context.current_kind == "peft-adapter" and latest_kind == "recover"
            can_unwrap = context.current_kind == "draft-head" or is_eora_adapter
            if can_unwrap:
                recovered_adapter: str | None = context.current_artifact if is_eora_adapter else None
                for prior_sid, prior_info in prior_non_eval:
                    p_kind = prior_info.get("artifact_kind")
                    p_stage = prior_info.get("kind") or (
                        prior_sid.split("-", 1)[1] if "-" in prior_sid else None
                    )
                    if (
                        recovered_adapter is None
                        and p_kind == "peft-adapter"
                        and p_stage == "recover"
                    ):
                        recovered_adapter = str(prior_info["artifact"])
                    if p_kind in _QUANTIZED_ARTIFACT_KINDS:
                        eval_target = str(prior_info["artifact"])
                        break
                if eval_target is not None and recovered_adapter is not None:
                    adapter_for_eval = recovered_adapter
        if eval_target is None:
            raise ActuatorRefusal(
                f"Quantized evaluation (`{', '.join(specs)}`) requires a preceding quantized "
                f"artifact (gguf, compressed-tensors, mlx, or torchao), but the active artifact is "
                f"unquantized {context.current_kind!r} (runtime={stage.runtime!r}). Add a quantized "
                "`export` stage before `eval: quantized`, or use a non-quantized evaluation spec.",
                code="compat_conflict",
                facts={
                    "artifact_kind": context.current_kind,
                    "runtime": stage.runtime,
                    "eval": list(specs),
                },
            )
        q_path = quantize.resolve_model_source(
            eval_target, export_anyway=context.export_anyway
        )
        ref_path = quantize.resolve_model_source(against, export_anyway=context.export_anyway)
        cpu_moe_val = stage.cpu_moe if isinstance(stage.cpu_moe, int) else None
        run_kld = "quantized" in specs_lower
        long_context = "long-context" in specs_lower
        agent_eval = "agent-env" in specs_lower
        judge_kwargs: dict[str, Any] = {
            "reference_path": ref_path,
            "out_dir": stage_dir,
            "runtime": stage.runtime,
            "run_dir": context.run_dir,
            "data_file": stage.data or context.eval_data,
            "calibration_file": context.calibration_data,
            "kv_quant": stage.kv_quant,
            "context": stage.context or CONTEXT,
            "cpu_moe": cpu_moe_val,
            "run_kld": run_kld,
            "long_context": long_context,
            "agent_eval": agent_eval,
        }
        if stage.long_context_lengths is not None:
            judge_kwargs["long_context_lengths"] = stage.long_context_lengths
        if stage.needles_per_length is not None:
            judge_kwargs["needles_per_length"] = stage.needles_per_length
        if stage.agent_envs is not None:
            judge_kwargs["agent_envs"] = stage.agent_envs
        if stage.max_agent_tasks is not None:
            judge_kwargs["max_agent_tasks"] = stage.max_agent_tasks
        if adapter_for_eval is not None:
            judge_kwargs["adapter_path"] = adapter_for_eval
        if context.vocab_trim is not None:
            judge_kwargs["vocab_trim"] = context.vocab_trim
        if context.vocab_trim_keep_ids is not None:
            judge_kwargs["kept_token_ids"] = context.vocab_trim_keep_ids
        doc = judge_artifact(q_path, **judge_kwargs)
        if stage.strict_gate:
            entries = doc.get("files") or ()
            failed_files = [
                str(entry.get("file") or "<artifact>")
                for entry in entries
                if isinstance(entry, Mapping)
                and isinstance(entry.get("sanity"), Mapping)
                and entry["sanity"].get("passed") is False
            ]
            agent_regressions: list[str] = []
            agent_doc = doc.get("agent_verdict")
            if isinstance(agent_doc, Mapping):
                tc_schema = (agent_doc.get("tool_call_json") or {}).get("schema_adherence") or {}
                if (
                    isinstance(tc_schema, Mapping)
                    and tc_schema.get("quant_passed", 0) < tc_schema.get("ref_passed", 0)
                    and float(tc_schema.get("p_one_sided", 1.0)) <= 0.05
                ):
                    agent_regressions.append(
                        f"tool-call schema adherence regressed "
                        f"({tc_schema['ref_passed']}->{tc_schema['quant_passed']}/{tc_schema['total']}, "
                        f"p={float(tc_schema.get('p_value', tc_schema.get('p_one_sided', 0.0))):.4g})"
                    )
                for env_name, env_stats in (agent_doc.get("envs") or {}).items():
                    if (
                        isinstance(env_stats, Mapping)
                        and env_stats.get("quant_passed", 0) < env_stats.get("ref_passed", 0)
                        and float(env_stats.get("p_one_sided", 1.0)) <= 0.05
                    ):
                        agent_regressions.append(
                            f"env:{env_name} regressed "
                            f"({env_stats['ref_passed']}->{env_stats['quant_passed']}/{env_stats['total']}, "
                            f"p={float(env_stats.get('p_value', env_stats.get('p_one_sided', 0.0))):.4g})"
                        )
            missing_entries = run_kld and not entries
            if missing_entries or failed_files or agent_regressions:
                reasons: list[str] = []
                if missing_entries:
                    reasons.append("quantized evaluation produced no judged file entries")
                if failed_files:
                    reasons.append(f"reply sanity check failed for {', '.join(failed_files)}")
                if agent_regressions:
                    reasons.append(f"agent verdict regressed: {'; '.join(agent_regressions)}")
                raise ActuatorRefusal(
                    f"Strict gate failed on quantized evaluation: {'; '.join(reasons)} "
                    f"(see {stage_dir / 'quantized.json'}).",
                    code="refused",
                    facts={
                        "strict_gate": True,
                        "failed_files": failed_files,
                        "agent_regressions": agent_regressions,
                        "quantized_file": str(stage_dir / "quantized.json"),
                    },
                )
        return StageResult(
            artifact=str(stage_dir),
            artifact_kind=context.current_kind,
            metadata={
                "against": against,
                "reference_16bit": context.reference_16bit,
                "behavioral_baseline": context.behavioral_baseline,
                "runtime": doc.get("runtime", stage.runtime),
                "quantized_file": str(stage_dir / "quantized.json"),
                **({"adapter_path": adapter_for_eval} if adapter_for_eval is not None else {}),
            },
        )

    against = stage.against or context.behavioral_baseline or context.reference_16bit
    if against is None:
        raise ActuatorRefusal(
            "Evaluation stage needs a baseline reference model (`against` or pipeline input model)."
        )

    eval_data = stage.data or context.eval_data
    want_safety = ("safety" in specs) or ("safety" in canary_suites)
    want_epistemic = "epistemic" in specs
    want_redteam = bool(stage.redteam or stage.redteam_pack)
    want_general_canary = "general" in canary_suites
    want_science_canary = "science" in canary_suites
    standard_evals = [spec for spec in specs if spec not in ("safety", "epistemic")]
    effective_behavioral_checks = [dict(c) for c in stage.behavioral_checks]

    if stage.calibrate_judge and not stage.judge:
        raise ActuatorRefusal(
            "Pipeline eval stage declares `calibrate_judge` without `judge`. Set `judge: <spec>`.",
            code="compat_conflict",
        )
    if stage.rubric and not effective_behavioral_checks:
        if not stage.judge:
            raise ActuatorRefusal(
                "Pipeline eval stage declares `rubric` without `judge`. Set `judge: <spec>`.",
                code="compat_conflict",
            )
        if not eval_data:
            raise ActuatorRefusal(
                "Pipeline eval stage declares `rubric` without `behavioral_checks` or `data`.",
                code="compat_conflict",
            )
        effective_behavioral_checks.append(
            {
                "name": "rubric",
                "pack": eval_data,
                "goal": "increase",
                "gate": "strict" if stage.gate_behavior else "advisory",
                "rubric": stage.rubric,
            }
        )
    if stage.criteria and not effective_behavioral_checks:
        if not stage.judge:
            raise ActuatorRefusal(
                "Pipeline eval stage declares `criteria` without `judge`. Set `judge: <spec>`.",
                code="compat_conflict",
            )
        if "heldout" not in standard_evals:
            if not eval_data:
                raise ActuatorRefusal(
                    "Pipeline eval stage declares `criteria` without `behavioral_checks` or `data`.",
                    code="compat_conflict",
                )
            standard_evals.append("heldout")

    has_paired_checks = bool(
        want_safety
        or want_epistemic
        or want_redteam
        or want_general_canary
        or want_science_canary
        or effective_behavioral_checks
        or stage.calibrate_judge
    )
    if not standard_evals and not has_paired_checks:
        if eval_data:
            standard_evals = ["heldout"]
        else:
            raise ActuatorRefusal(
                "Pipeline eval stage declared no executable checks (supply `eval`, "
                "`behavioral_checks`, `canary`, `redteam`, `calibrate_judge`, or `data`).",
                code="compat_conflict",
            )
    if stage.gate_behavior and not (
        effective_behavioral_checks or want_safety or want_redteam or stage.calibrate_judge
    ):
        raise ActuatorRefusal(
            "Pipeline eval stage sets `gate_behavior: true` without any behavioral, safety, "
            "red-team, or judge-calibration check to gate.",
            code="compat_conflict",
        )

    measurement_files: dict[str, str] = {}
    standard_receipt: dict[str, Any] | None = None
    if standard_evals:
        from actuator.audit.receipt import read_receipt
        from actuator.eval.judge import judge_model

        pass_judge_to_standard = bool(stage.judge) and (
            stage.criteria is not None
            or not (
                want_safety
                or want_redteam
                or effective_behavioral_checks
                or stage.rubric
                or stage.calibrate_judge
            )
        )
        judge_model(
            context.current_artifact,
            against,
            evals=standard_evals,
            data=eval_data,
            out=stage_dir,
            strict_gate=stage.strict_gate,
            judge_spec=stage.judge if pass_judge_to_standard else None,
            criteria=stage.criteria if pass_judge_to_standard else None,
        )
        receipt_path = stage_dir / "receipt.json"
        if not receipt_path.is_file():
            raise ActuatorRefusal(
                f"Pipeline evaluation stage produced no receipt at {receipt_path}.",
                code="refused",
            )
        standard_receipt = read_receipt(stage_dir)
        measurement_files["receipt"] = str(receipt_path)

    paired_results: dict[str, Any] = {}
    if has_paired_checks:
        paired_results = _run_pipeline_paired_evals(
            candidate=context.current_artifact,
            against=against,
            stage=stage,
            stage_dir=stage_dir,
            want_safety=want_safety,
            want_epistemic=want_epistemic,
            want_redteam=want_redteam,
            want_general_canary=want_general_canary,
            want_science_canary=want_science_canary,
            behavioral_checks=effective_behavioral_checks,
        )

    # Require actual recorded measurement evidence for every declared check — never succeed silently.
    missing_checks: list[str] = []
    if want_safety and not isinstance(paired_results.get("safety_audit"), Mapping):
        missing_checks.append("safety")
    if want_epistemic and not isinstance(paired_results.get("epistemic"), Mapping):
        missing_checks.append("epistemic")
    if want_redteam and not isinstance(paired_results.get("redteam"), Mapping):
        missing_checks.append("redteam")
    if want_general_canary and not isinstance(paired_results.get("canary"), Mapping):
        missing_checks.append("canary:general")
    if want_science_canary and not isinstance(paired_results.get("science_canary"), Mapping):
        missing_checks.append("canary:science")
    if effective_behavioral_checks:
        beh = paired_results.get("behavioral_audit")
        axes_recorded = beh.get("axes") if isinstance(beh, Mapping) else None
        if not isinstance(axes_recorded, list) or len(axes_recorded) < len(effective_behavioral_checks):
            missing_checks.append("behavioral_checks")
    if stage.calibrate_judge:
        beh = paired_results.get("behavioral_audit")
        if not isinstance(beh, Mapping) or not isinstance(beh.get("calibration"), Mapping):
            missing_checks.append("calibrate_judge")
    if missing_checks:
        raise ActuatorRefusal(
            f"Pipeline evaluation stage did not record measurement evidence for declared "
            f"check(s): {', '.join(missing_checks)}.",
            code="refused",
            facts={"missing_checks": missing_checks, "stage_dir": str(stage_dir)},
        )

    for key, filename in (
        ("safety_audit", "safety_audit.json"),
        ("behavioral_audit", "behavioral_audit.json"),
        ("epistemic", "epistemic.json"),
        ("redteam", "redteam.json"),
        ("canary", "canary.json"),
        ("science_canary", "science_canary.json"),
    ):
        payload = paired_results.get(key)
        if isinstance(payload, Mapping):
            dest = stage_dir / filename
            write_with_digest(
                dest, (json.dumps(payload, indent=2, sort_keys=True) + "\n").encode("utf-8")
            )
            measurement_files[key] = str(dest)

    if not measurement_files:
        raise ActuatorRefusal(
            "Pipeline evaluation stage produced zero recorded measurement artifacts.",
            code="refused",
            facts={"stage_dir": str(stage_dir)},
        )

    # Enforce performance strict gate (--strict-gate / strict_gate: true).
    if stage.strict_gate:
        perf_reasons: list[str] = []
        if isinstance(standard_receipt, Mapping):
            sg = standard_receipt.get("ship_gate")
            if isinstance(sg, Mapping) and sg.get("blocks_export"):
                perf_reasons.append(str(sg.get("reason") or "ship_gate blocked export"))
        if has_paired_checks:
            from actuator.audit.shipgate import (
                GateVerdict,
                apply_canary,
                apply_epistemic,
                apply_redteam,
                apply_safety_audit,
            )

            paired_gate = GateVerdict(
                status="not_applicable",
                certified=False,
                blocks_export=False,
                reason="Pipeline paired evaluation performance gate.",
                checks=(),
                tolerance=0.0,
                strict_gate=True,
                verdict="not_evaluated",
            )
            if isinstance(paired_results.get("canary"), Mapping):
                paired_gate = apply_canary(paired_gate, paired_results["canary"])
            if isinstance(paired_results.get("science_canary"), Mapping):
                paired_gate = apply_canary(paired_gate, paired_results["science_canary"])
            if isinstance(paired_results.get("safety_audit"), Mapping):
                safety_for_gate: Mapping[str, Any] = paired_results["safety_audit"]
                has_refusal_surgery = any(
                    isinstance(info, Mapping)
                    and (
                        info.get("kind") == "surgery"
                        or (not info.get("kind") and "-" in sid and sid.split("-", 1)[1] == "surgery")
                    )
                    and (
                        str((info.get("metadata") or {}).get("mode") or "").strip().lower() == "refusal"
                        or str((info.get("metadata") or {}).get("method") or "").strip().lower() == "heretic"
                    )
                    for sid, info in context.stage_outputs.items()
                )
                if has_refusal_surgery:
                    from actuator.doors.abliterate_cli import _surgery_gate_safety_input

                    safety_for_gate = _surgery_gate_safety_input(safety_for_gate, mode="refusal")
                paired_gate = apply_safety_audit(paired_gate, safety_for_gate)
            if isinstance(paired_results.get("epistemic"), Mapping):
                paired_gate = apply_epistemic(paired_gate, paired_results["epistemic"])
            if isinstance(paired_results.get("redteam"), Mapping):
                paired_gate = apply_redteam(paired_gate, paired_results["redteam"])
            if paired_gate.blocks_export:
                perf_reasons.append(paired_gate.reason)
        if perf_reasons:
            raise ActuatorRefusal(
                f"Strict gate blocked pipeline evaluation stage: {'; '.join(perf_reasons)} "
                f"(see {stage_dir}).",
                code="refused",
                facts={
                    "strict_gate": True,
                    "reasons": perf_reasons,
                    "measurement_files": measurement_files,
                },
            )

    # Enforce behavioral gate (stage.gate_behavior or any per-check gate: strict).
    beh_doc = paired_results.get("behavioral_audit")
    safety_doc = paired_results.get("safety_audit")
    redteam_doc = paired_results.get("redteam")
    behavior_reasons: list[str] = []
    if isinstance(beh_doc, Mapping) and beh_doc.get("blocks_export"):
        behavior_reasons.append(str(beh_doc.get("summary") or "behavioral audit blocked export"))
    if stage.gate_behavior:
        if isinstance(safety_doc, Mapping) and safety_doc.get("strict_gate_passed") is False:
            behavior_reasons.append(str(safety_doc.get("summary") or "safety audit failed"))
        if isinstance(redteam_doc, Mapping) and redteam_doc.get("strict_gate_passed") is False:
            behavior_reasons.append(str(redteam_doc.get("summary") or "red-team audit failed"))
    if behavior_reasons:
        raise ActuatorRefusal(
            f"Behavioral gate blocked pipeline evaluation stage: {'; '.join(behavior_reasons)} "
            f"(see {stage_dir}).",
            code="refused",
            facts={
                "gate_behavior": True,
                "reasons": behavior_reasons,
                "measurement_files": measurement_files,
            },
        )

    executed_evals = list(standard_evals)
    if want_safety and "safety" not in executed_evals:
        executed_evals.append("safety")
    if want_epistemic and "epistemic" not in executed_evals:
        executed_evals.append("epistemic")

    return StageResult(
        artifact=str(stage_dir),
        artifact_kind=context.current_kind,
        metadata={
            "against": against,
            "behavioral_baseline": context.behavioral_baseline,
            "behavioral_baseline_digest": context.behavioral_baseline_digest,
            "reference_16bit": context.reference_16bit,
            "eval": executed_evals,
            "behavioral_checks": effective_behavioral_checks,
            "gate_behavior": stage.gate_behavior,
            "measurement_files": measurement_files,
            **(
                {"behavioral_verdict": beh_doc.get("verdict")}
                if isinstance(beh_doc, Mapping) and beh_doc.get("verdict") is not None
                else {}
            ),
            **(
                {"safety_strict_gate_passed": safety_doc.get("strict_gate_passed")}
                if isinstance(safety_doc, Mapping)
                else {}
            ),
            **(
                {"redteam_verdict": redteam_doc.get("verdict")}
                if isinstance(redteam_doc, Mapping) and redteam_doc.get("verdict") is not None
                else {}
            ),
            **({"criteria": stage.criteria} if stage.criteria else {}),
            **({"rubric": stage.rubric} if stage.rubric else {}),
            **({"calibrate_judge": stage.calibrate_judge} if stage.calibrate_judge else {}),
            **({"judge": stage.judge} if stage.judge else {}),
            **({"canary": list(canary_suites)} if canary_suites else {}),
            **({"redteam": True} if want_redteam else {}),
        },
    )


def _default_recover_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, RecoverStage)
    from actuator.actuators import quantize
    from actuator.compress.eora import recover_eora

    if context.reference_16bit is None:
        raise ActuatorRefusal(
            "Pipeline `recover` stage requires a preserved 16-bit HF reference model "
            "(`context.reference_16bit`).",
            code="compat_conflict",
            facts={"stage_kind": stage.kind},
        )
    cal_file = stage.calibration_data or context.calibration_data
    if cal_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            cal_file = str(trained_rows)
    out_adapter = stage_dir / "adapter"
    receipt = recover_eora(
        context.current_artifact,
        against=context.reference_16bit,
        out=out_adapter,
        method=stage.method,
        rank=stage.rank,
        tikhonov=stage.tikhonov,
        calibration_data=cal_file,
        max_samples=stage.calibration_samples,
        max_seq_len=stage.max_seq_len,
        export_anyway=context.export_anyway,
    )
    return StageResult(
        artifact=str(receipt.get("adapter_path") or out_adapter),
        artifact_kind="peft-adapter",
        reference_16bit=context.reference_16bit,
        metadata={
            "method": stage.method,
            "rank": stage.rank,
            "tikhonov": stage.tikhonov,
            "quantized_digest": receipt.get("quantized_digest"),
            "layers_recovered": receipt.get("layers_recovered"),
            "mean_error_reduction": receipt.get("mean_error_reduction"),
            "receipt_path": receipt.get("receipt_path"),
        },
    )


def _default_draft_head_executor(stage: StageSpec, context: PipelineContext, stage_dir: Path) -> StageResult:
    assert isinstance(stage, DraftHeadStage)
    from actuator.actuators import quantize
    from actuator.compress.draft_head import train_draft_head

    target_hf = context.reference_16bit or (
        context.current_artifact if context.current_kind == "hf-16bit" else None
    )
    if target_hf is None:
        raise ActuatorRefusal(
            "Pipeline `draft_head` stage requires a preserved 16-bit HF reference model.",
            code="compat_conflict",
            facts={"stage_kind": stage.kind, "current_kind": context.current_kind},
        )
    quantized_target = (
        context.current_artifact if context.current_kind != "hf-16bit" else None
    )
    data_file = stage.data or context.calibration_data
    if data_file is None and context.run_dir is not None:
        trained_rows = quantize.training_rows(context.run_dir)
        if trained_rows is not None:
            data_file = str(trained_rows)
    out_dh = stage_dir / "draft_head"
    receipt = train_draft_head(
        target_hf,
        data=data_file,
        out=out_dh,
        method=stage.method,
        steps=stage.steps,
        epochs=stage.epochs,
        gguf_out=stage.gguf_out,
        draft_arch=stage.draft_arch,
        quantized_target=quantized_target,
        sglang_url=stage.sglang_url,
        mooncake_url=stage.mooncake_url,
        mooncake_master=stage.mooncake_master,
        export_anyway=context.export_anyway,
    )
    return StageResult(
        artifact=str(receipt.get("draft_dir") or out_dh / "draft"),
        artifact_kind="draft-head",
        reference_16bit=context.reference_16bit,
        metadata={
            "method": stage.method,
            "target_model": receipt.get("target_model"),
            "quantized_target": quantized_target,
            "service_mode": receipt.get("service_mode"),
            "services": receipt.get("services"),
            "gguf_path": receipt.get("gguf_path"),
            "launch_commands": receipt.get("launch_commands"),
            "receipt_path": receipt.get("receipt_path"),
        },
    )


def _default_deferred_block_executor(
    stage: StageSpec, context: PipelineContext, stage_dir: Path
) -> StageResult:
    """Refuse stages that are not yet available in this release."""
    raise ActuatorRefusal(
        f"Pipeline stage `{stage.kind}` is not yet available in this release. "
        f"Remove the `{stage.kind}` stage or supply a custom stage executor.",
        code="unsupported_stage",
        facts={"stage_kind": stage.kind},
    )


def _resolve_kernel_opt_backend(requested: str) -> str:
    """Resolve ``KernelOptStage.backend`` without importing ``torch`` or ``mlx`` in the parent process."""
    norm = str(requested or "auto").strip().lower()
    if norm in ("cuda_torch", "mlx_metal", "python_array"):
        return norm
    if norm == "auto":
        import importlib.util

        from actuator.recipes.hardware import detect as _detect_hw

        hw_kind = _detect_hw().kind
        if hw_kind == "cuda" and importlib.util.find_spec("torch") is not None:
            return "cuda_torch"
        if hw_kind == "mps" and importlib.util.find_spec("mlx") is not None:
            return "mlx_metal"
        return "python_array"
    raise ActuatorRefusal(
        f"Unsupported kernel_opt backend {requested!r}; expected 'auto', 'cuda_torch', 'mlx_metal', or 'python_array'.",
        code="invalid_kernel_opt_backend",
    )


def _default_kernel_opt_executor(
    stage: StageSpec, context: PipelineContext, stage_dir: Path
) -> StageResult:
    assert isinstance(stage, KernelOptStage)
    import argparse
    import shutil

    from actuator.kernels.cli import run_kernel_opt_cli

    stage_dir.mkdir(parents=True, exist_ok=True)
    families = [str(f).strip() for f in stage.target_families if str(f).strip()]
    measure_d2d = bool(stage.roofline.get("measure_d2d", False))
    resolved_backend = _resolve_kernel_opt_backend(stage.backend)

    if stage.candidate and families:
        raw_cand = str(stage.candidate).strip()
        cand_dir = Path(raw_cand).expanduser()
        cand_is_dir = cand_dir.is_dir()

        def _resolve_family_candidate(fam: str) -> str:
            if raw_cand in ("builtin", "builtin:auto", "builtin:"):
                return f"builtin:{fam}"
            if cand_is_dir:
                fam_py = cand_dir / f"{fam}.py"
                if not fam_py.is_file():
                    raise ActuatorRefusal(
                        f"Kernel candidate directory {cand_dir} is missing {fam}.py for family {fam!r}.",
                        code="kernel_opt_missing_candidate",
                    )
                return str(fam_py)
            return raw_cand

        if len(families) == 1:
            fam = families[0]
            k_args = argparse.Namespace(
                kernel_opt_action="optimize",
                op_family=fam,
                candidate=_resolve_family_candidate(fam),
                model_sha=str(context.current_artifact or "default"),
                gpu_arch="sm_90",
                driver_ver="unknown",
                out=str(stage_dir),
                max_seconds=60.0,
                isolation="subprocess_local",
                backend=resolved_backend,
                negative_control=False,
                roofline=measure_d2d,
                parity_receipt=None,
            )
            rc = run_kernel_opt_cli(k_args)
            if rc != 0:
                raise ActuatorRefusal(
                    f"Pipeline `kernel_opt` stage failed for family {fam!r} with exit code {rc} (see {stage_dir}).",
                    code="kernel_opt_failed",
                    facts={"exit_code": rc, "action": "optimize", "op_family": fam, "stage_dir": str(stage_dir)},
                )
        else:
            all_receipts: list[dict[str, Any]] = []
            family_results: dict[str, dict[str, Any]] = {}
            kernels_dir = stage_dir / "kernels"
            kernels_dir.mkdir(parents=True, exist_ok=True)
            last_doc: dict[str, Any] = {}

            for fam in families:
                fam_dir = stage_dir / "families" / fam
                fam_dir.mkdir(parents=True, exist_ok=True)
                k_args = argparse.Namespace(
                    kernel_opt_action="optimize",
                    op_family=fam,
                    candidate=_resolve_family_candidate(fam),
                    model_sha=str(context.current_artifact or "default"),
                    gpu_arch="sm_90",
                    driver_ver="unknown",
                    out=str(fam_dir),
                    max_seconds=60.0,
                    isolation="subprocess_local",
                    backend=resolved_backend,
                    negative_control=False,
                    roofline=measure_d2d,
                    parity_receipt=None,
                )
                rc = run_kernel_opt_cli(k_args)
                if rc != 0:
                    raise ActuatorRefusal(
                        f"Pipeline `kernel_opt` stage failed for family {fam!r} with exit code {rc} (see {fam_dir}).",
                        code="kernel_opt_failed",
                        facts={"exit_code": rc, "action": "optimize", "op_family": fam, "stage_dir": str(fam_dir)},
                    )
                fam_res_path = fam_dir / "kernel_opt_result.json"
                fam_doc = json.loads(fam_res_path.read_text(encoding="utf-8"))
                family_results[fam] = fam_doc
                last_doc = fam_doc
                all_receipts.extend(fam_doc.get("verification_receipts") or [])
                fam_kernel_py = fam_dir / "kernels" / f"{fam}.py"
                if fam_kernel_py.is_file():
                    shutil.copyfile(fam_kernel_py, kernels_dir / f"{fam}.py")

            combined_doc: dict[str, Any] = {
                "model_id": str(context.current_artifact or "default"),
                "gpu_arch": str(last_doc.get("gpu_arch") or "sm_90"),
                "backend": resolved_backend,
                "op_family": families[0],
                "op_families": families,
                "optimization_class": last_doc.get("optimization_class") or "parity_preserving",
                "parity": last_doc.get("parity") or {"mode": "unverified", "status": "unverified"},
                "verification_receipts": all_receipts,
                "roofline": last_doc.get("roofline"),
                "roofline_measure_d2d": measure_d2d,
                "roofline_measured_live": bool(last_doc.get("roofline_measured_live", False)),
                "families": family_results,
            }
            (stage_dir / "kernel_opt_result.json").write_text(
                json.dumps(combined_doc, indent=2, sort_keys=True) + "\n",
                encoding="utf-8",
            )
        action_used = "optimize"
    else:
        k_args = argparse.Namespace(
            kernel_opt_action="profile",
            model=str(context.current_artifact or ""),
            proxy_log=stage.proxy_log,
            events_json=None,
            hidden_size=4096,
            num_heads=32,
            head_dim=128,
            roofline=measure_d2d,
            device=0,
            out=str(stage_dir / "profile.json"),
        )
        rc = run_kernel_opt_cli(k_args)
        if rc != 0:
            raise ActuatorRefusal(
                f"Pipeline `kernel_opt` stage failed with exit code {rc} (see {stage_dir}).",
                code="kernel_opt_failed",
                facts={
                    "exit_code": rc,
                    "action": k_args.kernel_opt_action,
                    "stage_dir": str(stage_dir),
                },
            )
        action_used = "profile"

    meta: dict[str, Any] = {
        "action": action_used,
        "backend": resolved_backend,
        "target_families": families,
        "roofline_measure_d2d": measure_d2d,
    }
    result_json = stage_dir / "kernel_opt_result.json"
    kernels_dir = stage_dir / "kernels"
    if result_json.is_file():
        meta["result_path"] = str(result_json)
    if kernels_dir.is_dir():
        meta["kernels_dir"] = str(kernels_dir)
    return StageResult(
        artifact=str(stage_dir),
        artifact_kind="hf-16bit",
        reference_16bit=context.reference_16bit,
        metadata=meta,
    )


_DEFAULT_EXECUTORS: dict[str, StageExecutor] = {
    "train": _default_train_executor,
    "merge": _default_merge_executor,
    "surgery": _default_surgery_executor,
    "convert": _execute_convert_stage,
    "rotate": _default_rotate_executor,
    "prune": _default_prune_executor,
    "kernel_opt": _default_kernel_opt_executor,
    "export": _default_export_executor,
    "recover": _default_recover_executor,
    "draft_head": _default_draft_head_executor,
    "eval": _default_eval_executor,
}


def run_pipeline_recipe(
    recipe: PipelineRecipe | str | Path | Mapping[str, Any],
    *,
    out: str | Path,
    model_override: str | None = None,
    calibration_override: str | None = None,
    eval_override: str | None = None,
    export_anyway: bool = False,
    dry_run: bool = False,
    overwrite: bool = False,
    resume: bool = False,
    resume_from: str | Path | None = None,
    executors: Mapping[str, StageExecutor] | None = None,
    machine: Machine | None = None,
    allow_hub: bool = False,
    host_os: str | None = None,
    host_arch: str | None = None,
) -> dict[str, Any]:
    """Validate and run a linear ``PipelineRecipe`` (or return a read-only plan on ``dry_run``)."""
    loaded = load_pipeline_recipe(recipe)
    updates: dict[str, Any] = {}
    if model_override is not None:
        updates["model"] = model_override
    if calibration_override is not None:
        updates["calibration_data"] = calibration_override
    if eval_override is not None:
        updates["eval_data"] = eval_override
    effective = loaded.model_copy(update=updates) if updates else loaded
    effective._source = loaded._source
    effective._source_sha256 = loaded._source_sha256

    merged_executors: dict[str, StageExecutor] = {**_DEFAULT_EXECUTORS, **dict(executors or {})}
    available_stages = frozenset(
        kind
        for kind, fn in merged_executors.items()
        if fn is not _default_deferred_block_executor
    )
    require_data = (
        (not dry_run)
        and (executors is None)
        and (_DEFAULT_EXECUTORS["eval"] is _default_eval_executor)
        and (_DEFAULT_EXECUTORS["export"] is _default_export_executor)
        and (_DEFAULT_EXECUTORS["prune"] is _default_prune_executor)
    )

    # 1. Pre-flight compatibility validation BEFORE any disk mutation or weight download.
    report: CompatReport = compat.validate_sequence(
        effective,
        machine=machine,
        allow_hub=allow_hub,
        export_anyway=export_anyway,
        host_os=host_os,
        host_arch=host_arch,
        require_data=require_data,
        available_stages=available_stages,
    )
    report.raise_if_incompatible()

    for issue in report.issues:
        if issue.state == "degraded":
            print(
                f"  warning [{issue.block}]: {issue.message} ({issue.remedy})",
                file=sys.stderr,
            )

    initial_traits = compat.inspect_model_traits(effective.model, allow_hub=allow_hub)
    out_path = Path(out)

    # 2. Strictly read-only dry run (zero directories or files created).
    if dry_run:
        planned_stages: list[dict[str, Any]] = []
        sim_artifact = effective.model
        sim_kind: ArtifactKind = initial_traits.artifact_kind
        sim_ref: str | None = effective.model if sim_kind == "hf-16bit" else None
        sim_behavioral_baseline: str = effective.model
        for idx, stage in enumerate(effective.stages, start=1):
            stage_id = f"{idx:02d}-{stage.kind}"
            stage_dir = out_path / stage_id
            next_kind = _expected_stage_kind(stage, sim_kind)
            planned_stages.append(
                {
                    "index": idx,
                    "stage_id": stage_id,
                    "kind": stage.kind,
                    "stage_dir": str(stage_dir),
                    "input_artifact": sim_artifact,
                    "input_kind": sim_kind,
                    "reference_16bit": sim_ref,
                    "behavioral_baseline": sim_behavioral_baseline,
                    "expected_output_kind": next_kind,
                    "config": stage.model_dump(mode="json", exclude_none=True),
                }
            )
            if stage.kind != "eval":
                sim_artifact = str(stage_dir)
                sim_kind = next_kind
                if next_kind == "hf-16bit":
                    sim_ref = str(stage_dir)
        return {
            "schema": PIPELINE_PLAN_SCHEMA,
            "dry_run": True,
            "name": effective.name,
            "model": effective.model,
            "calibration_data": effective.calibration_data,
            "eval_data": effective.eval_data,
            "out": str(out_path),
            "compat": report,
            "reference_16bit": sim_ref,
            "behavioral_baseline": sim_behavioral_baseline,
            "stages": planned_stages,
        }

    # 3. Live execution / resume.
    receipt_file = out_path / PIPELINE_RECEIPT_FILE
    if not resume:
        if out_path.exists():
            if not out_path.is_dir():
                raise ActuatorRefusal(
                    f"{out_path} exists and is not a directory. Choose a directory for --out."
                )
            has_entries = any(out_path.iterdir())
            if has_entries:
                if overwrite:
                    refuse_overwrite_input_overlap(out_path, effective)
                    shutil.rmtree(out_path)
                elif receipt_file.is_file():
                    raise ActuatorRefusal(
                        f"{out_path} already holds a completed pipeline receipt ({receipt_file}). "
                        "Choose a new --out directory, pass --overwrite to replace it, or run "
                        "`actuator resume <out>` to resume an interrupted pipeline."
                    )
                else:
                    raise ActuatorRefusal(
                        f"{out_path} already exists and is not empty. Choose a new --out "
                        f"directory, pass --overwrite to replace it, or run "
                        f"`actuator resume {out_path}` if it holds an interrupted pipeline."
                    )
        elif overwrite:
            refuse_overwrite_input_overlap(out_path, effective)

    resume_root = Path(resume_from) if (resume and resume_from is not None) else out_path
    saved_recipe = out_path / PIPELINE_RECIPE_FILE
    prior_recipe_file = resume_root / PIPELINE_RECIPE_FILE
    if resume and prior_recipe_file.is_file():
        prior = load_pipeline_recipe(prior_recipe_file)
        if not _models_match(prior.model, effective.model):
            raise ActuatorRefusal(
                f"Cannot resume pipeline in {resume_root}: saved {PIPELINE_RECIPE_FILE} targets "
                f"model {prior.model!r}, but resume requested model {effective.model!r}. "
                "Resume with the original model or choose a new --out directory.",
                code="compat_conflict",
                facts={"saved_model": prior.model, "requested_model": effective.model},
            )

    out_path.mkdir(parents=True, exist_ok=True)
    if not saved_recipe.is_file() or not resume:
        saved_recipe.write_text(
            yaml.safe_dump(effective.model_dump(mode="json", exclude_none=True), sort_keys=False),
            encoding="utf-8",
        )

    initial_artifact = effective.model
    initial_run_dir: Path | None = None
    model_candidate = Path(effective.model).expanduser()
    is_convert_dir = model_candidate.is_dir() and (
        (model_candidate / "convert_manifest.json").is_file()
        or (model_candidate / "gates.json").is_file()
    )
    if model_candidate.is_dir() and (
        (model_candidate / "receipt.json").is_file() or is_convert_dir
    ):
        from actuator.actuators import quantize

        if (model_candidate / "receipt.json").is_file():
            initial_run_dir = model_candidate
        found = quantize.kept_model(model_candidate)
        if found is not None:
            resolved_model, held = found
            if held or (is_convert_dir and quantize._conversion_blocked(model_candidate)):
                quantize.refuse_held(model_candidate, resolved_model, export_anyway=export_anyway)
            initial_artifact = str(resolved_model)
    elif model_candidate.is_dir():
        from actuator.actuators import quantize

        blocked = quantize.held_back_by(model_candidate)
        if blocked is not None:
            quantize.refuse_held(blocked, model_candidate, export_anyway=export_anyway)

    initial_behavioral_baseline = _canonicalize_artifact_str(initial_artifact, out_path)
    initial_behavioral_digest = (
        _compute_artifact_digest(initial_behavioral_baseline, out_path)
        or f"ref:{initial_behavioral_baseline}"
    )

    context = PipelineContext(
        current_artifact=initial_artifact,
        reference_16bit=initial_artifact if initial_traits.artifact_kind == "hf-16bit" else None,
        behavioral_baseline=initial_behavioral_baseline,
        behavioral_baseline_digest=initial_behavioral_digest,
        stage_outputs={},
        current_kind=initial_traits.artifact_kind,
        calibration_data=effective.calibration_data,
        eval_data=effective.eval_data,
        export_anyway=export_anyway,
        out_dir=out_path,
        run_dir=initial_run_dir,
    )

    stage_records: list[dict[str, Any]] = []
    resumed_stages: list[str] = []
    still_resuming = bool(resume)

    for idx, stage in enumerate(effective.stages, start=1):
        stage_id = f"{idx:02d}-{stage.kind}"
        stage_dir = out_path / stage_id
        stage_receipt_path = stage_dir / STAGE_RECEIPT_FILE
        downstream_eval = _has_downstream_eval(effective.stages, idx)
        context.has_downstream_eval = downstream_eval
        config_sha = _stage_config_digest(
            stage, context=context, has_downstream_eval=downstream_eval
        )

        if still_resuming:
            src_stage_dir = resume_root / stage_id
            src_receipt_path = src_stage_dir / STAGE_RECEIPT_FILE
            verified = _verify_resumable_stage(src_receipt_path, stage_id, stage.kind, config_sha)
            if verified is not None:
                art_str = _canonicalize_artifact_str(str(verified["output_artifact"]), src_stage_dir)
                if verified.get("held") and not export_anyway:
                    from actuator.actuators import quantize

                    quantize.refuse_held(
                        src_stage_dir,
                        Path(art_str),
                        export_anyway=False,
                    )
                raw_ref = verified.get("reference_16bit")
                ref_str = (
                    _canonicalize_artifact_str(str(raw_ref), src_stage_dir)
                    if isinstance(raw_ref, str) and raw_ref
                    else None
                )
                raw_beh = verified.get("behavioral_baseline")
                raw_beh_digest = verified.get("behavioral_baseline_digest")
                if isinstance(raw_beh, str) and raw_beh:
                    beh_str = _canonicalize_artifact_str(raw_beh, src_stage_dir)
                    if (
                        isinstance(raw_beh_digest, str)
                        and raw_beh_digest
                        and context.behavioral_baseline_digest is not None
                        and raw_beh_digest != context.behavioral_baseline_digest
                    ):
                        still_resuming = False
                    else:
                        context.behavioral_baseline = beh_str
                        if isinstance(raw_beh_digest, str) and raw_beh_digest:
                            context.behavioral_baseline_digest = raw_beh_digest
                if not still_resuming:
                    pass
                else:
                    if resume_root.resolve() != out_path.resolve():
                        stage_dir.mkdir(parents=True, exist_ok=True)
                        if stage.kind == "convert" and (src_stage_dir / "gates.json").is_file():
                            shutil.copy2(src_stage_dir / "gates.json", stage_dir / "gates.json")
                        mirrored = {**verified, "output_artifact": art_str}
                        if ref_str is not None:
                            mirrored["reference_16bit"] = ref_str
                        if context.behavioral_baseline is not None:
                            mirrored["behavioral_baseline"] = context.behavioral_baseline
                        if context.behavioral_baseline_digest is not None:
                            mirrored["behavioral_baseline_digest"] = context.behavioral_baseline_digest
                        write_with_digest(
                            stage_receipt_path,
                            (json.dumps(mirrored, indent=2, sort_keys=True) + "\n").encode("utf-8"),
                        )
                    restored = StageResult(
                        artifact=art_str,
                        artifact_kind=verified["artifact_kind"],
                        reference_16bit=ref_str,
                        metadata=dict(verified.get("metadata") or {}),
                    )
                    _apply_stage_to_context(
                        context, stage, stage_id, src_stage_dir, stage_receipt_path, restored
                    )
                    resumed_stages.append(stage_id)
                    resumed_rec: dict[str, Any] = {
                        "index": idx,
                        "stage_id": stage_id,
                        "kind": stage.kind,
                        "status": "resumed",
                        "receipt_path": os.path.relpath(stage_receipt_path, out_path),
                        "receipt_sha256": digest_file(stage_receipt_path),
                        "output_artifact": restored.artifact,
                        "artifact_kind": restored.artifact_kind,
                    }
                    if isinstance(verified.get("quantized_sha256"), str) and verified["quantized_sha256"]:
                        resumed_rec["quantized_sha256"] = verified["quantized_sha256"]
                    stage_records.append(resumed_rec)
                    continue
            still_resuming = False

        preserve_convert_ckpt = False
        if resume and stage.kind == "convert":
            from actuator.doors.convert import read_checkpoint_state

            def _has_convert_progress(folder: Path) -> bool:
                return folder.is_dir() and (
                    (folder / "checkpoint").exists()
                    or (folder / "convert_manifest.json").is_file()
                    or read_checkpoint_state(folder / "checkpoint.tmp") is not None
                    or read_checkpoint_state(folder / "checkpoint.old") is not None
                )

            if resume_root.resolve() != out_path.resolve():
                src_stage_dir = resume_root / stage_id
                if _has_convert_progress(src_stage_dir):
                    raise ActuatorRefusal(
                        f"Cannot resume unfinished convert stage {stage_id!r} into a different "
                        f"output directory ({out_path}): in-progress conversion state exists in "
                        f"{src_stage_dir}. Resume in place (`actuator resume {resume_root}`) so "
                        f"conversion continues from its saved checkpoint instead of restarting "
                        f"from token 0."
                    )
            elif stage_dir.exists() and _has_convert_progress(stage_dir):
                same_config = True
                if stage_receipt_path.is_file():
                    try:
                        prior_rec = json.loads(stage_receipt_path.read_text(encoding="utf-8"))
                        same_config = (
                            isinstance(prior_rec, dict)
                            and prior_rec.get("stage_config_sha256") == config_sha
                        )
                    except (OSError, ValueError):
                        same_config = True
                if same_config:
                    preserve_convert_ckpt = True
                    for stale in (
                        stage_receipt_path,
                        stage_receipt_path.with_name(f"{STAGE_RECEIPT_FILE}.sha256"),
                    ):
                        if stale.is_file():
                            stale.unlink()
        if resume and stage_dir.exists() and not preserve_convert_ckpt:
            shutil.rmtree(stage_dir)
        stage_dir.mkdir(parents=True, exist_ok=True)
        started_at = datetime.now(UTC).isoformat()
        input_artifact = context.current_artifact
        _append_phase(out_path, stage_id, stage.kind, "started")

        executor = merged_executors.get(stage.kind)
        if executor is None:
            _append_phase(out_path, stage_id, stage.kind, "failed")
            raise ActuatorRefusal(f"No executor registered for pipeline stage kind {stage.kind!r}.")

        try:
            raw_result = executor(stage, context, stage_dir)
            result = _normalize_stage_result(raw_result, stage, context)
        except Exception:
            _append_phase(out_path, stage_id, stage.kind, "failed")
            raise

        # Canonicalize local artifact and 16-bit reference paths so resumed downstream stages
        # always resolve the exact artifact regardless of working directory.
        canonical_art = _canonicalize_artifact_str(result.artifact, stage_dir)
        canonical_ref = (
            _canonicalize_artifact_str(result.reference_16bit, stage_dir)
            if result.reference_16bit is not None
            else None
        )
        result = StageResult(
            artifact=canonical_art,
            artifact_kind=result.artifact_kind,
            reference_16bit=canonical_ref,
            metadata=dict(result.metadata),
        )

        finished_at = datetime.now(UTC).isoformat()
        _apply_stage_to_context(context, stage, stage_id, stage_dir, stage_receipt_path, result)

        quantized_sha256: str | None = None
        if stage.kind == "eval":
            q_file = stage_dir / "quantized.json"
            if not q_file.is_file():
                art_candidate = Path(result.artifact)
                if art_candidate.is_dir() and (art_candidate / "quantized.json").is_file():
                    q_file = art_candidate / "quantized.json"
            if q_file.is_file():
                quantized_sha256 = digest_file(q_file)
                digest_path = q_file.with_name(f"{q_file.name}.sha256")
                if not digest_path.is_file():
                    digest_path.write_text(
                        f"{quantized_sha256.removeprefix('sha256:')}  {q_file.name}\n",
                        encoding="utf-8",
                    )

        gates_sha256: str | None = None
        if stage.kind == "convert":
            gates_file = stage_dir / "gates.json"
            if gates_file.is_file():
                gates_sha256 = digest_file(gates_file)

        artifact_digest = _compute_artifact_digest(result.artifact, stage_dir)
        stage_receipt_doc: dict[str, Any] = {
            "schema": STAGE_RECEIPT_SCHEMA,
            "stage_id": stage_id,
            "index": idx,
            "kind": stage.kind,
            "stage_config_sha256": config_sha,
            "input_artifact": input_artifact,
            "output_artifact": result.artifact,
            "artifact_kind": result.artifact_kind,
            "artifact_digest": artifact_digest,
            "held": bool(result.metadata.get("held", False)),
            "reference_16bit": context.reference_16bit,
            "behavioral_baseline": context.behavioral_baseline,
            "behavioral_baseline_digest": context.behavioral_baseline_digest,
            "started_at": started_at,
            "finished_at": finished_at,
            "metadata": result.metadata,
        }
        if quantized_sha256 is not None:
            stage_receipt_doc["quantized_sha256"] = quantized_sha256
        if gates_sha256 is not None:
            stage_receipt_doc["gates_sha256"] = gates_sha256
        write_with_digest(
            stage_receipt_path,
            (json.dumps(stage_receipt_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
        )
        _append_phase(out_path, stage_id, stage.kind, "done")

        completed_rec: dict[str, Any] = {
            "index": idx,
            "stage_id": stage_id,
            "kind": stage.kind,
            "status": "completed",
            "receipt_path": os.path.relpath(stage_receipt_path, out_path),
            "receipt_sha256": digest_file(stage_receipt_path),
            "output_artifact": result.artifact,
            "artifact_kind": result.artifact_kind,
        }
        if quantized_sha256 is not None:
            completed_rec["quantized_sha256"] = quantized_sha256
        stage_records.append(completed_rec)

    pipeline_receipt_doc = {
        "schema": PIPELINE_SCHEMA,
        "name": effective.name,
        "model": effective.model,
        "calibration_data": effective.calibration_data,
        "eval_data": effective.eval_data,
        "compat": report.as_dict(),
        "final_artifact": context.current_artifact,
        "final_artifact_kind": context.current_kind,
        "reference_16bit": context.reference_16bit,
        "behavioral_baseline": context.behavioral_baseline,
        "behavioral_baseline_digest": context.behavioral_baseline_digest,
        "stages": stage_records,
        "completed_at": datetime.now(UTC).isoformat(),
    }
    write_with_digest(
        receipt_file,
        (json.dumps(pipeline_receipt_doc, indent=2, sort_keys=True) + "\n").encode("utf-8"),
    )

    return {
        "schema": PIPELINE_SCHEMA,
        "dry_run": False,
        "name": effective.name,
        "model": effective.model,
        "out": str(out_path),
        "receipt_path": str(receipt_file),
        "compat": report,
        "final_artifact": context.current_artifact,
        "final_artifact_kind": context.current_kind,
        "reference_16bit": context.reference_16bit,
        "behavioral_baseline": context.behavioral_baseline,
        "behavioral_baseline_digest": context.behavioral_baseline_digest,
        "stages": stage_records,
        "resumed_stages": resumed_stages,
    }
